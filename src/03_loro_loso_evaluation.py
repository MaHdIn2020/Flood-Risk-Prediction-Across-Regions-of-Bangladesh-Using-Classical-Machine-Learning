"""Phase 3: LORO & LOSO evaluation, significance tests, coastal checks, PR-AUC/Brier, and prevalence controls."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    COASTAL_DIVISIONS,
    FEATURE_COLS,
    MIN_RELIABLE_POSITIVES,
    N_REPEATS,
)
from src.utils import (
    ensure_results_dir,
    fit_and_predict_model,
    get_models,
    group_holdout_evaluation,
    load_prepared_data,
    load_tuned_params,
    row_metrics,
    to_prior,
)


def significance_vs_baseline(
    group_results: pd.DataFrame, baseline_f1_mean: pd.Series, label: str
) -> pd.DataFrame:
    """Run one-sample t-test and Wilcoxon signed-rank test against the 10-split baseline mean."""
    rows = []
    for name in baseline_f1_mean.index:
        base_val = float(baseline_f1_mean.loc[name])
        vals = group_results.query("Reliable == True and Model == @name")["F1"].values
        if len(vals) < 3:
            continue
        t_stat, p_t = stats.ttest_1samp(vals, base_val)
        try:
            _, p_w = stats.wilcoxon(vals - base_val)
        except ValueError:
            p_w = np.nan
        rows.append(
            {
                "Level": label,
                "Model": name,
                "N_groups": len(vals),
                "Baseline_F1_mean": round(base_val, 4),
                "Group_F1_mean": round(float(vals.mean()), 4),
                "t_stat": round(float(t_stat), 3),
                "p_ttest": round(float(p_t), 5),
                "p_wilcoxon": round(float(p_w), 5) if not np.isnan(p_w) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def collect_out_of_group_preds(
    df_in: pd.DataFrame, feature_cols: list[str], group_col: str, models_fn
) -> pd.DataFrame:
    """Collect out-of-group predicted probabilities for every row in reliable/valid folds."""
    parts = []
    for g in sorted(df_in[group_col].dropna().unique()):
        tr, te = df_in[df_in[group_col] != g], df_in[df_in[group_col] == g]
        if te["Flood"].nunique() < 2 or len(te) < 10:
            continue
        sc = StandardScaler().fit(tr[feature_cols])
        pi_tr = float(tr["Flood"].mean())
        for name, model in models_fn().items():
            _, prob = fit_and_predict_model(
                model, name, tr[feature_cols], tr["Flood"], te[feature_cols], scaler=sc
            )
            parts.append(
                pd.DataFrame(
                    {
                        "idx": te.index.values,
                        "Group": g,
                        "Model": name,
                        "Flood": te["Flood"].values,
                        "p": prob,
                        "pi_tr": pi_tr,
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


def compute_prob_metrics(preds: pd.DataFrame) -> pd.DataFrame:
    """Compute PR-AUC and prior-shifted Brier / Brier skill per held-out group."""
    rows = []
    for (g, name), a in preds.groupby(["Group", "Model"]):
        pi_tr = float(a["pi_tr"].iloc[0])
        p_corr = to_prior(a["p"].values, pi_tr)
        b_ref = float(brier_score_loss(a["Flood"], np.full(len(a), pi_tr)))
        b_corr = float(brier_score_loss(a["Flood"], p_corr))
        rows.append(
            {
                "Group": g,
                "Model": name,
                "N_positive": int(a["Flood"].sum()),
                "Reliable": int(a["Flood"].sum()) >= MIN_RELIABLE_POSITIVES,
                "Prevalence": float(a["Flood"].mean()),
                "PR_AUC": float(average_precision_score(a["Flood"], a["p"])),
                "Brier_raw": float(brier_score_loss(a["Flood"], a["p"])),
                "Brier_trainprior": b_corr,
                "Brier_ref_constant": b_ref,
                "Brier_skill": 1.0 - b_corr / b_ref,
            }
        )
    return pd.DataFrame(rows)


def run_loro_loso() -> None:
    """Execute LORO, LOSO, gap summaries, significance, coastal checks, and PR/prevalence controls."""
    results_dir = ensure_results_dir()
    df_model = load_prepared_data()
    pos_rate = float(df_model["Flood"].mean())
    tuned_params = load_tuned_params()
    models_fn = lambda: get_models(pos_rate, tuned_params)

    baseline_single = pd.read_csv(results_dir / "phase2_baseline.csv").set_index("Model")
    baseline_rep_raw = pd.read_csv(results_dir / "phase2_baseline_repeated.csv")
    base_f1_mean = baseline_rep_raw.groupby("Model")["F1"].mean()

    loro_results = group_holdout_evaluation(df_model, FEATURE_COLS, "Division", models_fn)
    loro_results.to_csv(results_dir / "phase3_loro_raw.csv", index=False)
    loro_summary = (
        loro_results.dropna(subset=["F1"])
        .query("Reliable == True")
        .groupby("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]]
        .agg(["mean", "std"])
        .round(4)
    )
    loro_summary.to_csv(results_dir / "phase3_loro_summary.csv")

    loso_results = group_holdout_evaluation(df_model, FEATURE_COLS, "Station", models_fn)
    loso_results.to_csv(results_dir / "phase3_loso_raw.csv", index=False)
    loso_summary = (
        loso_results.dropna(subset=["F1"])
        .query("Reliable == True")
        .groupby("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]]
        .agg(["mean", "std"])
        .round(4)
    )
    loso_summary.to_csv(results_dir / "phase3_loso_summary.csv")

    sig_table = pd.concat(
        [
            significance_vs_baseline(loro_results, base_f1_mean, "LORO (division, n~8)"),
            significance_vs_baseline(loso_results, base_f1_mean, "LOSO (station, n~31)"),
        ],
        ignore_index=True,
    )
    sig_table.to_csv(results_dir / "generalization_gap_significance.csv", index=False)

    gap_rows = []
    for name in models_fn().keys():
        b_f1 = float(baseline_single.loc[name, "F1"])
        b_auc = float(baseline_single.loc[name, "ROC_AUC"])
        l_f1 = float(loro_summary.loc[name, ("F1", "mean")])
        l_auc = float(loro_summary.loc[name, ("ROC_AUC", "mean")])
        gap_rows.append(
            {
                "Model": name,
                "Baseline_F1": b_f1,
                "LORO_F1_mean": l_f1,
                "F1_gap": b_f1 - l_f1,
                "Baseline_AUC": b_auc,
                "LORO_AUC_mean": l_auc,
                "AUC_gap": b_auc - l_auc,
            }
        )
    generalization_gap = pd.DataFrame(gap_rows).set_index("Model").round(4)
    generalization_gap.to_csv(results_dir / "generalization_gap.csv")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    generalization_gap[["Baseline_F1", "LORO_F1_mean"]].plot(kind="bar", ax=axes[0])
    axes[0].set_title("F1: Random Split vs. Leave-One-Region-Out")
    axes[0].set_ylabel("F1 score")
    axes[0].tick_params(axis="x", rotation=20)
    per_region = loro_results.dropna(subset=["F1"]).copy()
    sns.boxplot(data=per_region, x="Model", y="F1", ax=axes[1])
    axes[1].set_title("Spread of F1 across held-out regions")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(results_dir / "loro_vs_baseline_f1.png", dpi=150, bbox_inches="tight")
    plt.close()

    per_region["Coastal"] = per_region["Group"].isin(COASTAL_DIVISIONS)
    coastal_table = (
        per_region.groupby(["Model", "Coastal"])["F1"]
        .mean()
        .unstack()
        .rename(columns={True: "Coastal_F1", False: "Inland_F1"})
    )
    coastal_table["Coastal_minus_Inland"] = coastal_table["Coastal_F1"] - coastal_table["Inland_F1"]
    coastal_table.round(4).to_csv(results_dir / "coastal_vs_inland_gap.csv")

    coastal_no_dhaka = (
        per_region[per_region["Group"] != "Dhaka"]
        .groupby(["Model", "Coastal"])["F1"]
        .mean()
        .unstack()
        .rename(columns={True: "Coastal_F1", False: "Inland_F1"})
    )
    coastal_no_dhaka["Coastal_minus_Inland"] = (
        coastal_no_dhaka["Coastal_F1"] - coastal_no_dhaka["Inland_F1"]
    )
    coastal_no_dhaka.round(4).to_csv(results_dir / "coastal_vs_inland_gap_excl_dhaka.csv")

    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=per_region, x="Group", y="F1", hue="Model")
    plt.title("Per-division LORO F1 by model")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(results_dir / "per_division_loro_f1.png", dpi=150, bbox_inches="tight")
    plt.close()

    loro_preds = collect_out_of_group_preds(df_model, FEATURE_COLS, "Division", models_fn)
    loso_preds = collect_out_of_group_preds(df_model, FEATURE_COLS, "Station", models_fn)
    loro_preds.to_csv(results_dir / "loro_oof_preds.csv", index=False)
    loso_preds.to_csv(results_dir / "loso_oof_preds.csv", index=False)

    compute_prob_metrics(loro_preds).round(4).to_csv(results_dir / "prob_metrics_loro.csv", index=False)
    compute_prob_metrics(loso_preds).round(4).to_csv(results_dir / "prob_metrics_loso.csv", index=False)

    # Prevalence-controlled gap: same division rows under random split vs LORO
    rs_rows = []
    for seed in range(N_REPEATS):
        tr, te = train_test_split(
            df_model, test_size=0.2, stratify=df_model["Flood"], random_state=seed
        )
        sc = StandardScaler().fit(tr[FEATURE_COLS])
        for name, model in models_fn().items():
            _, prob = fit_and_predict_model(
                model, name, tr[FEATURE_COLS], tr["Flood"], te[FEATURE_COLS], scaler=sc
            )
            rs_rows.append({"Seed": seed, "Model": name, "Group": "ALL", **row_metrics(te["Flood"], prob)})
            for g, idx in te.groupby("Division").indices.items():
                yy = te["Flood"].values[idx]
                if len(set(yy)) < 2:
                    continue
                rs_rows.append({"Seed": seed, "Model": name, "Group": g, **row_metrics(yy, prob[idx])})

    rs_df = pd.DataFrame(rs_rows)
    metric_cols = ["F1", "MCC", "ROC_AUC", "PR_AUC", "PR_AUC_norm"]
    rs_pooled = rs_df.query("Group == 'ALL'").groupby("Model")[metric_cols].mean()
    rs_div = rs_df.query("Group != 'ALL'").groupby(["Model", "Group"])[metric_cols].mean().reset_index()

    lo_div = pd.DataFrame(
        [
            {"Model": name, "Group": g, "N_positive": int(a["Flood"].sum()), **row_metrics(a["Flood"], a["p"])}
            for (g, name), a in loro_preds.groupby(["Group", "Model"])
        ]
    )
    lo_rel = lo_div.query("N_positive >= @MIN_RELIABLE_POSITIVES")
    pd.concat({"Random_pooled": rs_pooled, "LORO_mean": lo_rel.groupby("Model")[metric_cols].mean()}, axis=1).round(
        4
    ).to_csv(results_dir / "random_vs_loro_prob_metrics.csv")

    pc = rs_div.merge(lo_div, on=["Model", "Group"], suffixes=("_rs", "_loro"))
    for c in metric_cols:
        pc[f"gap_{c}"] = pc[f"{c}_rs"] - pc[f"{c}_loro"]
    pc["AbsRateDiff"] = (pc["Prevalence"] - pos_rate).abs()
    pc.round(4).to_csv(results_dir / "prevalence_controlled_gap_by_division.csv", index=False)

    def _sp(a: pd.Series, b: pd.Series) -> str:
        r, p = spearmanr(a, b)
        return f"{r:+.2f} (p={p:.2f})"

    prev_tests = pd.DataFrame(
        [
            {
                "Model": name,
                "n": len(a),
                "LORO_F1_vs_AbsRateDiff": _sp(a["F1_loro"], a["AbsRateDiff"]),
                "gapF1_vs_Prevalence": _sp(a["gap_F1"], a["Prevalence"]),
                "gapPRnorm_vs_Prevalence": _sp(a["gap_PR_AUC_norm"], a["Prevalence"]),
            }
            for name, a in pc.groupby("Model")
        ]
    ).set_index("Model")
    prev_tests.to_csv(results_dir / "prevalence_artefact_tests.csv")
    print("Completed LORO & LOSO evaluation. Generalization gap:")
    print(generalization_gap)


if __name__ == "__main__":
    run_loro_loso()
