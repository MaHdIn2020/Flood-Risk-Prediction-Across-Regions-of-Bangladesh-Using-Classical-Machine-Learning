"""Post-hoc remedies & calibration: thresholds, Platt scaling, Saerens EM prior correction, reliability plots, oracle null."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, precision_recall_curve
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_COLS, INNER_GROUP_FOLDS, MIN_RELIABLE_POSITIVES, RANDOM_STATE
from src.utils import (
    adjust_prior_cal,
    best_f1_threshold,
    ece_uniform,
    ensure_results_dir,
    expected_f1_cut,
    fit_and_predict_model,
    get_models,
    load_prepared_data,
    load_tuned_params,
    logit,
    saerens_em_cal,
    to_prior,
)


def evaluate_val_and_oracle_thresholds(
    df_in: pd.DataFrame, group_col: str, models_fn, val_frac: float = 0.15
) -> pd.DataFrame:
    """Evaluate default 0.5, random-slice validation-tuned threshold, and upper-bound oracle threshold."""
    rows = []
    for held_out in sorted(df_in[group_col].dropna().unique()):
        train_df = df_in[df_in[group_col] != held_out]
        test_df = df_in[df_in[group_col] == held_out]
        n_pos = int(test_df["Flood"].sum())
        if test_df["Flood"].nunique() < 2 or len(test_df) < 10:
            continue

        tr_in, val_in = train_test_split(
            train_df, test_size=val_frac, stratify=train_df["Flood"], random_state=RANDOM_STATE
        )
        sc = StandardScaler().fit(tr_in[FEATURE_COLS])
        for name, model in models_fn().items():
            if name == "LogisticRegression":
                Xtr_u, Xval_u, Xte_u = (
                    sc.transform(tr_in[FEATURE_COLS]),
                    sc.transform(val_in[FEATURE_COLS]),
                    sc.transform(test_df[FEATURE_COLS]),
                )
            else:
                Xtr_u, Xval_u, Xte_u = tr_in[FEATURE_COLS], val_in[FEATURE_COLS], test_df[FEATURE_COLS]

            model.fit(Xtr_u, tr_in["Flood"])
            p_val = model.predict_proba(Xval_u)[:, 1]
            p_test = model.predict_proba(Xte_u)[:, 1]
            y_test = test_df["Flood"].values

            val_thr, _ = best_f1_threshold(val_in["Flood"].values, p_val)
            oracle_thr, oracle_f1 = best_f1_threshold(y_test, p_test)
            rows.append(
                {
                    "Group": held_out,
                    "Model": name,
                    "N_test": len(test_df),
                    "N_positive": n_pos,
                    "Reliable": n_pos >= MIN_RELIABLE_POSITIVES,
                    "Default_F1": round(float(f1_score(y_test, (p_test >= 0.5).astype(int), zero_division=0)), 4),
                    "Val_tuned_threshold": round(val_thr, 3),
                    "Val_tuned_F1": round(float(f1_score(y_test, (p_test >= val_thr).astype(int), zero_division=0)), 4),
                    "Oracle_threshold": round(oracle_thr, 3),
                    "Oracle_F1": round(oracle_f1, 4),
                }
            )
    return pd.DataFrame(rows)


def run_region_aware_calibration_and_em(
    df_in: pd.DataFrame, group_col: str, models_fn, k: int = INNER_GROUP_FOLDS
):
    """Fit inner GroupKFold Platt scaling + OOFThr + Saerens EM prior correction inside each held-out fold."""
    rows, store = [], []
    for g in sorted(df_in[group_col].dropna().unique()):
        tr, te = df_in[df_in[group_col] != g], df_in[df_in[group_col] == g]
        if te["Flood"].nunique() < 2 or len(te) < 10:
            continue
        n_pos = int(te["Flood"].sum())
        ytr, yte = tr["Flood"].values, te["Flood"].values
        pi_tr, pi_true = float(ytr.mean()), float(yte.mean())
        gkf = GroupKFold(n_splits=min(k, tr[group_col].nunique()))
        folds = list(gkf.split(tr, ytr, groups=tr[group_col].values))

        for name in models_fn().keys():
            Xtr_all, Xte = tr[FEATURE_COLS].values, te[FEATURE_COLS].values
            oof = np.zeros(len(tr))
            for a, b in folds:
                sc_in = StandardScaler().fit(Xtr_all[a])
                _, oof[b] = fit_and_predict_model(
                    models_fn()[name], name, Xtr_all[a], ytr[a], Xtr_all[b], scaler=sc_in
                )
            sc_full = StandardScaler().fit(Xtr_all)
            _, p_test = fit_and_predict_model(
                models_fn()[name], name, Xtr_all, ytr, Xte, scaler=sc_full
            )

            platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(oof).reshape(-1, 1), ytr)
            p_cal = platt.predict_proba(logit(p_test).reshape(-1, 1))[:, 1]
            oof_thr, _ = best_f1_threshold(ytr, oof)
            _, oracle_f1 = best_f1_threshold(yte, p_test)
            pi_em = saerens_em_cal(p_cal, pi_tr)

            row = {
                "Group": g,
                "Model": name,
                "N_positive": n_pos,
                "Reliable": n_pos >= MIN_RELIABLE_POSITIVES,
                "Pi_train": pi_tr,
                "Pi_EM": pi_em,
                "Pi_true": pi_true,
                "Default_F1": f1_score(yte, (p_test >= 0.5).astype(int), zero_division=0),
                "OOFThr_F1": f1_score(yte, (p_test >= oof_thr).astype(int), zero_division=0),
                "Oracle_F1": oracle_f1,
                "Cal@0.5_F1": f1_score(yte, (p_cal >= 0.5).astype(int), zero_division=0),
                "Cal@ExpF1_F1": f1_score(yte, (p_cal >= expected_f1_cut(p_cal)).astype(int), zero_division=0),
            }
            for tag, pi in [("CalEM", pi_em), ("CalKnown", pi_true)]:
                pp = adjust_prior_cal(p_cal, pi_tr, pi)
                row[f"{tag}@0.5_F1"] = f1_score(yte, (pp >= 0.5).astype(int), zero_division=0)
                row[f"{tag}@ExpF1_F1"] = f1_score(yte, (pp >= expected_f1_cut(pp)).astype(int), zero_division=0)
            rows.append(row)
            store.append(
                pd.DataFrame(
                    {
                        "idx": te.index.values,
                        "Group": g,
                        "Model": name,
                        "Flood": yte,
                        "p": p_test,
                        "p_cal": p_cal,
                        "pi_tr": pi_tr,
                    }
                )
            )
    return pd.DataFrame(rows), pd.concat(store, ignore_index=True)


def plot_reliability_curves(cal_loro_preds: pd.DataFrame, best_model_name: str, results_dir) -> None:
    """Plot 5-bin uniform reliability diagrams (raw prior-shifted vs. OOF Platt-calibrated) and save ECE/Brier."""
    cp_parts = []
    for (_, _), a in cal_loro_preds.groupby(["Group", "Model"]):
        a = a.copy()
        a["p_shift"] = to_prior(a["p"].values, float(a["pi_tr"].iloc[0]))
        cp_parts.append(a)
    cp = pd.concat(cp_parts, ignore_index=True)

    def _plot_block(axes, pcol: str, label: str, n_bins: int = 5, min_n: int = 5) -> None:
        divs = sorted(cp["Group"].unique())
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        for k, g in enumerate(divs):
            r, c = divmod(k, 4)
            ax, axh = axes[2 * r, c], axes[2 * r + 1, c]
            a = cp[(cp["Group"] == g) & (cp["Model"] == best_model_name)]
            p, y = a[pcol].values, a["Flood"].values
            idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
            xs, ys, ns = [], [], []
            for b in range(n_bins):
                mk = idx == b
                if mk.sum() >= min_n:
                    xs.append(p[mk].mean())
                    ys.append(y[mk].mean())
                    ns.append(int(mk.sum()))
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.plot(xs, ys, "-", color="C0", lw=1)
            ax.scatter(xs, ys, s=np.array(ns) / max(ns) * 220 + 15 if ns else 15, color="C0", zorder=3)
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{g} | rate {y.mean():.2f} | ECE {ece_uniform(y, p):.3f}", fontsize=9)
            axh.hist(p, bins=bins, color="gray")
            axh.set_yscale("log")
            axh.set_xlim(-0.03, 1.03)
            if c == 0:
                ax.set_ylabel(label, fontsize=8)

    fig, axes = plt.subplots(8, 4, figsize=(13, 22), gridspec_kw={"height_ratios": [3, 1] * 4})
    _plot_block(axes[:4], "p_shift", "raw (shifted to train prior)")
    _plot_block(axes[4:], "p_cal", "OOF Platt-calibrated")
    fig.suptitle(f"Reliability, {best_model_name}, LORO (Top: raw shifted | Bottom: OOF Platt)", y=0.995)
    plt.tight_layout()
    fig.savefig(results_dir / "reliability_curves_loro_v2.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    ece_rows = []
    for (g, name), a in cp.groupby(["Group", "Model"]):
        y = a["Flood"].values
        ece_rows.append(
            {
                "Group": g,
                "Model": name,
                "ECE_raw_shift": ece_uniform(y, a["p_shift"].values),
                "ECE_cal": ece_uniform(y, a["p_cal"].values),
                "Brier_raw_shift": brier_score_loss(y, a["p_shift"].values),
                "Brier_cal": brier_score_loss(y, a["p_cal"].values),
            }
        )
    pd.DataFrame(ece_rows).round(4).to_csv(results_dir / "ece_brier_before_after_calibration.csv", index=False)


def run_oracle_optimism_null(
    df_model: pd.DataFrame,
    models_fn,
    cal_loro_preds: pd.DataFrame,
    cal_loso_preds: pd.DataFrame,
    base_f1_mean: pd.Series,
    results_dir,
) -> pd.DataFrame:
    """Compare in-sample and cross-fitted oracle gains against a no-shift random-OOF null."""
    def _crossfit_oracle(y: np.ndarray, p: np.ndarray, reps: int = 20, seed: int = 0) -> float:
        rng = np.random.default_rng(seed)
        n, out = len(y), []
        for _ in range(reps):
            perm = rng.permutation(n)
            a, b = perm[: n // 2], perm[n // 2 :]
            for tr, te in [(a, b), (b, a)]:
                if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                    continue
                t, _ = best_f1_threshold(y[tr], p[tr])
                out.append(f1_score(y[te], (p[te] >= t).astype(int), zero_division=0))
        return float(np.mean(out)) if out else np.nan

    def _oracle_table(preds: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for (g, name), a in preds.groupby(["Group", "Model"]):
            y, p = a["Flood"].values, a["p"].values
            if y.sum() < MIN_RELIABLE_POSITIVES:
                continue
            rows.append(
                {
                    "Group": g,
                    "Model": name,
                    "Default": f1_score(y, (p >= 0.5).astype(int), zero_division=0),
                    "Oracle_insample": best_f1_threshold(y, p)[1],
                    "Oracle_crossfit": _crossfit_oracle(y, p),
                }
            )
        return pd.DataFrame(rows)

    oof_parts = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for tr_i, te_i in skf.split(df_model, df_model["Flood"]):
        tr, te = df_model.iloc[tr_i], df_model.iloc[te_i]
        sc = StandardScaler().fit(tr[FEATURE_COLS])
        for name, m in models_fn().items():
            _, prob = fit_and_predict_model(m, name, tr[FEATURE_COLS], tr["Flood"], te[FEATURE_COLS], scaler=sc)
            oof_parts.append(
                pd.DataFrame({"idx": te.index.values, "Model": name, "Flood": te["Flood"].values, "p": prob})
            )
    oof_all = pd.concat(oof_parts, ignore_index=True)
    oof_all["Station"] = df_model.loc[oof_all["idx"].values, "Station"].values
    oof_all["Division"] = df_model.loc[oof_all["idx"].values, "Division"].values
    oof_all.to_csv(results_dir / "random_oof_preds.csv", index=False)

    res = {
        "LOSO": _oracle_table(cal_loso_preds),
        "RandomOOF_station": _oracle_table(oof_all.assign(Group=oof_all["Station"])),
        "LORO": _oracle_table(cal_loro_preds),
        "RandomOOF_division": _oracle_table(oof_all.assign(Group=oof_all["Division"])),
    }

    summ = {}
    for k, t in res.items():
        s = t.groupby("Model")[["Default", "Oracle_insample", "Oracle_crossfit"]].mean()
        s["Gain_insample"] = s["Oracle_insample"] - s["Default"]
        s["Gain_crossfit"] = s["Oracle_crossfit"] - s["Default"]
        summ[k] = s
    pd.concat(summ, axis=1).round(4).to_csv(results_dir / "oracle_optimism_null.csv")

    closed_rows = []
    for shifted, ctrl, lvl in [("LOSO", "RandomOOF_station", "station"), ("LORO", "RandomOOF_division", "division")]:
        for name in summ[shifted].index:
            s, c = summ[shifted].loc[name], summ[ctrl].loc[name]
            gap = float(base_f1_mean[name] - s["Default"])
            closed_rows.append(
                {
                    "Level": lvl,
                    "Model": name,
                    "Gap_default": gap,
                    "Closed_insample": s["Gain_insample"] / gap,
                    "Closed_crossfit": s["Gain_crossfit"] / gap,
                    "NullGain_insample(randomOOF)": c["Gain_insample"],
                    "NullGain_crossfit(randomOOF)": c["Gain_crossfit"],
                    "ShiftGain_crossfit": s["Gain_crossfit"] - c["Gain_crossfit"],
                    "ShiftGain_insample": s["Gain_insample"] - c["Gain_insample"],
                }
            )
    pd.DataFrame(closed_rows).round(4).to_csv(results_dir / "oracle_closed_vs_null.csv", index=False)
    return oof_all


def run_calibration_and_thresholds() -> None:
    results_dir = ensure_results_dir()
    df_model = load_prepared_data()
    pos_rate = float(df_model["Flood"].mean())
    tuned_params = load_tuned_params()
    models_fn = lambda: get_models(pos_rate, tuned_params)

    baseline_rep = pd.read_csv(results_dir / "phase2_baseline_repeated.csv")
    base_f1_mean = baseline_rep.groupby("Model")["F1"].mean()

    thr_loro = evaluate_val_and_oracle_thresholds(df_model, "Division", models_fn)
    thr_loso = evaluate_val_and_oracle_thresholds(df_model, "Station", models_fn)
    thr_loro.to_csv(results_dir / "phase3_loro_threshold_experiment.csv", index=False)
    thr_loso.to_csv(results_dir / "phase3_loso_threshold_experiment.csv", index=False)

    cal_loro, cal_loro_preds = run_region_aware_calibration_and_em(df_model, "Division", models_fn)
    cal_loso, cal_loso_preds = run_region_aware_calibration_and_em(df_model, "Station", models_fn)
    cal_loro.round(4).to_csv(results_dir / "cal_prior_shift_loro.csv", index=False)
    cal_loso.round(4).to_csv(results_dir / "cal_prior_shift_loso.csv", index=False)
    cal_loro_preds.to_csv(results_dir / "cal_preds_loro.csv", index=False)
    cal_loso_preds.to_csv(results_dir / "cal_preds_loso.csv", index=False)

    best_model_name = (
        cal_loro.query("Reliable == True").groupby("Model")["Default_F1"].mean().idxmax()
    )
    plot_reliability_curves(cal_loro_preds, best_model_name, results_dir)
    run_oracle_optimism_null(df_model, models_fn, cal_loro_preds, cal_loso_preds, base_f1_mean, results_dir)
    print(f"Completed calibration, Saerens EM, reliability curves, and oracle optimism null (best={best_model_name}).")


if __name__ == "__main__":
    run_calibration_and_thresholds()
