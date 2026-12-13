"""Ablation & reference analyses: label structure, dumb baselines, coordinate ablation, space-time block, nested tuning."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    CUTOFF_YEAR,
    FEATURE_COLS,
    MIN_RELIABLE_POSITIVES,
    NESTED_INNER_K,
    NESTED_N_ITER,
    NOGEO_COLS,
    N_REPEATS,
    PARAM_DISTRIBUTIONS,
    RANDOM_STATE,
)
from src.utils import (
    ensure_results_dir,
    evaluate_classification,
    fit_and_predict_model,
    get_models,
    group_holdout_evaluation,
    load_prepared_data,
    load_tuned_params,
)


def run_label_structure_check(df_model: pd.DataFrame) -> None:
    """Measure regional co-occurrence, within-division agreement, and 1-month persistence of Flood labels."""
    ym = df_model.groupby(["Year", "Month"])["Flood"].agg(Flooded="sum", Stations="size")
    ym["Frac"] = ym["Flooded"] / ym["Stations"]
    flood_ym = ym[ym["Flooded"] > 0]
    share_ge_50 = float(flood_ym.loc[flood_ym["Frac"] >= 0.5, "Flooded"].sum() / ym["Flooded"].sum())

    dm = df_model.groupby(["Division", "Year", "Month"])["Flood"].agg(S="sum", N="size")
    dm = dm[dm["N"] >= 2]
    div_agreement = float(((dm["S"] == 0) | (dm["S"] == dm["N"])).mean())

    d = df_model.sort_values(["Station", "Year", "Month"]).copy()
    d["t"] = d["Year"] * 12 + d["Month"]
    d["prev"] = d.groupby("Station")["Flood"].shift(1)
    d["gap"] = d["t"] - d.groupby("Station")["t"].shift(1)
    d1 = d[d["gap"] == 1]

    print(
        f"Label structure | Flagged year-months: {len(flood_ym)}/{len(ym)} | "
        f"Share >=50% stations flagged: {share_ge_50:.3f} | "
        f"Multi-station division agreement: {div_agreement:.3f} | "
        f"P(flood|prev=1)={d1.loc[d1['prev'] == 1, 'Flood'].mean():.3f} vs "
        f"P(flood|prev=0)={d1.loc[d1['prev'] == 0, 'Flood'].mean():.3f}"
    )


def _dumb_predictions(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    pi = float(train_df["Flood"].mean())
    clim = train_df.groupby("Month")["Flood"].mean()
    p_tr = train_df["Month"].map(clim).values
    pr, rc, th = precision_recall_curve(train_df["Flood"], p_tr)
    f1s = 2.0 * pr * rc / (pr + rc + 1e-12)
    cut = th[int(np.nanargmax(f1s[:-1]))] if len(th) else 0.5
    p_c = test_df["Month"].map(clim).fillna(pi).values
    return {
        "Majority": (np.zeros(len(test_df), int), np.full(len(test_df), pi)),
        "MonthClimatology": ((p_c >= cut).astype(int), p_c),
        "Persistence": (test_df["Prev"].astype(int).values, test_df["Prev"].values.astype(float)),
    }


def run_reference_predictors(df_model: pd.DataFrame, results_dir) -> None:
    """Benchmark Majority, MonthClimatology, Persistence, and Station-Month Climatology."""
    d = df_model.sort_values(["Station", "Year", "Month"]).copy()
    d["t"] = d["Year"] * 12 + d["Month"]
    d["Prev"] = d.groupby("Station")["Flood"].shift(1)
    d["Gap"] = d["t"] - d.groupby("Station")["t"].shift(1)
    d["Prev"] = np.where(d["Gap"] == 1, d["Prev"], 0.0)
    df_lag = d.sort_index()

    rows = []
    for seed in range(N_REPEATS):
        tr, te = train_test_split(df_lag, test_size=0.2, stratify=df_lag["Flood"], random_state=seed)
        for name, (yp, pp) in _dumb_predictions(tr, te).items():
            rows.append({"Protocol": "Random 80/20", "Group": seed, "Method": name, **evaluate_classification(te["Flood"], yp, pp)})

    for g in sorted(df_lag["Division"].unique()):
        tr, te = df_lag[df_lag["Division"] != g], df_lag[df_lag["Division"] == g]
        for name, (yp, pp) in _dumb_predictions(tr, te).items():
            rows.append({"Protocol": "LORO", "Group": g, "Method": name, **evaluate_classification(te["Flood"], yp, pp)})

    dumb_df = pd.DataFrame(rows)
    dumb_df.to_csv(results_dir / "dumb_baselines_raw.csv", index=False)
    dumb_df.groupby(["Protocol", "Method"])[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]].mean().round(4).to_csv(
        results_dir / "dumb_baselines_summary.csv"
    )

    parts = []
    for tr_i, te_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(df_model, df_model["Flood"]):
        tr, te = df_model.iloc[tr_i], df_model.iloc[te_i]
        sm = tr.groupby(["Station", "Month"])["Flood"].mean()
        mm = tr.groupby("Month")["Flood"].mean()
        keys = list(zip(te["Station"], te["Month"]))
        p_sm = np.array([sm.get(k, mm[k[1]]) for k in keys])
        p_m = te["Month"].map(mm).values
        parts.append(pd.DataFrame({"y": te["Flood"].values, "p_sm": p_sm, "p_m": p_m}))

    a = pd.concat(parts)
    ref = []
    for lab, col in [("Month climatology", "p_m"), ("Station-month climatology", "p_sm")]:
        pr_, rc_, _ = precision_recall_curve(a["y"], a[col])
        f1_ = 2.0 * pr_ * rc_ / (pr_ + rc_ + 1e-12)
        ref.append(
            {
                "Predictor": lab,
                "F1@0.5": f1_score(a["y"], (a[col] >= 0.5).astype(int), zero_division=0),
                "F1_best_thr(optimistic)": float(np.nanmax(f1_[:-1])),
                "ROC_AUC": roc_auc_score(a["y"], a[col]),
                "PR_AUC": average_precision_score(a["y"], a[col]),
            }
        )
    pd.DataFrame(ref).round(4).to_csv(results_dir / "station_month_climatology_random.csv", index=False)


def run_coordinate_ablation(df_model: pd.DataFrame, models_fn, results_dir) -> None:
    """Compare Random 80/20 and LORO with and without Latitude, Longitude, and Altitude."""
    ablation_rows = []
    for label, cols in [("With coordinates", FEATURE_COLS), ("Without coordinates", NOGEO_COLS)]:
        rnd_rows = []
        for seed in range(N_REPEATS):
            tr, te = train_test_split(df_model, test_size=0.2, stratify=df_model["Flood"], random_state=seed)
            sc = StandardScaler().fit(tr[cols])
            for name, m in models_fn().items():
                yp, pp = fit_and_predict_model(m, name, tr[cols], tr["Flood"], te[cols], scaler=sc)
                rnd_rows.append({"Seed": seed, "Model": name, **evaluate_classification(te["Flood"], yp, pp)})
        rnd = pd.DataFrame(rnd_rows).groupby("Model")[["F1", "ROC_AUC"]].mean()
        lor = (
            group_holdout_evaluation(df_model, cols, "Division", models_fn)
            .query("Reliable == True")
            .dropna(subset=["F1"])
            .groupby("Model")[["F1", "ROC_AUC"]]
            .mean()
        )
        for m in rnd.index:
            ablation_rows.append(
                {
                    "Model": m,
                    "Features": label,
                    "Random_F1": rnd.loc[m, "F1"],
                    "LORO_F1": lor.loc[m, "F1"],
                    "F1_gap": rnd.loc[m, "F1"] - lor.loc[m, "F1"],
                    "Random_AUC": rnd.loc[m, "ROC_AUC"],
                    "LORO_AUC": lor.loc[m, "ROC_AUC"],
                }
            )
    pd.DataFrame(ablation_rows).round(4).set_index(["Model", "Features"]).sort_index().to_csv(
        results_dir / "coordinate_ablation.csv"
    )


def run_temporal_and_spacetime(df_model: pd.DataFrame, models_fn, results_dir) -> None:
    """Evaluate temporal holdout (<=2000 vs >2000) and joint space-time block."""
    early = df_model[df_model["Year"] <= CUTOFF_YEAR]
    late = df_model[df_model["Year"] > CUTOFF_YEAR]

    def _fit_all(tr_df, te_df):
        sc = StandardScaler().fit(tr_df[FEATURE_COLS])
        out = {}
        for name, m in models_fn().items():
            out[name] = fit_and_predict_model(
                m, name, tr_df[FEATURE_COLS], tr_df["Flood"], te_df[FEATURE_COLS], scaler=sc
            )
        return out

    st_rows, parts = [], []
    for name, (yp, pp) in _fit_all(early, late).items():
        st_rows.append({"Protocol": "Temporal-only", "Group": "all", "Model": name, "N_positive": int(late["Flood"].sum()), **evaluate_classification(late["Flood"], yp, pp)})

    for g in sorted(df_model["Division"].unique()):
        tr, te = early[early["Division"] != g], late[late["Division"] == g]
        if te["Flood"].nunique() < 2 or len(te) < 10:
            continue
        npos = int(te["Flood"].sum())
        for name, (yp, pp) in _fit_all(tr, te).items():
            st_rows.append({"Protocol": "Space-time block", "Group": g, "Model": name, "N_positive": npos, **evaluate_classification(te["Flood"], yp, pp)})
            parts.append(pd.DataFrame({"Group": g, "Model": name, "y": te["Flood"].values, "yp": yp, "pp": pp, "N_positive": npos}))

    pd.DataFrame(st_rows).to_csv(results_dir / "temporal_spacetime_raw.csv", index=False)

    st_all = pd.concat(parts, ignore_index=True)
    rel_rows = []
    for name, a in st_all.groupby("Model"):
        for lab, sub in [("reliable only (>=30 pos)", a[a["N_positive"] >= MIN_RELIABLE_POSITIVES]), ("all divisions", a)]:
            per = sub.groupby("Group").apply(lambda d: f1_score(d["y"], d["yp"], zero_division=0), include_groups=False)
            rel_rows.append(
                {
                    "Model": name,
                    "Subset": lab,
                    "N_div": sub["Group"].nunique(),
                    "Mean_div_F1": float(per.mean()),
                    "Pooled_F1": float(f1_score(sub["y"], sub["yp"])),
                    "Pooled_AUC": float(roc_auc_score(sub["y"], sub["pp"])),
                    "Pooled_PR_AUC": float(average_precision_score(sub["y"], sub["pp"])),
                }
            )
    pd.DataFrame(rel_rows).round(4).to_csv(results_dir / "spacetime_block_reliable.csv", index=False)


def run_nested_group_tuning(df_model: pd.DataFrame, tuned_params: dict, results_dir) -> None:
    """Run nested GroupKFold hyperparameter tuning inside each LORO fold vs. training-only scale_pos_weight control."""
    def _make_models(train_df: pd.DataFrame, params: dict):
        pos = float(train_df["Flood"].mean())
        return get_models(pos, params)

    nested_rows, nested_params = [], {}
    for g in sorted(df_model["Division"].unique()):
        tr, te = df_model[df_model["Division"] != g], df_model[df_model["Division"] == g]
        if te["Flood"].nunique() < 2 or len(te) < 10:
            continue
        npos = int(te["Flood"].sum())
        sc = StandardScaler().fit(tr[FEATURE_COLS])

        best = {}
        for name, est in _make_models(tr, {}).items():
            est = clone(est)
            if "n_jobs" in est.get_params():
                est.set_params(n_jobs=1)
            Xtr_u = sc.transform(tr[FEATURE_COLS]) if name == "LogisticRegression" else tr[FEATURE_COLS]
            n_grid = int(np.prod([len(v) for v in PARAM_DISTRIBUTIONS[name].values()]))
            search = RandomizedSearchCV(
                est,
                PARAM_DISTRIBUTIONS[name],
                n_iter=min(NESTED_N_ITER, n_grid),
                scoring="f1",
                cv=GroupKFold(n_splits=min(NESTED_INNER_K, tr["Division"].nunique())),
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            search.fit(Xtr_u, tr["Flood"], groups=tr["Division"])
            best[name] = search.best_params_
        nested_params[g] = best

        for tag, params in [("Control", dict(tuned_params)), ("GroupTuned", best)]:
            for name, m in _make_models(tr, params).items():
                yp, pp = fit_and_predict_model(m, name, tr[FEATURE_COLS], tr["Flood"], te[FEATURE_COLS], scaler=sc)
                nested_rows.append({"Tag": tag, "Group": g, "Model": name, "N_positive": npos, "Reliable": npos >= MIN_RELIABLE_POSITIVES, **evaluate_classification(te["Flood"], yp, pp)})
        print(f"Nested group tuning completed for held-out division: {g}")

    nested = pd.DataFrame(nested_rows)
    nested.to_csv(results_dir / "nested_group_tuning_loro_raw.csv", index=False)
    with open(results_dir / "nested_group_tuning_params.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                g: {m: {k: (None if v is None else (v.item() if hasattr(v, "item") else v)) for k, v in p.items()} for m, p in d.items()}
                for g, d in nested_params.items()
            },
            f,
            indent=2,
        )


def run_ablations(skip_nested: bool = False) -> None:
    results_dir = ensure_results_dir()
    df_model = load_prepared_data()
    pos_rate = float(df_model["Flood"].mean())
    tuned_params = load_tuned_params()
    models_fn = lambda: get_models(pos_rate, tuned_params)

    run_label_structure_check(df_model)
    run_reference_predictors(df_model, results_dir)
    run_coordinate_ablation(df_model, models_fn, results_dir)
    run_temporal_and_spacetime(df_model, models_fn, results_dir)
    if not skip_nested:
        run_nested_group_tuning(df_model, tuned_params, results_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablations, reference baselines, and nested group tuning.")
    parser.add_argument("--skip-nested", action="store_true", help="Skip slow nested GroupKFold tuning.")
    args = parser.parse_args()
    run_ablations(skip_nested=args.skip_nested)
