"""Diagnostics & mechanism: cluster/year bootstraps, adversarial weather shift, leakage ladder, and station anomalies."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.config import (
    BOOTSTRAP_DRAWS,
    FEATURE_COLS,
    MIN_RELIABLE_POSITIVES,
    NOGEO_COLS,
    RANDOM_STATE,
)
from src.utils import (
    boot_ci,
    cluster_boot,
    ensure_results_dir,
    fit_and_predict_model,
    get_models,
    load_prepared_data,
    load_tuned_params,
)


def run_cluster_and_year_bootstraps(
    df_model: pd.DataFrame,
    loro_results: pd.DataFrame,
    loso_results: pd.DataFrame,
    cal_loro_preds: pd.DataFrame,
    base_f1: pd.Series,
    results_dir,
) -> None:
    """Compute division-level, division-cluster LOSO, and year-block pooled LORO bootstrap intervals."""
    ci_rows = []
    for lvl, res in [("LORO", loro_results), ("LOSO", loso_results)]:
        for name, a in res.dropna(subset=["F1"]).query("Reliable == True").groupby("Model"):
            m, lo, hi = boot_ci(a["F1"].values)
            gm, glo, ghi = boot_ci(float(base_f1[name]) - a["F1"].values)
            ci_rows.append(
                {
                    "Level": lvl,
                    "Model": name,
                    "N_groups": len(a),
                    "F1_mean": m,
                    "F1_lo": lo,
                    "F1_hi": hi,
                    "Gap_mean": gm,
                    "Gap_lo": glo,
                    "Gap_hi": ghi,
                }
            )
    pd.DataFrame(ci_rows).round(4).to_csv(results_dir / "bootstrap_ci_f1_gap.csv", index=False)

    st_to_div = df_model.drop_duplicates("Station").set_index("Station")["Division"]
    lo = loso_results.dropna(subset=["F1"]).query("Reliable == True").copy()
    lo["Division"] = lo["Group"].map(st_to_div)
    cluster_rows = []
    for name, a in lo.groupby("Model"):
        b_mean = float(base_f1[name])
        naive = boot_ci(a["F1"].values)
        cb = cluster_boot(a, "F1", "Division")
        gcb = cluster_boot(a.assign(G=b_mean - a["F1"]), "G", "Division")
        c_lo, c_hi = float(np.percentile(cb, 2.5)), float(np.percentile(cb, 97.5))
        cluster_rows.append(
            {
                "Level": "LOSO",
                "Model": name,
                "N_stations": len(a),
                "N_div": a["Division"].nunique(),
                "F1_mean": float(a["F1"].mean()),
                "Naive_lo": naive[1],
                "Naive_hi": naive[2],
                "Cluster_lo": c_lo,
                "Cluster_hi": c_hi,
                "Width_ratio": (c_hi - c_lo) / (naive[2] - naive[1]),
                "Gap_mean": float((b_mean - a["F1"]).mean()),
                "Gap_lo_cluster": float(np.percentile(gcb, 2.5)),
                "Gap_hi_cluster": float(np.percentile(gcb, 97.5)),
            }
        )
    pd.DataFrame(cluster_rows).round(4).to_csv(results_dir / "cluster_bootstrap_loso.csv", index=False)

    year_rows = []
    for name, a in cal_loro_preds.groupby("Model"):
        yrs = df_model.loc[a["idx"].values, "Year"].values
        yp = (a["p"].values >= 0.5).astype(int)
        y = a["Flood"].values
        d = pd.DataFrame({"Year": yrs, "tp": yp & y, "fp": yp & (1 - y), "fn": (1 - yp) & y}).groupby("Year").sum()
        tp, fp, fn = d["tp"].values, d["fp"].values, d["fn"].values
        rng = np.random.default_rng(RANDOM_STATE)
        f1s = np.empty(BOOTSTRAP_DRAWS)
        for i in range(BOOTSTRAP_DRAWS):
            j = rng.integers(0, len(d), len(d))
            t_s, p_s, n_s = tp[j].sum(), fp[j].sum(), fn[j].sum()
            f1s[i] = 2.0 * t_s / (2.0 * t_s + p_s + n_s + 1e-12)
        pooled = float(2.0 * tp.sum() / (2.0 * tp.sum() + fp.sum() + fn.sum()))
        year_rows.append(
            {
                "Model": name,
                "Pooled_LORO_F1": pooled,
                "Year_block_lo": float(np.percentile(f1s, 2.5)),
                "Year_block_hi": float(np.percentile(f1s, 97.5)),
            }
        )
    pd.DataFrame(year_rows).round(4).to_csv(results_dir / "year_block_bootstrap_pooled_loro.csv", index=False)


def run_adversarial_weather_shift(df_model: pd.DataFrame, pc: pd.DataFrame, results_dir) -> None:
    """Measure weather-only distinguishability of each division via StratifiedGroupKFold by station."""
    xw = df_model[NOGEO_COLS].values
    std = df_model[NOGEO_COLS].std().values
    adv_rows, feat_rows = [], []

    for g in sorted(df_model["Division"].unique()):
        yadv = (df_model["Division"] == g).astype(int).values
        oof = np.full(len(df_model), np.nan)
        n_st = int(df_model.loc[yadv == 1, "Station"].nunique())
        if n_st >= 2:
            sg = StratifiedGroupKFold(n_splits=min(5, n_st), shuffle=True, random_state=RANDOM_STATE)
            for tr, te in sg.split(xw, yadv, groups=df_model["Station"].values):
                if len(set(yadv[tr])) < 2:
                    continue
                clf = HistGradientBoostingClassifier(max_iter=150, random_state=RANDOM_STATE).fit(xw[tr], yadv[tr])
                oof[te] = clf.predict_proba(xw[te])[:, 1]
        ok = ~np.isnan(oof)
        auc = float(roc_auc_score(yadv[ok], oof[ok])) if ok.sum() and len(set(yadv[ok])) == 2 else np.nan
        ks_list, wd_list = [], []
        for j, feat in enumerate(NOGEO_COLS):
            a_vals, b_vals = xw[yadv == 1, j], xw[yadv == 0, j]
            k_val = float(ks_2samp(a_vals, b_vals).statistic)
            w_val = float(wasserstein_distance(a_vals, b_vals) / std[j])
            ks_list.append(k_val)
            wd_list.append(w_val)
            feat_rows.append({"Division": g, "Feature": feat, "KS": k_val, "Wasserstein_std": w_val})
        adv_rows.append(
            {
                "Group": g,
                "N_stations": n_st,
                "AdvAUC_weather": auc,
                "MeanKS": float(np.mean(ks_list)),
                "MeanWass": float(np.mean(wd_list)),
                "TopShiftFeature": NOGEO_COLS[int(np.argmax(ks_list))],
            }
        )

    pd.DataFrame(feat_rows).round(4).to_csv(results_dir / "feature_shift_by_division.csv", index=False)
    dmg = pc.groupby("Group")[["Prevalence", "F1_loro", "gap_F1", "PR_AUC_norm_loro", "gap_PR_AUC_norm", "ROC_AUC_loro", "gap_ROC_AUC"]].mean().reset_index()
    adv = pd.DataFrame(adv_rows).merge(dmg, on="Group").sort_values("AdvAUC_weather", ascending=False)
    adv.round(4).to_csv(results_dir / "adversarial_validation_vs_gap.csv", index=False)

    corr_rows = []
    for xcol in ["AdvAUC_weather", "MeanKS", "MeanWass", "Prevalence"]:
        for ycol in ["gap_F1", "gap_PR_AUC_norm", "gap_ROC_AUC", "PR_AUC_norm_loro"]:
            sub = adv.dropna(subset=[xcol, ycol])
            r, p = spearmanr(sub[xcol], sub[ycol])
            corr_rows.append({"Shift_measure": xcol, "Damage": ycol, "n": len(sub), "Spearman": round(float(r), 2), "p": round(float(p), 2)})
    pd.DataFrame(corr_rows).to_csv(results_dir / "adversarial_vs_gap_spearman.csv", index=False)


def run_leakage_ladder_and_station_screening(
    df_model: pd.DataFrame,
    models_fn,
    cal_loro_preds: pd.DataFrame,
    cal_loso_preds: pd.DataFrame,
    oof_all: pd.DataFrame,
    best_model_name: str,
    results_dir,
) -> None:
    """Decompose gap into station memory vs. regional shift and screen label-quality suspect stations."""
    key = ["idx", "Model"]
    lad = (
        cal_loro_preds[key + ["Flood", "p"]].rename(columns={"p": "p_loro"})
        .merge(cal_loso_preds[key + ["p"]].rename(columns={"p": "p_loso"}), on=key)
        .merge(oof_all[key + ["p"]].rename(columns={"p": "p_rand"}), on=key)
    )
    lad["Division"] = df_model.loc[lad["idx"].values, "Division"].values
    lad["Station"] = df_model.loc[lad["idx"].values, "Station"].values

    def _m3(y: np.ndarray, p: np.ndarray):
        prev = float(y.mean())
        ap = float(average_precision_score(y, p))
        return f1_score(y, (p >= 0.5).astype(int), zero_division=0), (ap - prev) / (1.0 - prev), roc_auc_score(y, p)

    lad_rows = []
    for (g, name), a in lad.groupby(["Division", "Model"]):
        y = a["Flood"].values
        if y.sum() < MIN_RELIABLE_POSITIVES or len(set(y)) < 2:
            continue
        r = {"Division": g, "Model": name}
        for lab, col in [("Rand", "p_rand"), ("LOSO", "p_loso"), ("LORO", "p_loro")]:
            f, pn, au = _m3(y, a[col].values)
            r[f"F1_{lab}"], r[f"PRn_{lab}"], r[f"AUC_{lab}"] = f, pn, au
        lad_rows.append(r)

    ladder = pd.DataFrame(lad_rows)
    for mtr in ["F1", "PRn", "AUC"]:
        ladder[f"{mtr}_stationmem"] = ladder[f"{mtr}_Rand"] - ladder[f"{mtr}_LOSO"]
        ladder[f"{mtr}_region"] = ladder[f"{mtr}_LOSO"] - ladder[f"{mtr}_LORO"]
    ladder.round(4).to_csv(results_dir / "leakage_ladder_by_division.csv", index=False)

    # Per-station label-rainfall consistency
    rain_rows = []
    for (div, st), d in df_model.groupby(["Division", "Station"]):
        y = d["Flood"].values
        rec = {"Division": div, "Station": st, "Rows": len(d), "Pos": int(y.sum()), "Prevalence": float(y.mean())}
        if len(set(y)) == 2:
            rec["RainAUC"] = float(roc_auc_score(y, d["Rainfall"].values))
            rec["MedRain_flag"] = float(d.loc[y == 1, "Rainfall"].median())
            rec["MedRain_noflag"] = float(d.loc[y == 0, "Rainfall"].median())
        rain_rows.append(rec)
    pd.DataFrame(rain_rows).sort_values("RainAUC").round(3).to_csv(
        results_dir / "station_label_rain_consistency.csv", index=False
    )

    # Per-station LORO gap for best model
    best_lad = lad[lad["Model"] == best_model_name]
    st_rows = []
    for (g, st), d in best_lad.groupby(["Division", "Station"]):
        y = d["Flood"].values
        f_rand = float(f1_score(y, (d["p_rand"].values >= 0.5).astype(int), zero_division=0))
        f_loro = float(f1_score(y, (d["p_loro"].values >= 0.5).astype(int), zero_division=0))
        st_rows.append(
            {
                "Station": st,
                "Division": g,
                "Rows": len(d),
                "Pos": int(y.sum()),
                "F1_Rand": f_rand,
                "F1_LORO": f_loro,
                "Gap": f_rand - f_loro,
            }
        )
    st_gap = pd.DataFrame(st_rows).sort_values("Gap", ascending=False)
    st_gap.round(3).to_csv(results_dir / "per_station_gap.csv", index=False)

    # Sensitivity refits without Dhaka and without Dhaka + Srimangal
    def _rand_oof(df_in: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for tr_i, te_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(df_in, df_in["Flood"]):
            tr, te = df_in.iloc[tr_i], df_in.iloc[te_i]
            sc = StandardScaler().fit(tr[FEATURE_COLS])
            for name, m in models_fn().items():
                _, p = fit_and_predict_model(m, name, tr[FEATURE_COLS], tr["Flood"], te[FEATURE_COLS], scaler=sc)
                parts.append(pd.DataFrame({"Division": te["Division"].values, "Model": name, "Flood": te["Flood"].values, "p": p}))
        return pd.concat(parts, ignore_index=True)

    def _loro_refit(df_in: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for g in sorted(df_in["Division"].unique()):
            tr, te = df_in[df_in["Division"] != g], df_in[df_in["Division"] == g]
            sc = StandardScaler().fit(tr[FEATURE_COLS])
            for name, m in models_fn().items():
                _, p = fit_and_predict_model(m, name, tr[FEATURE_COLS], tr["Flood"], te[FEATURE_COLS], scaler=sc)
                parts.append(pd.DataFrame({"Division": g, "Model": name, "Flood": te["Flood"].values, "p": p}))
        return pd.concat(parts, ignore_index=True)

    def _div_metrics(preds: pd.DataFrame) -> pd.DataFrame:
        out = []
        for (g, name), a in preds.groupby(["Division", "Model"]):
            y = a["Flood"].values
            if y.sum() < MIN_RELIABLE_POSITIVES or len(set(y)) < 2:
                continue
            out.append(
                {
                    "Division": g,
                    "Model": name,
                    "F1": f1_score(y, (a["p"].values >= 0.5).astype(int), zero_division=0),
                    "PRn": (average_precision_score(y, a["p"].values) - y.mean()) / (1.0 - y.mean()),
                    "AUC": roc_auc_score(y, a["p"].values),
                }
            )
        return pd.DataFrame(out)

    variants = {"All stations": [], "Without Dhaka": ["Dhaka"], "Without Dhaka + Srimangal": ["Dhaka", "Srimangal"]}
    sens_rows, sens_div = [], []
    for lab, drop in variants.items():
        d_sub = df_model[~df_model["Station"].isin(drop)]
        merged = _div_metrics(_rand_oof(d_sub)).merge(_div_metrics(_loro_refit(d_sub)), on=["Division", "Model"], suffixes=("_rand", "_loro"))
        merged["Variant"] = lab
        sens_div.append(merged)
        g_df = merged.groupby("Model")[["F1_rand", "F1_loro", "PRn_rand", "PRn_loro", "AUC_rand", "AUC_loro"]].mean()
        g_df["F1_gap"] = g_df["F1_rand"] - g_df["F1_loro"]
        g_df["PRn_gap"] = g_df["PRn_rand"] - g_df["PRn_loro"]
        g_df["Variant"] = lab
        sens_rows.append(g_df.reset_index())

    pd.concat(sens_rows, ignore_index=True).round(4).to_csv(results_dir / "sensitivity_without_suspect_stations.csv", index=False)
    pd.concat(sens_div, ignore_index=True).round(4).to_csv(results_dir / "sensitivity_by_division.csv", index=False)


def run_diagnostics() -> None:
    results_dir = ensure_results_dir()
    df_model = load_prepared_data()
    pos_rate = float(df_model["Flood"].mean())
    tuned_params = load_tuned_params()
    models_fn = lambda: get_models(pos_rate, tuned_params)

    loro_results = pd.read_csv(results_dir / "phase3_loro_raw.csv")
    loso_results = pd.read_csv(results_dir / "phase3_loso_raw.csv")
    cal_loro_preds = pd.read_csv(results_dir / "cal_preds_loro.csv")
    cal_loso_preds = pd.read_csv(results_dir / "cal_preds_loso.csv")
    oof_all = pd.read_csv(results_dir / "random_oof_preds.csv")
    pc = pd.read_csv(results_dir / "prevalence_controlled_gap_by_division.csv")
    base_f1 = pd.read_csv(results_dir / "phase2_baseline_repeated.csv").groupby("Model")["F1"].mean()

    best_model_name = (
        loro_results.dropna(subset=["F1"]).query("Reliable == True").groupby("Model")["F1"].mean().idxmax()
    )
    run_cluster_and_year_bootstraps(df_model, loro_results, loso_results, cal_loro_preds, base_f1, results_dir)
    run_adversarial_weather_shift(df_model, pc, results_dir)
    run_leakage_ladder_and_station_screening(
        df_model, models_fn, cal_loro_preds, cal_loso_preds, oof_all, best_model_name, results_dir
    )
    print("Completed cluster/year bootstraps, adversarial validation, leakage ladder, and station anomaly sensitivity.")


if __name__ == "__main__":
    run_diagnostics()
