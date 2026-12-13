"""Phase 4: SHAP TreeExplainer analysis comparing the worst- vs. best-generalizing held-out divisions."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_COLS
from src.utils import ensure_results_dir, get_models, load_prepared_data, load_tuned_params


def shap_values_for_region(
    df_model: pd.DataFrame, held_out_region: str, model_name: str, models_fn
) -> tuple[np.ndarray, pd.DataFrame]:
    """Train model_name on all divisions except held_out_region and compute SHAP values on held-out rows."""
    train_df = df_model[df_model["Division"] != held_out_region]
    test_df = df_model[df_model["Division"] == held_out_region]
    Xtr, Xte = train_df[FEATURE_COLS], test_df[FEATURE_COLS]
    ytr = train_df["Flood"]

    model = models_fn()[model_name]
    if model_name == "LogisticRegression":
        sc = StandardScaler().fit(Xtr)
        model.fit(sc.transform(Xtr), ytr)
        explainer = shap.LinearExplainer(model, sc.transform(Xtr))
        sv = explainer.shap_values(sc.transform(Xte))
    else:
        model.fit(Xtr, ytr)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xte)
        if isinstance(sv, list):
            sv = sv[1]
    return sv, Xte


def run_shap_analysis() -> None:
    """Identify best/worst divisions for the top LORO model and export SHAP plots and feature rankings."""
    results_dir = ensure_results_dir()
    df_model = load_prepared_data()
    pos_rate = float(df_model["Flood"].mean())
    tuned_params = load_tuned_params()
    models_fn = lambda: get_models(pos_rate, tuned_params)

    loro_results = pd.read_csv(results_dir / "phase3_loro_raw.csv").dropna(subset=["F1"])
    best_model_name = loro_results.query("Reliable == True").groupby("Model")["F1"].mean().idxmax()

    ranked = loro_results[loro_results["Model"] == best_model_name].sort_values("F1")
    worst_region = str(ranked.iloc[0]["Group"])
    best_region = str(ranked.iloc[-1]["Group"])
    print(f"Best LORO model: {best_model_name} | Worst: {worst_region} (F1={ranked.iloc[0]['F1']:.3f}) | Best: {best_region} (F1={ranked.iloc[-1]['F1']:.3f})")

    sv_worst, Xte_worst = shap_values_for_region(df_model, worst_region, best_model_name, models_fn)
    sv_best, Xte_best = shap_values_for_region(df_model, best_region, best_model_name, models_fn)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plt.sca(axes[0])
    shap.summary_plot(sv_worst, Xte_worst, show=False, plot_size=None)
    axes[0].set_title(f"SHAP — held-out {worst_region} (worst F1)")

    plt.sca(axes[1])
    shap.summary_plot(sv_best, Xte_best, show=False, plot_size=None)
    axes[1].set_title(f"SHAP — held-out {best_region} (best F1)")

    plt.tight_layout()
    fig.savefig(results_dir / "shap_worst_vs_best_region.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    def _mean_abs(sv: np.ndarray, Xte: pd.DataFrame, region: str) -> pd.DataFrame:
        return pd.DataFrame(
            {"Feature": Xte.columns, "Mean_abs_SHAP": np.abs(sv).mean(axis=0), "Region": region}
        ).sort_values("Mean_abs_SHAP", ascending=False)

    shap_table = pd.concat([_mean_abs(sv_worst, Xte_worst, worst_region), _mean_abs(sv_best, Xte_best, best_region)])
    shap_table.round(4).to_csv(results_dir / "shap_feature_importance_worst_vs_best.csv", index=False)
    print("Saved SHAP plot and summary table to results/.")


if __name__ == "__main__":
    run_shap_analysis()
