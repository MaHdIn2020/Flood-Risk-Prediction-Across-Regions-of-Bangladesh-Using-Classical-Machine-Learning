"""Phase 1: Load raw Gauhar et al. CSV, map stations to divisions, build features, and audit collinearity."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import DEFAULT_DATA_PATH, FEATURE_COLS, PREPARED_CSV_PATH
from src.utils import clean_and_map_raw_df, ensure_results_dir


def run_data_preparation(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Clean raw data, map stations to 8 divisions, export prepared CSV and correlation matrix."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {data_path}. Download FloodPrediction.csv from "
            "https://github.com/n-gauhar/Flood-prediction and place it there."
        )

    results_dir = ensure_results_dir()
    df_raw = pd.read_csv(data_path)
    df_model = clean_and_map_raw_df(df_raw)
    df_model.to_csv(PREPARED_CSV_PATH, index=False)

    div_summary = (
        df_model.groupby(["Division", "Coastal"])["Flood"]
        .agg(Rows="size", Flood_rows="sum", Flood_rate="mean")
        .reset_index()
    )
    div_stations = df_model.groupby("Division")["Station"].nunique().rename("Stations")
    div_summary = div_summary.merge(div_stations, on="Division")[
        ["Division", "Stations", "Rows", "Flood_rows", "Flood_rate", "Coastal"]
    ]
    div_summary.round(4).to_csv(results_dir / "phase1_division_summary.csv", index=False)

    sns.set_theme(style="whitegrid")
    corr = df_model[FEATURE_COLS].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Pearson correlation among the 12 model features")
    plt.tight_layout()
    plt.savefig(results_dir / "feature_correlation_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    high_corr = [
        (FEATURE_COLS[a], FEATURE_COLS[b], round(float(corr.iloc[a, b]), 3))
        for a in range(len(FEATURE_COLS))
        for b in range(a + 1, len(FEATURE_COLS))
        if abs(corr.iloc[a, b]) > 0.8
    ]
    print(f"Prepared {len(df_model)} rows across {df_model['Station'].nunique()} stations.")
    print(f"Global flood prevalence: {df_model['Flood'].mean():.4f}")
    print("Highly correlated pairs (|r| > 0.8):", high_corr or "none")
    return df_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Data preparation and division mapping.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to FloodPrediction.csv")
    args = parser.parse_args()
    run_data_preparation(args.data)


if __name__ == "__main__":
    main()
