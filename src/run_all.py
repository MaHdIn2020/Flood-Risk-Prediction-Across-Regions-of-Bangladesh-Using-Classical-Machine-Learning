"""End-to-end orchestrator running all 7 modular research stages sequentially."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from src.config import DEFAULT_DATA_PATH


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete LORO Bangladesh flood prediction research pipeline."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to raw Gauhar et al. FloodPrediction.csv",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Reuse saved/default hyperparameters instead of running RandomizedSearchCV.",
    )
    parser.add_argument(
        "--skip-nested",
        action="store_true",
        help="Skip the compute-intensive nested GroupKFold tuning control in stage 04.",
    )
    args = parser.parse_args()

    print("=== [1/7] Data Preparation & Division Mapping ===")
    importlib.import_module("src.01_data_preparation").run_data_preparation(args.data)

    print("\n=== [2/7] Hyperparameter Tuning & Random 80/20 Baselines ===")
    importlib.import_module("src.02_baselines_and_tuning").run_baselines(skip_tuning=args.skip_tuning)

    print("\n=== [3/7] LORO & LOSO Evaluation, Significance & Prevalence Controls ===")
    importlib.import_module("src.03_loro_loso_evaluation").run_loro_loso()

    print("\n=== [4/7] Reference Predictors, Coordinate Ablation, Space-Time & Nested Tuning ===")
    importlib.import_module("src.04_ablations_and_reference").run_ablations(skip_nested=args.skip_nested)

    print("\n=== [5/7] Calibration, Saerens EM Prior Correction & Oracle Optimism Null ===")
    importlib.import_module("src.05_calibration_and_thresholds").run_calibration_and_thresholds()

    print("\n=== [6/7] Cluster Bootstraps, Adversarial Shift, Leakage Ladder & Station Screening ===")
    importlib.import_module("src.06_leakage_ladder_and_diagnostics").run_diagnostics()

    print("\n=== [7/7] SHAP Model-Behavior Analysis (Worst vs. Best Division) ===")
    importlib.import_module("src.07_shap_and_visualizations").run_shap_analysis()

    print("\nPipeline complete. All tables and figures exported to ./results/.")


if __name__ == "__main__":
    main()
