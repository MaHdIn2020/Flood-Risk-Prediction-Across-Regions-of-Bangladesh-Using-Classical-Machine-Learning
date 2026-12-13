# Experimental Results (`results/`)

This folder stores verified thesis output artifacts alongside outputs regenerated when running [`src/run_all.py`](../src/run_all.py).

## Included Figures
- [`feature_correlation_matrix.png`](feature_correlation_matrix.png) — Pearson correlation heatmap across all 12 model features.
- [`loro_vs_baseline_f1.png`](loro_vs_baseline_f1.png) — Random 80/20 vs. Leave-One-Region-Out (LORO) F1 comparison and cross-division spread.
- [`per_division_loro_f1.png`](per_division_loro_f1.png) — Per-division LORO F1 by classifier (showing Dhaka as lowest and Chittagong/Mymensingh as highest).
- [`reliability_curves_loro.png`](reliability_curves_loro.png) & [`reliability_curves_loro_v2.png`](reliability_curves_loro_v2.png) — Calibration reliability curves for LightGBM under LORO (raw prior-shifted vs. OOF Platt-calibrated).
- [`shap_worst_vs_best_region.png`](shap_worst_vs_best_region.png) — `TreeExplainer` SHAP summary comparison between Dhaka (worst) and Mymensingh (best).

## Included Tables & Artifacts
- [`tuned_hyperparameters.json`](tuned_hyperparameters.json) — Selected hyperparameters from 5-fold stratified `RandomizedSearchCV`.
- [`phase1_division_summary.csv`](phase1_division_summary.csv) — Station, row, and flood prevalence summary across all 8 divisions.
- [`phase2_baseline.csv`](phase2_baseline.csv) — Single 80/20 random-split baseline metrics.
- [`generalization_gap.csv`](generalization_gap.csv) — Random-split vs. LORO F1 and ROC-AUC drop per model.
- [`coastal_vs_inland_gap.csv`](coastal_vs_inland_gap.csv) & [`coastal_vs_inland_gap_excl_dhaka.csv`](coastal_vs_inland_gap_excl_dhaka.csv) — Coastal vs. inland division comparison.
- [`region_calibration_check.csv`](region_calibration_check.csv) — Actual vs. predicted flood rate per held-out division (LightGBM).
- [`dumb_baselines_summary.csv`](dumb_baselines_summary.csv) — Majority, MonthClimatology, and Persistence floor predictors.
- [`bootstrap_ci_f1_gap.csv`](bootstrap_ci_f1_gap.csv), [`cluster_bootstrap_loso.csv`](cluster_bootstrap_loso.csv), & [`year_block_bootstrap_pooled_loro.csv`](year_block_bootstrap_pooled_loro.csv) — 5,000-draw division, division-cluster, and year-block bootstrap confidence intervals.
- [`adversarial_validation_vs_gap.csv`](adversarial_validation_vs_gap.csv) — Weather-only division distinguishability (`StratifiedGroupKFold` by station) vs. LORO loss.
- [`per_station_gap.csv`](per_station_gap.csv) — LightGBM per-station Random vs. LORO F1 gap across all 33 BMD stations.

> Running `python -m src.run_all --data data/FloodPrediction.csv` regenerates all intermediate raw fold CSVs and additional ablation/calibration tables into this folder.
