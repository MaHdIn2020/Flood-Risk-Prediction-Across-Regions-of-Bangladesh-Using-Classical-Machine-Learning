"""Phase 2: Hyperparameter tuning (5-fold CV) and conventional random 80/20 baselines (1x and 10x)."""

from __future__ import annotations

import json

import lightgbm as lgb
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_COLS, N_REPEATS, PARAM_DISTRIBUTIONS, RANDOM_STATE, TUNED_PARAMS_PATH
from src.utils import (
    ensure_results_dir,
    evaluate_classification,
    fit_and_predict_model,
    get_models,
    load_prepared_data,
)


def tune_on_pooled_split(
    X_train: pd.DataFrame, y_train: pd.Series, X_train_s: pd.DataFrame
) -> dict:
    """Run 12-iter 5-fold stratified RandomizedSearchCV on the pooled training split."""
    pos_rate_train = float(y_train.mean())
    base_estimators = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            scale_pos_weight=(1.0 - pos_rate_train) / pos_rate_train,
        ),
        "LightGBM": lgb.LGBMClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, verbosity=-1
        ),
    }

    tuned = {}
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    for name, est in base_estimators.items():
        Xtr_use = X_train_s if name == "LogisticRegression" else X_train
        search = RandomizedSearchCV(
            est,
            PARAM_DISTRIBUTIONS[name],
            n_iter=12,
            scoring="f1",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(Xtr_use, y_train)
        tuned[name] = search.best_params_
        print(f"{name}: best CV F1={search.best_score_:.4f} | params={search.best_params_}")

    with open(TUNED_PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(tuned, f, indent=2)
    return tuned


def run_baselines(skip_tuning: bool = False) -> None:
    """Tune models (optional), run single 80/20 split, and run 10-seed repeated random baseline."""
    results_dir = ensure_results_dir()
    df_model = load_prepared_data()
    X, y = df_model[FEATURE_COLS], df_model["Flood"]
    pos_rate = float(y.mean())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    if skip_tuning and TUNED_PARAMS_PATH.exists():
        with open(TUNED_PARAMS_PATH, "r", encoding="utf-8") as f:
            tuned_params = json.load(f)
    else:
        tuned_params = tune_on_pooled_split(X_train, y_train, X_train_s)

    single_rows = []
    for name, model in get_models(pos_rate, tuned_params).items():
        y_pred, y_prob = fit_and_predict_model(model, name, X_train, y_train, X_test, scaler=scaler)
        single_rows.append({"Model": name, **evaluate_classification(y_test, y_pred, y_prob)})
    baseline_results = pd.DataFrame(single_rows).set_index("Model").round(4)
    baseline_results.to_csv(results_dir / "phase2_baseline.csv")

    repeat_rows = []
    for seed in range(N_REPEATS):
        Xtr_r, Xte_r, ytr_r, yte_r = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed
        )
        scaler_r = StandardScaler().fit(Xtr_r)
        for name, model in get_models(pos_rate, tuned_params).items():
            y_pred, y_prob = fit_and_predict_model(
                model, name, Xtr_r, ytr_r, Xte_r, scaler=scaler_r
            )
            repeat_rows.append(
                {"Seed": seed, "Model": name, **evaluate_classification(yte_r, y_pred, y_prob)}
            )

    baseline_repeated = pd.DataFrame(repeat_rows)
    baseline_repeated.to_csv(results_dir / "phase2_baseline_repeated.csv", index=False)

    summary = (
        baseline_repeated.groupby("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.to_csv(results_dir / "phase2_baseline_repeated_summary.csv")
    print("\n10-seed Random 80/20 Baseline Summary:")
    print(summary)


if __name__ == "__main__":
    run_baselines()
