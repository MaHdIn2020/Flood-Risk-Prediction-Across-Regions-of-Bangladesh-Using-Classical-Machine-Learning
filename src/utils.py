"""Shared helper functions for data loading, model construction, metrics, calibration, and bootstraps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import (
    BOOTSTRAP_DRAWS,
    COASTAL_DIVISIONS,
    DEFAULT_TUNED_PARAMS,
    FEATURE_COLS,
    MIN_RELIABLE_POSITIVES,
    PREPARED_CSV_PATH,
    RANDOM_STATE,
    RESULTS_DIR,
    STATION_TO_DIVISION,
    TUNED_PARAMS_PATH,
)


def ensure_results_dir(results_dir: Path = RESULTS_DIR) -> Path:
    """Create the output results directory if it does not exist."""
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def load_tuned_params(path: Path = TUNED_PARAMS_PATH) -> Dict[str, dict]:
    """Load tuned hyperparameters from JSON if present, otherwise return thesis defaults."""
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {k: dict(v) for k, v in DEFAULT_TUNED_PARAMS.items()}


def load_prepared_data(path: Path = PREPARED_CSV_PATH) -> pd.DataFrame:
    """Load the cleaned, division-mapped dataset produced by 01_data_preparation."""
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {path}. Run `python -m src.01_data_preparation` first."
        )
    return pd.read_csv(path)


def clean_and_map_raw_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize raw Gauhar et al. CSV columns, map NaN labels to 0, and assign BMD divisions."""
    df = df_raw.copy()
    df.columns = [c.strip().replace("_", " ") for c in df.columns]

    rename_map = {}
    for c in df.columns:
        lc = c.lower()
        if "flood" in lc:
            rename_map[c] = "Flood"
        elif "station" in lc and "name" in lc:
            rename_map[c] = "Station"
        elif "station" in lc and ("no" in lc or "num" in lc):
            rename_map[c] = "StationNo"
        elif lc.startswith("lat"):
            rename_map[c] = "Latitude"
        elif lc.startswith("lon") or lc.startswith("long"):
            rename_map[c] = "Longitude"
        elif "alt" in lc:
            rename_map[c] = "Altitude"

    df = df.rename(columns=rename_map)
    # Blank Flood cells denote non-flood months (0), not missing observations.
    df["Flood"] = df["Flood"].fillna(0).astype(int)

    df["Division"] = df["Station"].map(STATION_TO_DIVISION)
    unmapped = sorted(df.loc[df["Division"].isna(), "Station"].unique())
    if unmapped:
        raise ValueError(f"Unmapped stations detected: {unmapped}")

    df["Coastal"] = df["Division"].isin(COASTAL_DIVISIONS)
    df["Month_sin"] = np.sin(2.0 * np.pi * df["Month"] / 12.0)
    df["Month_cos"] = np.cos(2.0 * np.pi * df["Month"] / 12.0)

    required = [c for c in FEATURE_COLS if c in df.columns] + ["Flood", "Division"]
    return df.dropna(subset=required).reset_index(drop=True)


def get_models(
    pos_rate: float,
    tuned_params: Optional[Dict[str, dict]] = None,
    random_state: int = RANDOM_STATE,
) -> Dict[str, object]:
    """Instantiate fresh, unfitted classifiers using class-weight imbalance handling."""
    tp = tuned_params if tuned_params is not None else load_tuned_params()
    scale_pos_weight = (1.0 - pos_rate) / pos_rate

    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
            C=tp.get("LogisticRegression", {}).get("C", 1.0),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=tp.get("RandomForest", {}).get("n_estimators", 400),
            max_depth=tp.get("RandomForest", {}).get("max_depth", None),
            min_samples_leaf=tp.get("RandomForest", {}).get("min_samples_leaf", 1),
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=tp.get("XGBoost", {}).get("n_estimators", 400),
            max_depth=tp.get("XGBoost", {}).get("max_depth", 5),
            learning_rate=tp.get("XGBoost", {}).get("learning_rate", 0.05),
            subsample=tp.get("XGBoost", {}).get("subsample", 1.0),
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=tp.get("LightGBM", {}).get("n_estimators", 400),
            num_leaves=tp.get("LightGBM", {}).get("num_leaves", 31),
            learning_rate=tp.get("LightGBM", {}).get("learning_rate", 0.05),
            class_weight="balanced",
            random_state=random_state,
            verbosity=-1,
        ),
    }


def fit_and_predict_model(
    model: object,
    model_name: str,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a classifier (applying scaling only for LogisticRegression) and return (y_pred, y_prob)."""
    if model_name == "LogisticRegression":
        sc = scaler if scaler is not None else StandardScaler().fit(X_train)
        Xtr_u = sc.transform(X_train)
        Xte_u = sc.transform(X_test)
    else:
        Xtr_u = X_train
        Xte_u = X_test

    model.fit(Xtr_u, y_train)
    return model.predict(Xte_u), model.predict_proba(Xte_u)[:, 1]


def evaluate_classification(
    y_true: Iterable[int], y_pred: Iterable[int], y_prob: Iterable[float]
) -> Dict[str, float]:
    """Compute core thresholded and ranking classification metrics."""
    y_true_arr = np.asarray(y_true)
    return {
        "Accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "Precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true_arr, y_prob))
        if len(set(y_true_arr)) > 1
        else np.nan,
    }


def row_metrics(
    y_true: Iterable[int], y_prob: Iterable[float], threshold: float = 0.5
) -> Dict[str, float]:
    """Compute F1, MCC, ROC-AUC, PR-AUC, and normalized PR-AUC on a prediction vector."""
    y = np.asarray(y_true)
    p = np.asarray(y_prob)
    yp = (p >= threshold).astype(int)
    prev = float(y.mean())
    ap = float(average_precision_score(y, p))
    return {
        "Prevalence": prev,
        "F1": float(f1_score(y, yp, zero_division=0)),
        "MCC": float(matthews_corrcoef(y, yp)),
        "ROC_AUC": float(roc_auc_score(y, p)),
        "PR_AUC": ap,
        "PR_AUC_norm": float((ap - prev) / (1.0 - prev)),
    }


def group_holdout_evaluation(
    df_in: pd.DataFrame,
    feature_cols: list[str],
    group_col: str,
    models_fn: Callable[[], Dict[str, object]],
) -> pd.DataFrame:
    """Evaluate leave-one-group-out splits (LORO when group_col='Division', LOSO when 'Station')."""
    rows = []
    for held_out in sorted(df_in[group_col].dropna().unique()):
        train_df = df_in[df_in[group_col] != held_out]
        test_df = df_in[df_in[group_col] == held_out]
        n_pos = int(test_df["Flood"].sum())

        if test_df["Flood"].nunique() < 2 or len(test_df) < 10:
            rows.append(
                {
                    "Group": held_out,
                    "Model": "ALL",
                    "N_test": len(test_df),
                    "N_positive": n_pos,
                    "Reliable": False,
                    "Note": "skipped: <10 rows or single class in held-out group",
                }
            )
            continue

        Xtr, Xte = train_df[feature_cols], test_df[feature_cols]
        ytr, yte = train_df["Flood"], test_df["Flood"]
        scaler = StandardScaler().fit(Xtr)

        for name, model in models_fn().items():
            y_pred, y_prob = fit_and_predict_model(model, name, Xtr, ytr, Xte, scaler=scaler)
            rows.append(
                {
                    "Group": held_out,
                    "Model": name,
                    "N_test": len(test_df),
                    "N_positive": n_pos,
                    "Reliable": n_pos >= MIN_RELIABLE_POSITIVES,
                    **evaluate_classification(yte, y_pred, y_prob),
                }
            )
    return pd.DataFrame(rows)


def logit(p: np.ndarray) -> np.ndarray:
    """Numerically clipped logit transform."""
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-z))


def to_prior(p: np.ndarray, pi_new: float) -> np.ndarray:
    """Shift balanced-prior log-odds from a class-weighted model to target prior pi_new."""
    return sigmoid(logit(p) + np.log(pi_new / (1.0 - pi_new)))


def adjust_prior_cal(p_cal: np.ndarray, pi_tr: float, pi_t: float) -> np.ndarray:
    """Bayes prior-shift correction on calibrated posteriors."""
    p_clip = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
    a = (pi_t / pi_tr) * p_clip
    b = ((1.0 - pi_t) / (1.0 - pi_tr)) * (1.0 - p_clip)
    return a / (a + b)


def saerens_em_cal(
    p_cal: np.ndarray, pi_tr: float, iters: int = 300, tol: float = 1e-8
) -> float:
    """Estimate target prevalence pi_t via Saerens et al. (2002) EM on calibrated posteriors."""
    pi_t = float(pi_tr)
    for _ in range(iters):
        post = adjust_prior_cal(p_cal, pi_tr, pi_t)
        new_pi = float(post.mean())
        if abs(new_pi - pi_t) < tol:
            pi_t = new_pi
            break
        pi_t = new_pi
    return float(np.clip(pi_t, 1e-4, 1.0 - 1e-4))


def expected_f1_cut(p: np.ndarray) -> float:
    """Label-free threshold maximizing expected F1 under predicted probabilities p."""
    order = np.argsort(-p)
    ps = p[order]
    tp = np.cumsum(ps)
    k = np.arange(1, len(p) + 1)
    return float(ps[np.argmax(2.0 * tp / (k + ps.sum()))])


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    """Return (threshold, max_f1) maximizing F1 on (y, p)."""
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2.0 * pr * rc / (pr + rc + 1e-12)
    idx = int(np.nanargmax(f1[:-1])) if len(th) else 0
    thr = float(th[idx]) if len(th) else 0.5
    return thr, float(f1[idx]) if len(th) else float(f1_score(y, (p >= 0.5).astype(int), zero_division=0))


def ece_uniform(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mk = idx == b
        if mk.any():
            ece += float(mk.mean()) * abs(float(y[mk].mean()) - float(p[mk].mean()))
    return float(ece)


def boot_ci(
    vals: Iterable[float], B: int = BOOTSTRAP_DRAWS, seed: int = RANDOM_STATE
) -> Tuple[float, float, float]:
    """Percentile 95% bootstrap confidence interval of the mean."""
    arr = np.asarray(list(vals), float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(B, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def cluster_boot(
    df_g: pd.DataFrame,
    value_col: str,
    cluster_col: str,
    B: int = BOOTSTRAP_DRAWS,
    seed: int = RANDOM_STATE,
) -> np.ndarray:
    """Resample whole clusters (divisions) with replacement for clustered LOSO CIs."""
    rng = np.random.default_rng(seed)
    clusters = df_g[cluster_col].unique()
    vals = {c: df_g.loc[df_g[cluster_col] == c, value_col].values for c in clusters}
    out = np.empty(B)
    for i in range(B):
        pick = rng.integers(0, len(clusters), len(clusters))
        v = np.concatenate([vals[clusters[j]] for j in pick])
        out[i] = v.mean()
    return out
