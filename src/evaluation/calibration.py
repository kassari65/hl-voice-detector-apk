"""Platt Scaling probability calibration & target-FPR operating thresholds."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def logit(p: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(arr / (1.0 - arr))


def fit_platt_scaling(val_scores: np.ndarray, val_labels: np.ndarray) -> Tuple[float, float]:
    """Fit Platt Scaling parameters (a, b) on validation scores."""
    clf = LogisticRegression(C=1e6, max_iter=1000)
    clf.fit(logit(val_scores).reshape(-1, 1), np.asarray(val_labels, dtype=int))
    return float(clf.coef_[0][0]), float(clf.intercept_[0])


def calibrate_platt(raw_prob: float, a: float = 4.209179, b: float = 14.103546) -> float:
    """Apply Platt Scaling sigmoid(a * logit(p) + b) to map raw softmax score to calibrated probability."""
    p = float(np.clip(raw_prob, 1e-6, 1.0 - 1e-6))
    z = a * math.log(p / (1.0 - p)) + b
    if z >= 0:
        return float(1.0 / (1.0 + math.exp(-z)))
    ez = math.exp(z)
    return float(ez / (1.0 + ez))


def compute_operating_thresholds(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    test_generator_types: np.ndarray,
    target_fprs: Iterable[float] = (0.01, 0.02, 0.05, 0.10),
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Select thresholds strictly on validation real samples and evaluate on unseen test samples."""
    val_s = np.asarray(val_scores, dtype=np.float64)
    y_va = np.asarray(val_labels, dtype=int)
    te_s = np.asarray(test_scores, dtype=np.float64)
    y_te = np.asarray(test_labels, dtype=int)
    gt_te = np.asarray(test_generator_types, dtype=str)

    rows = []
    thr_map: Dict[str, float] = {}
    for target_fpr in target_fprs:
        thr = float(np.quantile(val_s[y_va == 0], 1.0 - target_fpr))
        pred = te_s >= thr
        rows.append(
            {
                "Target_Val_FPR_%": round(target_fpr * 100.0, 1),
                "Threshold_Raw": round(thr, 4),
                "Test_Actual_FPR_Real_%": round(float(pred[y_te == 0].mean() * 100.0), 2),
                "Test_Overall_Recall_Fake_%": round(float(pred[y_te == 1].mean() * 100.0), 2),
                "Test_Recall_TTS_%": round(float(pred[(y_te == 1) & (gt_te == "tts")].mean() * 100.0), 2),
                "Test_Recall_VC_%": round(float(pred[(y_te == 1) & (gt_te == "vc")].mean() * 100.0), 2),
                "Test_Accuracy_%": round(float((pred == y_te).mean() * 100.0), 2),
            }
        )
        thr_map[f"fpr_{int(round(target_fpr * 100))}pct"] = round(thr, 4)

    return pd.DataFrame(rows), thr_map
