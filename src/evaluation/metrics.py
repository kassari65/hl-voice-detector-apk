"""ASVspoof-aligned evaluation metrics: EER, TTS/VC-balanced EER, ROC-AUC & per-generator audit."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, roc_curve


def compute_eer(
    y_true: np.ndarray,
    y_score: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Compute Equal Error Rate (%) and its corresponding decision threshold."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    fpr, tpr, thr = roc_curve(y_true, y_score, pos_label=1, sample_weight=sample_weight)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0) * 100.0
    if eer < 1e-6 and np.any(y_true == 0) and np.any(y_true == 1):
        opt_thr = float((np.max(y_score[y_true == 0]) + np.min(y_score[y_true == 1])) / 2.0)
    else:
        opt_thr = float(np.clip(thr[idx], 1e-4, 1.0 - 1e-4))
    return eer, opt_thr


def make_type_balanced_weights(df_eval: pd.DataFrame) -> np.ndarray:
    """Assign equal total weight to Real (1.0), Fake-TTS (0.5), and Fake-VC (0.5) to prevent calibration shift."""
    y = df_eval["label"].values
    gtype = df_eval["generator_type"].astype(str).values
    n_real = max(1, int((y == 0).sum()))
    n_tts = int(((y == 1) & (gtype == "tts")).sum())
    n_vc = int(((y == 1) & (gtype == "vc")).sum())
    sw = np.ones(len(df_eval), dtype=np.float64)
    if n_tts > 0 and n_vc > 0:
        sw[(y == 1) & (gtype == "tts")] = (0.5 * n_real) / n_tts
        sw[(y == 1) & (gtype == "vc")] = (0.5 * n_real) / n_vc
    elif (y == 1).sum() > 0:
        sw[y == 1] = float(n_real) / int((y == 1).sum())
    return sw


def evaluate_split_metrics(
    df_eval: pd.DataFrame,
    scores: np.ndarray,
    threshold: Optional[float] = None,
    model_tag: str = "Wav2Vec2-AASIST",
) -> Tuple[Dict[str, Any], pd.DataFrame, float]:
    """Compute overall, TTS/VC-split, and per-generator metrics on a validation or test split."""
    d = df_eval.copy()
    d["pred_score"] = np.asarray(scores, dtype=np.float64)
    y_true = d["label"].values.astype(np.int64)
    y_score = d["pred_score"].values

    pooled_eer, _ = compute_eer(y_true, y_score)
    sw = make_type_balanced_weights(d)
    bal_eer, bal_thr = compute_eer(y_true, y_score, sample_weight=sw)
    use_thr = float(bal_thr if threshold is None else threshold)

    y_pred = (y_score >= use_thr).astype(np.int64)
    acc = accuracy_score(y_true, y_pred) * 100.0
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc_val = float(roc_auc_score(y_true, y_score))

    real_mask = y_true == 0
    tts_mask = (y_true == 1) & (d["generator_type"].astype(str).values == "tts")
    vc_mask = (y_true == 1) & (d["generator_type"].astype(str).values == "vc")

    fpr_real = float(y_pred[real_mask].mean() * 100.0) if real_mask.any() else 0.0
    rec_tts = float(y_pred[tts_mask].mean() * 100.0) if tts_mask.any() else np.nan
    rec_vc = float(y_pred[vc_mask].mean() * 100.0) if vc_mask.any() else np.nan

    eer_tts = compute_eer(d[real_mask | tts_mask]["label"], d[real_mask | tts_mask]["pred_score"])[0] if tts_mask.any() else np.nan
    eer_vc = compute_eer(d[real_mask | vc_mask]["label"], d[real_mask | vc_mask]["pred_score"])[0] if vc_mask.any() else np.nan

    summary: Dict[str, Any] = {
        "Model": model_tag,
        "Threshold": round(use_thr, 4),
        "Pooled_EER_%": round(pooled_eer, 2),
        "Balanced_EER_%": round(bal_eer, 2),
        "TTS_EER_%": round(eer_tts, 2) if not np.isnan(eer_tts) else None,
        "VC_EER_%": round(eer_vc, 2) if not np.isnan(eer_vc) else None,
        "ROC_AUC": round(auc_val, 4),
        "Accuracy_%": round(acc, 2),
        "Precision_%": round(float(prec * 100.0), 2),
        "Recall_%": round(float(rec * 100.0), 2),
        "F1_%": round(float(f1 * 100.0), 2),
        "Recall_TTS_%": round(rec_tts, 2) if not np.isnan(rec_tts) else None,
        "Recall_VC_%": round(rec_vc, 2) if not np.isnan(rec_vc) else None,
        "FPR_Real_%": round(fpr_real, 2),
    }

    gen_rows = []
    for m in d[d["label"] == 1]["model"].unique():
        sub = d[(d["label"] == 0) | (d["model"] == m)]
        m_eer, _ = compute_eer(sub["label"].values, sub["pred_score"].values)
        m_auc = float(roc_auc_score(sub["label"].values, sub["pred_score"].values))
        m_only = d[d["model"] == m]
        m_rec = float((m_only["pred_score"].values >= use_thr).mean() * 100.0)
        gen_rows.append(
            {
                "Model": model_tag,
                "Generator": m,
                "Type": str(m_only["generator_type"].iloc[0]).upper(),
                "Samples": len(m_only),
                "EER_%": round(m_eer, 2),
                "ROC_AUC": round(m_auc, 4),
                "Recall_at_Thr_%": round(m_rec, 2),
            }
        )
    return summary, pd.DataFrame(gen_rows), use_thr
