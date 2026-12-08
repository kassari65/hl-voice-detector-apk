"""Low-level acoustic feature extraction & shortcut leakage audit (Notebook 04 / 06)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import roc_auc_score

FEATURE_COLUMNS: List[str] = [
    "duration",
    "rms_db",
    "peak",
    "noise_floor_db",
    "snr_db",
    "silence_ratio",
    "digital_zero_ratio",
    "lead_sil",
    "trail_sil",
    "cutoff_hz",
    "hf_ratio",
    "centroid",
    "flatness",
    "dc_offset",
]


def extract_acoustic_features(
    audio: str | Path | np.ndarray,
    sr: int = 16000,
) -> Dict[str, float | str]:
    """Compute the 14 acoustic shortcut audit features (`quick_feat`)."""
    path_label = ""
    if isinstance(audio, (str, Path)):
        path_label = str(audio)
        y, sr = sf.read(path_label, dtype="float32")
    else:
        y = np.asarray(audio, dtype=np.float32)

    if y.ndim > 1:
        y = y.mean(axis=1).astype(np.float32)

    hop, frame = 160, 400
    fr = librosa.util.frame(np.pad(y, (0, frame)), frame_length=frame, hop_length=hop)
    e_db = 10.0 * np.log10(np.mean(fr ** 2, axis=0) + 1e-12)
    thr = float(e_db.max()) - 40.0
    sil = e_db < thr
    voiced = np.where(~sil)[0]

    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    ltas_db = 10.0 * np.log10(S.mean(axis=1) + 1e-12)
    above = np.where(ltas_db > float(ltas_db.max()) - 60.0)[0]

    return {
        "path": path_label,
        "duration": float(len(y) / sr),
        "rms_db": float(20.0 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)),
        "peak": float(np.max(np.abs(y))) if len(y) else 0.0,
        "dc_offset": float(np.mean(y)) if len(y) else 0.0,
        "clip_ratio": float(np.mean(np.abs(y) >= 0.999)) if len(y) else 0.0,
        "silence_ratio": float(sil.mean()),
        "lead_sil": float(voiced[0] * hop / sr) if len(voiced) else float(len(y) / sr),
        "trail_sil": float((len(sil) - 1 - voiced[-1]) * hop / sr) if len(voiced) else float(len(y) / sr),
        "noise_floor_db": float(np.percentile(e_db, 10)),
        "snr_db": float(np.percentile(e_db, 90) - np.percentile(e_db, 10)),
        "cutoff_hz": float(freqs[above[-1]]) if len(above) else 0.0,
        "hf_ratio": float(S[freqs > 4000].sum() / (S.sum() + 1e-12)),
        "centroid": float(librosa.feature.spectral_centroid(S=np.sqrt(S), sr=sr).mean()),
        "flatness": float(librosa.feature.spectral_flatness(S=np.sqrt(S)).mean()),
        "digital_zero_ratio": float(np.mean(y == 0)) if len(y) else 0.0,
    }


def compute_single_feature_auc(
    df: pd.DataFrame,
    label_col: str = "label",
    feature_cols: List[str] | None = None,
) -> pd.DataFrame:
    """Rank every low-level feature by symmetric single-feature ROC-AUC to detect shortcuts."""
    cols = feature_cols or FEATURE_COLUMNS
    rows = []
    y = df[label_col].values.astype(int)
    for c in cols:
        raw_auc = float(roc_auc_score(y, df[c].values))
        sym_auc = max(raw_auc, 1.0 - raw_auc)
        rows.append(
            {
                "feature": c,
                "auc": round(sym_auc, 4),
                "direction": "Fake > Real" if raw_auc >= 0.5 else "Real > Fake",
                "real_median": round(float(df[y == 0][c].median()), 4),
                "fake_median": round(float(df[y == 1][c].median()), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)
