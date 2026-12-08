"""PyTorch Dataset for fixed-length 64,600-sample audio deepfake detection."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from src.audio.augmentation import apply_train_aug
from src.audio.preprocessing import SEG_LEN


def pad_or_crop(
    y: np.ndarray,
    target_len: int = SEG_LEN,
    random_crop: bool = True,
    det_seed: Optional[int] = None,
) -> np.ndarray:
    """Tile short clips or crop long clips (random during train, centered during eval)."""
    if len(y) == target_len:
        return y.astype(np.float32)
    if len(y) < target_len:
        n_rep = math.ceil(target_len / max(1, len(y)))
        return np.tile(y, n_rep)[:target_len].astype(np.float32)
    if random_crop:
        if det_seed is not None:
            rng = np.random.default_rng(det_seed)
            start = int(rng.integers(0, len(y) - target_len + 1))
        else:
            start = int(np.random.randint(0, len(y) - target_len + 1))
    else:
        start = (len(y) - target_len) // 2
    return y[start : start + target_len].astype(np.float32)


class DeepfakeAudioDataset(Dataset):
    """Dataset loading preprocessed 16 kHz mono WAV files from a manifest DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        path_col: str = "audio_path",
        label_col: str = "label",
        train: bool = True,
        aug_prob: float = 0.65,
        seg_len: int = SEG_LEN,
    ) -> None:
        self.paths = df[path_col].values
        self.labels = df[label_col].values.astype(np.int64)
        self.train = train
        self.aug_prob = aug_prob
        self.seg_len = seg_len

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        y, _ = sf.read(str(self.paths[idx]), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        y = pad_or_crop(y, target_len=self.seg_len, random_crop=self.train)
        if self.train and self.aug_prob > 0.0:
            y = apply_train_aug(y, p=self.aug_prob)
        return torch.from_numpy(y.astype(np.float32)), torch.tensor(self.labels[idx], dtype=torch.long)
