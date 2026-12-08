"""Symmetric DSP preprocessing pipeline for shortcut mitigation (training & inference)."""

from __future__ import annotations

import hashlib
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

DEFAULT_SR = 16000
SEG_LEN = 64600   # ~4.0375s at 16 kHz (Tak et al., AASIST / SSL-AASIST standard)
HOP_LEN = 32000   # 2.0s sliding window hop for inference


def _build_filters(
    sr: int = DEFAULT_SR,
    highpass_hz: float = 30.0,
    lowpass_hz: float = 7200.0,
) -> Tuple[np.ndarray, np.ndarray]:
    sos_hp = butter(4, highpass_hz, btype="highpass", fs=sr, output="sos")
    sos_lp = butter(8, lowpass_hz, btype="lowpass", fs=sr, output="sos")
    return sos_hp, sos_lp


def decode_to_16k_mono(
    audio_path: str | Path,
    target_sr: int = DEFAULT_SR,
    max_sec: float | None = 60.0,
) -> np.ndarray:
    """Decode any audio/video container (.wav, .mp3, .m4a, .ogg, .opus, .webm) to 16 kHz mono float32."""
    raw_path = Path(audio_path)
    if not raw_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {raw_path}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and raw_path.suffix.lower() != ".wav":
        with tempfile.TemporaryDirectory(prefix="hl_dec_") as td:
            wav_out = Path(td) / "decoded.wav"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(raw_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(target_sr),
            ]
            if max_sec is not None:
                cmd.extend(["-t", str(max_sec)])
            cmd.extend(["-f", "wav", "-acodec", "pcm_f32le", str(wav_out)])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0 or not wav_out.is_file():
                raise RuntimeError(f"ffmpeg failed to decode {raw_path}: {proc.stderr.strip()}")
            y, sr = sf.read(str(wav_out), dtype="float32", always_2d=True)
    else:
        y, sr = sf.read(str(raw_path), dtype="float32", always_2d=True)

    y = y.mean(axis=1).astype(np.float32)
    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        y = resample_poly(y, target_sr // g, sr // g).astype(np.float32)

    if max_sec is not None:
        max_samples = int(max_sec * target_sr)
        if len(y) > max_samples:
            y = y[:max_samples]
    return y


def soft_limit(y: np.ndarray, ceil: float = 0.92, knee: float = 0.78) -> np.ndarray:
    """Smooth tanh peak limiter above `knee` up to `ceil` to prevent hard clipping distortion."""
    out = y.copy()
    abs_y = np.abs(out)
    over = abs_y > knee
    if np.any(over):
        scale = ceil - knee
        out[over] = np.sign(out[over]) * (knee + scale * np.tanh((abs_y[over] - knee) / scale))
    return np.clip(out, -ceil, ceil).astype(np.float32)


def vad_trim_with_buffer(
    y: np.ndarray,
    sr: int = DEFAULT_SR,
    buf_sec: float = 0.20,
    threshold_db: float = 40.0,
) -> np.ndarray:
    """Log-energy endpoint detection (25ms frame / 10ms hop) preserving a natural buffer at both ends."""
    frame_len, hop_len = int(0.025 * sr), int(0.010 * sr)
    if len(y) < frame_len:
        return y.astype(np.float32)

    y_pad = np.pad(y, (0, frame_len))
    n_frames = 1 + (len(y_pad) - frame_len) // hop_len
    strides = (y_pad.strides[0] * hop_len, y_pad.strides[0])
    frames = np.lib.stride_tricks.as_strided(y_pad, shape=(n_frames, frame_len), strides=strides)
    e_db = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    voiced = np.where(e_db >= float(np.max(e_db)) - threshold_db)[0]
    if len(voiced) == 0:
        return np.array([], dtype=np.float32)

    buf_samples = int(buf_sec * sr)
    start = max(0, int(voiced[0] * hop_len) - buf_samples)
    end = min(len(y), int((voiced[-1] + 1) * hop_len) + buf_samples)
    return y[start:end].astype(np.float32)


def preprocess_waveform_train(
    y: np.ndarray,
    sample_id: str,
    sr: int = DEFAULT_SR,
    highpass_hz: float = 30.0,
    lowpass_hz: float = 7200.0,
    vad_buf_sec: float = 0.20,
    min_dur_sec: float = 1.0,
    target_rms_db: float = -20.0,
    rms_jitter_db: float = 0.5,
    limiter_ceil: float = 0.92,
    dither_dbfs: float = -68.0,
    seed: int = 42,
) -> Tuple[str, np.ndarray]:
    """Symmetric training-dataset DSP pipeline (Notebook 04 v3).

    Applies identical filtering, VAD trimming, soft limiting, post-limiter RMS normalization
    with symmetric ±0.5 dB jitter, and -68 dBFS thermal micro-dither to both Real and Fake samples.
    """
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    raw_rms = float(np.sqrt(np.mean(y ** 2)))
    if raw_rms < 10.0 ** (-48.0 / 20.0):
        return "dropped_silent", np.array([], dtype=np.float32)

    sos_hp, sos_lp = _build_filters(sr=sr, highpass_hz=highpass_hz, lowpass_hz=lowpass_hz)
    y = y - float(np.mean(y))
    y = sosfiltfilt(sos_hp, y).astype(np.float32)
    y = sosfiltfilt(sos_lp, y).astype(np.float32)

    y = vad_trim_with_buffer(y, sr=sr, buf_sec=vad_buf_sec)
    if len(y) / sr < min_dur_sec:
        return "dropped_short", np.array([], dtype=np.float32)

    rms1 = float(np.sqrt(np.mean(y ** 2)))
    if rms1 < 1e-5:
        return "dropped_silent", np.array([], dtype=np.float32)

    h_seed = int(hashlib.md5(f"{seed}_{sample_id}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(h_seed)
    target_db = target_rms_db + float(rng.uniform(-rms_jitter_db, rms_jitter_db))
    target_rms = 10.0 ** (target_db / 20.0)

    y = y * (target_rms / rms1)
    y = soft_limit(y, ceil=limiter_ceil, knee=0.78)
    rms2 = float(np.sqrt(np.mean(y ** 2)))
    if rms2 > 1e-6:
        gain_fix = min(target_rms / rms2, 0.985 / (float(np.max(np.abs(y))) + 1e-9))
        y = y * gain_fix

    dither_std = 10.0 ** (dither_dbfs / 20.0)
    y = y + rng.normal(0.0, dither_std, size=len(y)).astype(np.float32)
    y = y - float(np.mean(y))
    y = np.clip(y, -0.99, 0.99).astype(np.float32)
    return "ok", y


def preprocess_waveform_inference(
    y: np.ndarray,
    sr: int = DEFAULT_SR,
    highpass_hz: float = 30.0,
    lowpass_hz: float = 7200.0,
    vad_buf_sec: float = 0.20,
    target_rms_db: float = -20.0,
    min_dur_sec: float = 0.35,
) -> Tuple[np.ndarray, float]:
    """Deterministic inference DSP pipeline matching `backend/app.py` bit-for-bit."""
    if len(y) < int(min_dur_sec * sr):
        raise ValueError(f"Audio is too short (< {min_dur_sec:.2f}s).")

    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    y = y - float(np.mean(y))

    if float(np.sqrt(np.mean(y ** 2) + 1e-12)) < 1e-5:
        raise ValueError("Audio signal is nearly silent.")

    sos_hp, sos_lp = _build_filters(sr=sr, highpass_hz=highpass_hz, lowpass_hz=lowpass_hz)
    y = sosfiltfilt(sos_hp, y).astype(np.float32)
    y = sosfiltfilt(sos_lp, y).astype(np.float32)

    trimmed = vad_trim_with_buffer(y, sr=sr, buf_sec=vad_buf_sec)
    if len(trimmed) >= int(min_dur_sec * sr):
        y = trimmed

    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    target_rms = 10.0 ** (target_rms_db / 20.0)
    y = np.clip(y * (target_rms / rms), -0.95, 0.95).astype(np.float32)
    return y, float(len(y) / sr)


def slice_windows(
    y: np.ndarray,
    seg_len: int = SEG_LEN,
    hop_len: int = HOP_LEN,
) -> np.ndarray:
    """Slice a preprocessed waveform into overlapping 4.04s inference windows."""
    if len(y) <= seg_len:
        n_rep = math.ceil(seg_len / max(1, len(y)))
        return np.tile(y, n_rep)[:seg_len][None, :].astype(np.float32)

    starts = list(range(0, len(y) - seg_len + 1, hop_len))
    if starts[-1] != len(y) - seg_len:
        starts.append(len(y) - seg_len)
    return np.stack([y[s : s + seg_len] for s in starts]).astype(np.float32)
