"""On-the-fly anti-shortcut augmentation (RawBoost, reverb, codec, crest jitter) & SNR noise mixing."""

from __future__ import annotations

import io
import math
import random
import subprocess

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, lfilter, sosfiltfilt


def _rand_range(x1: float, x2: float) -> float:
    return float(np.random.uniform(x1, x2))


def _safe_peak(x: np.ndarray) -> np.ndarray:
    m = float(np.max(np.abs(x)))
    return (x / (m + 1e-9) * 0.98).astype(np.float32) if m > 0.99 else x.astype(np.float32)


def crest_dynamic_jitter(x: np.ndarray) -> np.ndarray:
    """Symmetric peak/RMS (crest factor) perturbation for both Real and Fake."""
    gamma = _rand_range(0.82, 1.18)
    y = np.sign(x) * (np.power(np.abs(x) + 1e-8, gamma) - (1e-8 ** gamma))
    rms_x = np.sqrt(np.mean(x ** 2) + 1e-12)
    rms_y = np.sqrt(np.mean(y ** 2) + 1e-12)
    return _safe_peak(y * (rms_x / rms_y))


def rawboost_coloured_noise(
    x: np.ndarray,
    sr: int = 16000,
    min_snr: float = 15.0,
    max_snr: float = 35.0,
) -> np.ndarray:
    """Band-limited coloured additive noise inspired by RawBoost (Tak et al.)."""
    noise = np.random.randn(len(x)).astype(np.float32)
    f_low, f_high = _rand_range(50.0, 350.0), _rand_range(2200.0, 6800.0)
    sos = butter(2, [f_low, f_high], btype="bandpass", fs=sr, output="sos")
    noise = sosfiltfilt(sos, noise).astype(np.float32)
    snr_db = _rand_range(min_snr, max_snr)
    p_sig = np.mean(x ** 2) + 1e-12
    p_noi = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(p_sig / (p_noi * (10.0 ** (snr_db / 10.0))))
    return _safe_peak(x + scale * noise)


def rawboost_convolutive(x: np.ndarray) -> np.ndarray:
    """Random FIR convolutive + mild nonlinear harmonic distortion."""
    n_taps = np.random.randint(3, 9)
    h = np.random.uniform(-0.28, 0.28, size=n_taps).astype(np.float32)
    h[0] = 1.0
    y = lfilter(h, [1.0], x).astype(np.float32)
    if np.random.rand() < 0.5:
        y = y + 0.025 * (y ** 2) + 0.01 * (y ** 3)
    rms_x = np.sqrt(np.mean(x ** 2) + 1e-12)
    rms_y = np.sqrt(np.mean(y ** 2) + 1e-12)
    return _safe_peak(y * (rms_x / rms_y))


def social_bandlimit(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simulate bandwidth compression from social platforms / voice calls."""
    fc = _rand_range(4500.0, 6900.0)
    sos = butter(4, fc, btype="lowpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def room_reverb_mic(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Synthetic room impulse response + microphone bandpass coloring."""
    rt60 = _rand_range(0.08, 0.32)
    n_ir = int(rt60 * sr)
    t = np.arange(n_ir, dtype=np.float32) / sr
    ir = (np.exp(-6.9 * t / rt60) * np.random.randn(n_ir)).astype(np.float32) * _rand_range(0.05, 0.20)
    ir[0] = 1.0
    y = fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)
    sos = butter(2, [_rand_range(60.0, 140.0), _rand_range(4800.0, 6800.0)], btype="bandpass", fs=sr, output="sos")
    y = sosfiltfilt(sos, y).astype(np.float32)
    rms_x = np.sqrt(np.mean(x ** 2) + 1e-12)
    rms_y = np.sqrt(np.mean(y ** 2) + 1e-12)
    return _safe_peak(y * (rms_x / rms_y))


def mp3_codec_roundtrip(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    """In-memory MP3 encode/decode round-trip via ffmpeg pipes."""
    bitrate = random.choice(["48k", "64k", "96k"])
    pcm16 = np.clip(x * 32767.0, -32768, 32767).astype(np.int16).tobytes()
    try:
        enc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "s16le", "-ar", str(sr), "-ac", "1",
                "-i", "pipe:0", "-f", "mp3", "-b:a", bitrate, "pipe:1",
            ],
            input=pcm16,
            capture_output=True,
            check=True,
            timeout=3.0,
        )
        y, _ = sf.read(io.BytesIO(enc.stdout), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if len(y) >= len(x):
            return y[: len(x)].astype(np.float32)
        return np.pad(y, (0, len(x) - len(y))).astype(np.float32)
    except Exception:
        return social_bandlimit(x, sr=sr)


def apply_train_aug(x: np.ndarray, p: float = 0.65, sr: int = 16000) -> np.ndarray:
    """Apply symmetric on-the-fly anti-shortcut waveform augmentations."""
    if np.random.rand() < 0.50:
        x = crest_dynamic_jitter(x)
    gain_db = _rand_range(-3.5, 3.5)
    x = _safe_peak(x * (10.0 ** (gain_db / 20.0)))

    if np.random.rand() > p:
        return x

    r = np.random.rand()
    if r < 0.32:
        return rawboost_coloured_noise(x, sr=sr, min_snr=15.0, max_snr=35.0)
    if r < 0.56:
        return rawboost_coloured_noise(room_reverb_mic(x, sr=sr), sr=sr, min_snr=18.0, max_snr=38.0)
    if r < 0.76:
        return rawboost_convolutive(x)
    if r < 0.90:
        return mp3_codec_roundtrip(x, sr=sr)
    return social_bandlimit(rawboost_coloured_noise(x, sr=sr, min_snr=18.0, max_snr=35.0), sr=sr)


def _active_speech_rms(y: np.ndarray, sr: int = 16000) -> float:
    fl, hl = int(0.025 * sr), int(0.010 * sr)
    if len(y) < fl:
        return float(np.sqrt(np.mean(y ** 2) + 1e-12))
    y_pad = np.pad(y, (0, fl))
    n_frames = 1 + (len(y_pad) - fl) // hl
    strides = (y_pad.strides[0] * hl, y_pad.strides[0])
    frames = np.lib.stride_tricks.as_strided(y_pad, shape=(n_frames, fl), strides=strides)
    e_db = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    active = frames[e_db >= (np.max(e_db) - 30.0)]
    if active.size == 0:
        return float(np.sqrt(np.mean(y ** 2) + 1e-12))
    return float(np.sqrt(np.mean(active ** 2) + 1e-12))


def extract_background_noise(y: np.ndarray, sr: int = 16000, min_sec: float = 4.0) -> np.ndarray:
    """Extract low-energy ambient frames from a noisy recording using Hann overlap-add."""
    win = int(0.20 * sr)
    hop = win // 2
    if len(y) < win * 2:
        return y.astype(np.float32).copy()

    n_frames = 1 + (len(y) - win) // hop
    strides = (y.strides[0] * hop, y.strides[0])
    frames = np.lib.stride_tricks.as_strided(y, shape=(n_frames, win), strides=strides)
    e_db = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    bg_idx = np.where(e_db <= np.percentile(e_db, 30))[0]
    if len(bg_idx) < 4:
        bg_idx = np.argsort(e_db)[: max(4, len(e_db) // 4)]

    hann = np.hanning(win).astype(np.float32)
    out_len = (len(bg_idx) - 1) * hop + win
    out = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)
    for i, idx in enumerate(bg_idx):
        pos = i * hop
        out[pos : pos + win] += frames[idx] * hann
        wsum[pos : pos + win] += hann

    noise = out / np.maximum(wsum, 1e-6)
    noise = noise - float(np.mean(noise))
    if len(noise) < int(min_sec * sr):
        reps = math.ceil((min_sec * sr) / max(1, len(noise)))
        noise = np.tile(noise, reps)
    return noise.astype(np.float32)


def mix_at_snr(
    speech_y: np.ndarray,
    noise_y: np.ndarray,
    snr_db: float,
    sr: int = 16000,
    seed: int = 42,
) -> np.ndarray:
    """Mix `speech_y` and `noise_y` at an exact active-speech target SNR (dB)."""
    rng = np.random.default_rng(seed)
    s = np.asarray(speech_y, dtype=np.float32)
    n = np.asarray(noise_y, dtype=np.float32)
    n = n - float(np.mean(n))

    if len(n) < len(s):
        xf = min(800, len(n) // 4)
        chunks = [n]
        while sum(len(c) for c in chunks) < len(s) + xf:
            chunks.append(n)
        out = chunks[0].copy()
        for c in chunks[1:]:
            if xf > 0 and len(out) > xf and len(c) > xf:
                fade_out = np.linspace(1.0, 0.0, xf, dtype=np.float32)
                fade_in = 1.0 - fade_out
                overlap = out[-xf:] * fade_out + c[:xf] * fade_in
                out = np.concatenate([out[:-xf], overlap, c[xf:]])
            else:
                out = np.concatenate([out, c])
        n_seg = out[: len(s)]
    else:
        max_start = len(n) - len(s)
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        n_seg = n[start : start + len(s)]

    rms_s = _active_speech_rms(s, sr=sr)
    rms_n = float(np.sqrt(np.mean(n_seg ** 2) + 1e-12))
    if rms_n < 1e-8:
        raise ValueError("Noise signal has near-zero RMS.")

    scale = rms_s / (rms_n * (10.0 ** (snr_db / 20.0)))
    mixed = s + scale * n_seg
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)
