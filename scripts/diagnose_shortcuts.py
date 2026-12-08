"""CLI: Acoustic shortcut diagnostics (feature AUC audit + noise-injection sensitivity test).

Usage:
    python -m scripts.diagnose_shortcuts --clips quiet.m4a meet.m4a classroom.wav --noise-clip classroom.wav --snr-db 20
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pandas as pd
import soundfile as sf

from src.audio.augmentation import extract_background_noise, mix_at_snr
from src.audio.features import extract_acoustic_features
from src.audio.preprocessing import DEFAULT_SR, decode_to_16k_mono, preprocess_waveform_inference
from src.inference.predictor import VoiceDeepfakePredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose acoustic / noise-floor shortcuts without retraining.")
    parser.add_argument("--clips", nargs="+", required=True, help="Paths to audio clips to audit.")
    parser.add_argument("--noise-clip", default=None, help="Optional noisy clip to extract ambient background noise for SNR mixing.")
    parser.add_argument("--snr-db", type=float, default=20.0, help="Target SNR (dB) for diagnostic noise-injection test.")
    parser.add_argument("--checkpoint", default=None, help="Optional local .pt checkpoint (defaults to HF Hub download).")
    parser.add_argument("--no-model", action="store_true", help="Compute acoustic features only without running model inference.")
    args = parser.parse_args()

    predictor = None if args.no_model else VoiceDeepfakePredictor(checkpoint_path=args.checkpoint)

    rows = []
    for p in args.clips:
        y_raw = decode_to_16k_mono(p, target_sr=DEFAULT_SR)
        y_prep, _ = preprocess_waveform_inference(y_raw, sr=DEFAULT_SR)
        feat = extract_acoustic_features(y_prep, sr=DEFAULT_SR)
        row = {
            "clip": Path(p).name,
            "snr_db": round(float(feat["snr_db"]), 2),
            "noise_floor_db": round(float(feat["noise_floor_db"]), 2),
            "peak": round(float(feat["peak"]), 4),
            "rms_db": round(float(feat["rms_db"]), 2),
            "cutoff_hz": round(float(feat["cutoff_hz"]), 1),
        }
        if predictor is not None:
            pred = predictor.predict(p)
            row["label"] = pred["label"]
            row["prob_ai"] = pred["prob_ai"]
        rows.append(row)

    print("=== TEST 1: ACOUSTIC FEATURE & MODEL AUDIT ===")
    print(pd.DataFrame(rows).to_string(index=False))

    if args.noise_clip and predictor is not None:
        y_noise_src = decode_to_16k_mono(args.noise_clip, target_sr=DEFAULT_SR)
        noise_bed = extract_background_noise(y_noise_src, sr=DEFAULT_SR)
        mix_rows = []
        with tempfile.TemporaryDirectory(prefix="hl_diag_") as td:
            for idx, p in enumerate(args.clips):
                y_raw = decode_to_16k_mono(p, target_sr=DEFAULT_SR)
                y_mix = mix_at_snr(y_raw, noise_bed, snr_db=args.snr_db, sr=DEFAULT_SR, seed=42 + idx)
                out_wav = Path(td) / f"mixed_{idx}.wav"
                sf.write(str(out_wav), y_mix, DEFAULT_SR, subtype="PCM_16")
                y_mix_prep, _ = preprocess_waveform_inference(y_mix, sr=DEFAULT_SR)
                f_mix = extract_acoustic_features(y_mix_prep, sr=DEFAULT_SR)
                pred_mix = predictor.predict(out_wav)
                mix_rows.append(
                    {
                        "clip": Path(p).name,
                        "target_snr_db": args.snr_db,
                        "measured_snr_db": round(float(f_mix["snr_db"]), 2),
                        "noise_floor_db": round(float(f_mix["noise_floor_db"]), 2),
                        "label_after_noise": pred_mix["label"],
                        "prob_ai_after_noise": pred_mix["prob_ai"],
                    }
                )
        print(f"\n=== TEST 2/3: NOISE-INJECTION DIAGNOSTIC (SNR = {args.snr_db:.0f} dB) ===")
        print(pd.DataFrame(mix_rows).to_string(index=False))


if __name__ == "__main__":
    main()
