"""CLI: Run Vietnamese Human vs. AI voice deepfake detection on local audio files.

Usage:
    python -m scripts.predict path/to/audio.wav
    python -m scripts.predict path/to/folder --checkpoint deploy_bundle_v3/best_wav2vec2_aasist_v3.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.inference.predictor import VoiceDeepfakePredictor

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".webm"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Human vs. AI voice using Wav2Vec2-XLS-R + AASIST (v3).")
    parser.add_argument("input", help="Path to an audio file or directory of audio files.")
    parser.add_argument("--checkpoint", default=None, help="Local path to best_wav2vec2_aasist_v3.pt (optional; auto-downloads from HF Hub).")
    parser.add_argument("--config", default="configs/deploy_config.json", help="Path to deploy_config.json.")
    parser.add_argument("--device", default=None, help="Force 'cuda' or 'cpu'.")
    args = parser.parse_args()

    target = Path(args.input)
    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        raise SystemExit(f"No supported audio files found in {target}")

    predictor = VoiceDeepfakePredictor(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=args.device,
    )

    results = []
    for f in files:
        res = predictor.predict(f)
        results.append(res)
        print(
            f"[{res['label'].upper():9s}] P(AI)={res['prob_ai']*100:5.1f}% | "
            f"P(Real)={res['prob_real']*100:5.1f}% | {res['duration_sec']:.1f}s ({res['inference_ms']} ms) | {f.name}"
        )

    if len(results) == 1:
        print("\nFull JSON:")
        print(json.dumps(results[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
