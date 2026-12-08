"""CLI: Evaluate checkpoint on unseen generators, compute FPR operating points & fit Platt Scaling.

Usage:
    python -m scripts.evaluate --checkpoint outputs/checkpoints_v3/best_wav2vec2_aasist_v3.pt --data-dir data/clean_v3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import DeepfakeAudioDataset
from src.evaluation.calibration import compute_operating_thresholds, fit_platt_scaling
from src.evaluation.metrics import evaluate_split_metrics
from src.models.wav2vec2_aasist import build_wav2vec2_aasist


def _prepare_df(csv_path: Path, data_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "audio_path" not in df.columns or not Path(str(df["audio_path"].iloc[0])).is_file():
        df["audio_path"] = df["rel_path"].apply(lambda r: str(data_dir / str(r)))
    if "generator_type" not in df.columns:
        vc_set = {"seed_vc", "openvoice_v2", "knn_vc"}
        df["generator_type"] = df.apply(
            lambda r: "real" if int(r["label"]) == 0 else ("vc" if str(r["model"]) in vc_set else "tts"),
            axis=1,
        )
    return df


@torch.no_grad()
def _score_split(model: torch.nn.Module, df: pd.DataFrame, device: torch.device, batch_size: int) -> np.ndarray:
    ds = DeepfakeAudioDataset(df, train=False, aug_prob=0.0)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16

    scores = []
    model.eval()
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda):
            probs = F.softmax(model(xb), dim=1)[:, 1]
        scores.extend(probs.float().cpu().numpy().tolist())
    return np.asarray(scores, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Wav2Vec2-AASIST v3 & calibrate Platt Scaling.")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint.")
    parser.add_argument("--data-dir", required=True, help="Clean dataset root containing manifests/val.csv and test.csv.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--export-config", default=None, help="Optional path to save updated deploy_config.json.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    df_val = _prepare_df(data_dir / "manifests" / "val.csv", data_dir)
    df_test = _prepare_df(data_dir / "manifests" / "test.csv", data_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_wav2vec2_aasist(checkpoint_path=args.checkpoint, device=device)

    val_scores = _score_split(model, df_val, device, args.batch_size)
    test_scores = _score_split(model, df_test, device, args.batch_size)

    val_summary, val_gens, opt_thr = evaluate_split_metrics(df_val, val_scores, threshold=None, model_tag="Wav2Vec2_AASIST_HEM")
    test_summary, test_gens, _ = evaluate_split_metrics(df_test, test_scores, threshold=opt_thr, model_tag="Wav2Vec2_AASIST_HEM")

    op_df, op_map = compute_operating_thresholds(
        val_scores, df_val["label"].values,
        test_scores, df_test["label"].values,
        df_test["generator_type"].values,
    )
    platt_a, platt_b = fit_platt_scaling(val_scores, df_val["label"].values)

    print("=== VALIDATION SUMMARY ===")
    print(json.dumps(val_summary, indent=2))
    print("\n=== UNSEEN TEST SUMMARY ===")
    print(json.dumps(test_summary, indent=2))
    print("\n=== PER-GENERATOR UNSEEN TEST ===")
    print(test_gens.to_string(index=False))
    print("\n=== OPERATING THRESHOLDS BY TARGET VAL FPR ===")
    print(op_df.to_string(index=False))
    print(f"\nPlatt Scaling (fit on VAL): a={platt_a:.6f}, b={platt_b:.6f}")

    if args.export_config:
        out_cfg = {
            "version": "v3_11generators",
            "selected_model": "Wav2Vec2-XLS-R + SA + AASIST + HEM",
            "ssl_backbone": "facebook/wav2vec2-xls-r-300m",
            "optimal_threshold": round(opt_thr, 4),
            "validation_metrics": val_summary,
            "unseen_test_metrics": test_summary,
            "operating_thresholds_by_target_fpr": op_map,
            "platt_calibration": {
                "a": round(platt_a, 6),
                "b": round(platt_b, 6),
                "formula": "1 / (1 + exp(-(a * ln(p / (1 - p)) + b)))",
            },
        }
        Path(args.export_config).parent.mkdir(parents=True, exist_ok=True)
        with open(args.export_config, "w", encoding="utf-8") as f:
            json.dump(out_cfg, f, indent=2, ensure_ascii=False)
        print(f"Exported deployment config -> {args.export_config}")


if __name__ == "__main__":
    main()
