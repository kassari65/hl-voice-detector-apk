"""CLI: Symmetric DSP preprocessing, MD5 deduplication, and shortcut audit.

Usage:
    python -m scripts.preprocess_dataset --manifest data/raw/master_manifest_v3.csv --out-dir data/clean_v3
"""

from __future__ import annotations

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import soundfile as sf
import yaml
from tqdm import tqdm

from src.audio.features import compute_single_feature_auc, extract_acoustic_features
from src.audio.preprocessing import decode_to_16k_mono, preprocess_waveform_train


def _calc_md5(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _process_record(args: Tuple[Dict[str, Any], str, Dict[str, Any], int]) -> Tuple[str, Any, Any]:
    row, out_root, prep_cfg, seed = args
    src_path = str(row["path"])
    split = str(row["split"])
    model = str(row["model"])
    sid = str(row["sample_id"])
    fname = Path(src_path).name
    rel_path = f"audio/{split}/{model}/{fname}"
    out_path = Path(out_root) / rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        sr = int(prep_cfg.get("sample_rate", 16000))
        y_raw = decode_to_16k_mono(src_path, target_sr=sr, max_sec=None)
        status, y_clean = preprocess_waveform_train(
            y_raw,
            sample_id=sid,
            sr=sr,
            highpass_hz=float(prep_cfg.get("highpass_hz", 30.0)),
            lowpass_hz=float(prep_cfg.get("lowpass_hz", 7200.0)),
            vad_buf_sec=float(prep_cfg.get("vad_buffer_sec", 0.20)),
            min_dur_sec=float(prep_cfg.get("min_duration_sec", 1.0)),
            target_rms_db=float(prep_cfg.get("target_rms_db", -20.0)),
            rms_jitter_db=float(prep_cfg.get("rms_jitter_db", 0.5)),
            limiter_ceil=float(prep_cfg.get("limiter_ceil", 0.92)),
            dither_dbfs=float(prep_cfg.get("dither_dbfs", -68.0)),
            seed=seed,
        )
        if status != "ok":
            return status, sid, model

        sf.write(str(out_path), y_clean, sr, subtype="PCM_16")
        res = dict(row)
        res["rel_path"] = rel_path
        res["audio_path"] = str(out_path)
        res["clean_duration"] = round(len(y_clean) / sr, 3)
        return "ok", res, None
    except Exception as exc:
        return "error", sid, f"{model}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Symmetric DSP preprocessing & shortcut audit (v3).")
    parser.add_argument("--manifest", required=True, help="Path to raw master_manifest CSV.")
    parser.add_argument("--out-dir", required=True, help="Output directory for clean 16 kHz WAVs & manifests.")
    parser.add_argument("--config", default="configs/config.yaml", help="YAML config file.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--skip-audit", action="store_true", help="Skip post-preprocessing shortcut AUC audit.")
    args = parser.parse_args()

    cfg = {}
    if Path(args.config).is_file():
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    prep_cfg = cfg.get("preprocessing", {})
    seed = int(cfg.get("seed", 42))

    df = pd.read_csv(args.manifest)
    if "model" not in df.columns:
        gen_col = "generator" if "generator" in df.columns else "source"
        df["model"] = df.apply(lambda r: "real" if int(r["label"]) == 0 else str(r[gen_col]), axis=1)

    # 1. Deduplicate identical Real audio files by MD5
    real_idx = df[df["label"] == 0].index
    with ThreadPoolExecutor(max_workers=min(16, args.workers * 2)) as ex:
        md5s = list(tqdm(ex.map(_calc_md5, df.loc[real_idx, "path"]), total=len(real_idx), desc="MD5 dedup (real)"))
    df.loc[real_idx, "md5"] = md5s
    dup_mask = (df["label"] == 0) & df.duplicated(subset=["md5"], keep="first")
    print(f"Removed {int(dup_mask.sum())} duplicate real samples by MD5.")
    df_in = df[~dup_mask].drop(columns=["md5"]).reset_index(drop=True)

    # 2. Parallel symmetric DSP preprocessing
    tasks = [(row, args.out_dir, prep_cfg, seed) for row in df_in.to_dict("records")]
    clean_rows, drop_logs = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for status, payload, info in tqdm(ex.map(_process_record, tasks, chunksize=16), total=len(tasks), desc="DSP preprocess"):
            if status == "ok":
                clean_rows.append(payload)
            else:
                drop_logs.append({"reason": status, "sample_id": payload, "detail": info})

    df_out = pd.DataFrame(clean_rows)
    man_dir = Path(args.out_dir) / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(man_dir / "master_manifest_clean.csv", index=False, encoding="utf-8")
    for sp in ["train", "val", "test"]:
        sub = df_out[df_out["split"] == sp]
        if len(sub):
            sub.to_csv(man_dir / f"{sp}.csv", index=False, encoding="utf-8")
    if drop_logs:
        pd.DataFrame(drop_logs).to_csv(man_dir / "dropped_samples_log.csv", index=False, encoding="utf-8")
    print(f"Saved {len(df_out):,} clean samples ({len(drop_logs)} dropped) to {man_dir}")

    # 3. Post-preprocessing single-feature shortcut audit on test split
    if not args.skip_audit and (df_out["split"] == "test").any():
        te = df_out[df_out["split"] == "test"].reset_index(drop=True)
        with ThreadPoolExecutor(max_workers=min(16, args.workers * 2)) as ex:
            feats = pd.DataFrame(list(tqdm(ex.map(extract_acoustic_features, te["audio_path"]), total=len(te), desc="Shortcut audit")))
        merged = pd.concat([te.reset_index(drop=True), feats.drop(columns=["path"])], axis=1)
        auc_table = compute_single_feature_auc(merged)
        auc_table.to_csv(man_dir / "shortcut_audit_test_auc.csv", index=False)
        print("\nTop single-feature TEST AUCs after preprocessing:")
        print(auc_table.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
