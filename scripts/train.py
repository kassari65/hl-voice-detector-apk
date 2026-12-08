"""CLI: Two-stage training of Wav2Vec2-XLS-R-300M + SA + AASIST with Hard Example Mining (HEM).

Usage:
    python -m scripts.train --data-dir data/clean_v3 --out-dir outputs/checkpoints_v3 --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.data.dataset import DeepfakeAudioDataset
from src.evaluation.metrics import evaluate_split_metrics
from src.models.wav2vec2_aasist import build_wav2vec2_aasist


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_manifest_paths(df: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    out = df.copy()
    if "audio_path" not in out.columns or not Path(str(out["audio_path"].iloc[0])).is_file():
        out["audio_path"] = out["rel_path"].apply(lambda r: str(data_dir / str(r)))
    if "generator_type" not in out.columns:
        vc_set = {"seed_vc", "openvoice_v2", "knn_vc"}
        out["generator_type"] = out.apply(
            lambda r: "real" if int(r["label"]) == 0 else ("vc" if str(r["model"]) in vc_set else "tts"),
            axis=1,
        )
    return out


@torch.no_grad()
def predict_scores(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_cuda: bool,
) -> List[float]:
    model.eval()
    scores: List[float] = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda):
            probs = F.softmax(model(xb), dim=1)[:, 1]
        scores.extend(probs.float().cpu().numpy().tolist())
    return scores


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_cuda: bool,
    use_scaler: bool,
    grad_accum: int,
    desc: str,
) -> float:
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    pbar = tqdm(enumerate(loader), total=len(loader), desc=desc)
    for step, (xb, yb) in pbar:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda):
            logits = model(xb)
            loss = criterion(logits, yb) / grad_accum

        if not torch.isfinite(loss):
            optimizer.zero_grad()
            continue

        if use_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        total_loss += float(loss.item()) * grad_accum
        if step % 50 == 0:
            pbar.set_postfix(loss=f"{total_loss / (step + 1):.4f}")
    return total_loss / max(1, len(loader))


def build_hem_sampler(
    model: nn.Module,
    df_train: pd.DataFrame,
    threshold: float,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_cuda: bool,
    num_workers: int,
    hard_percentile: float = 80.0,
    hard_weight: float = 3.0,
    misclass_weight: float = 4.5,
) -> Tuple[WeightedRandomSampler, pd.DataFrame]:
    eval_ds = DeepfakeAudioDataset(df_train, train=False, aug_prob=0.0)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=use_cuda)
    tr_probs = np.clip(np.asarray(predict_scores(model, eval_loader, device, amp_dtype, use_cuda), dtype=np.float64), 1e-6, 1.0 - 1e-6)

    y_tr = df_train["label"].values.astype(int)
    losses = -(y_tr * np.log(tr_probs) + (1 - y_tr) * np.log(1.0 - tr_probs))

    thr_real = np.percentile(losses[y_tr == 0], hard_percentile)
    thr_fake = np.percentile(losses[y_tr == 1], hard_percentile)
    is_hard = ((y_tr == 0) & (losses >= thr_real)) | ((y_tr == 1) & (losses >= thr_fake))
    is_misclass = ((y_tr == 0) & (tr_probs >= threshold)) | ((y_tr == 1) & (tr_probs < threshold))

    weights = np.ones(len(df_train), dtype=np.float64)
    weights[is_hard | is_misclass] = hard_weight
    weights[is_misclass] = misclass_weight
    weights[y_tr == 0] *= 0.5 / weights[y_tr == 0].sum()
    weights[y_tr == 1] *= 0.5 / weights[y_tr == 1].sum()

    df_stats = df_train.copy()
    df_stats["sample_loss"] = losses
    df_stats["is_hard"] = is_hard | is_misclass
    sampler = WeightedRandomSampler(weights=torch.from_numpy(weights), num_samples=len(df_train), replacement=True)
    return sampler, df_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Wav2Vec2-XLS-R + SA + AASIST + HEM (v3).")
    parser.add_argument("--data-dir", required=True, help="Directory containing clean_v3 audio/ and manifests/.")
    parser.add_argument("--out-dir", default="outputs/checkpoints_v3", help="Directory for checkpoints and logs.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML training config.")
    parser.add_argument("--skip-hem", action="store_true", help="Run Stage 1 baseline only.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg.get("seed", 42)))
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_train = resolve_manifest_paths(pd.read_csv(data_dir / "manifests" / "train.csv"), data_dir)
    df_val = resolve_manifest_paths(pd.read_csv(data_dir / "manifests" / "val.csv"), data_dir)

    tr_cfg = cfg["training"]
    batch_size = int(tr_cfg.get("batch_size", 16))
    grad_accum = int(tr_cfg.get("grad_accum", 1))
    num_workers = int(tr_cfg.get("num_workers", 2))
    aug_prob = float(tr_cfg.get("aug_prob", 0.65))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = use_cuda and not use_bf16

    train_ds = DeepfakeAudioDataset(df_train, train=True, aug_prob=aug_prob)
    val_ds = DeepfakeAudioDataset(df_val, train=False, aug_prob=0.0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_cuda, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_cuda)

    model = build_wav2vec2_aasist(
        backbone_name=cfg["model"]["ssl_backbone"],
        pretrained_ssl=True,
        device=device,
    )

    n_real = int((df_train["label"] == 0).sum())
    n_fake = int((df_train["label"] == 1).sum())
    ce_weight = torch.tensor([len(df_train) / (2.0 * n_real), len(df_train) / (2.0 * n_fake)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=ce_weight)

    # ---------------- Stage 1: Baseline Training ----------------
    epochs_base = int(tr_cfg.get("stage1_epochs", 20))
    patience = int(tr_cfg.get("early_stopping_patience", 5))
    lr_base = float(tr_cfg.get("stage1_lr", 1e-6))
    weight_decay = float(tr_cfg.get("weight_decay", 1e-4))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_base, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_base_ckpt = out_dir / "best_wav2vec2_aasist_baseline_v3.pt"
    best_bal_eer = 999.0
    best_thr_base = 0.5
    no_improve = 0

    for ep in range(1, epochs_base + 1):
        loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, amp_dtype, use_cuda, use_scaler, grad_accum,
            desc=f"[Stage 1] Ep {ep}/{epochs_base}",
        )
        val_scores = predict_scores(model, val_loader, device, amp_dtype, use_cuda)
        val_sum, _, val_thr = evaluate_split_metrics(df_val, np.asarray(val_scores), threshold=None, model_tag="Stage1_Baseline")
        cur_eer = float(val_sum["Balanced_EER_%"])
        print(
            f"Ep {ep:02d} | Loss={loss:.4f} | Val Bal_EER={cur_eer:.2f}% "
            f"(TTS={val_sum['TTS_EER_%']}%, VC={val_sum['VC_EER_%']}%) | AUC={val_sum['ROC_AUC']:.4f} | thr={val_thr:.4f}"
        )
        if cur_eer < best_bal_eer:
            best_bal_eer = cur_eer
            best_thr_base = val_thr
            no_improve = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": ep,
                    "val_bal_eer": best_bal_eer,
                    "val_auc": val_sum["ROC_AUC"],
                    "optimal_threshold": best_thr_base,
                },
                best_base_ckpt,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping Stage 1 at epoch {ep}.")
                break

    if args.skip_hem:
        return

    # ---------------- Stage 2: Hard Example Mining (HEM) ----------------
    print("\nStarting Stage 2: Hard Example Mining (HEM)...")
    ckpt = torch.load(best_base_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    best_thr_base = float(ckpt["optimal_threshold"])

    hem_cfg = cfg.get("hem", {})
    hem_sampler, _ = build_hem_sampler(
        model, df_train, best_thr_base, batch_size, device, amp_dtype, use_cuda, num_workers,
        hard_percentile=float(hem_cfg.get("hard_percentile", 80.0)),
        hard_weight=float(hem_cfg.get("hard_weight", 3.0)),
        misclass_weight=float(hem_cfg.get("misclass_weight", 4.5)),
    )
    hem_loader = DataLoader(train_ds, batch_size=batch_size, sampler=hem_sampler, num_workers=num_workers, pin_memory=use_cuda, drop_last=True)

    epochs_hem = int(hem_cfg.get("epochs", 6))
    lr_hem = float(hem_cfg.get("lr", 5e-7))
    hem_opt = torch.optim.AdamW(model.parameters(), lr=lr_hem, weight_decay=weight_decay)
    hem_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_hem_ckpt = out_dir / "best_wav2vec2_aasist_v3.pt"
    best_hem_eer = best_bal_eer

    for ep in range(1, epochs_hem + 1):
        loss = train_one_epoch(
            model, hem_loader, criterion, hem_opt, hem_scaler,
            device, amp_dtype, use_cuda, use_scaler, grad_accum,
            desc=f"[Stage 2 HEM] Ep {ep}/{epochs_hem}",
        )
        val_scores = predict_scores(model, val_loader, device, amp_dtype, use_cuda)
        hem_sum, _, v_thr = evaluate_split_metrics(df_val, np.asarray(val_scores), threshold=None, model_tag="Stage2_HEM")
        cur_eer = float(hem_sum["Balanced_EER_%"])
        print(
            f"[HEM Ep {ep:02d}] Loss={loss:.4f} | Val Bal_EER={cur_eer:.2f}% "
            f"(TTS={hem_sum['TTS_EER_%']}%, VC={hem_sum['VC_EER_%']}%) | AUC={hem_sum['ROC_AUC']:.4f} | thr={v_thr:.4f}"
        )
        if cur_eer <= best_hem_eer:
            best_hem_eer = cur_eer
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": ep,
                    "val_bal_eer": best_hem_eer,
                    "val_pooled_eer": hem_sum["Pooled_EER_%"],
                    "val_auc": hem_sum["ROC_AUC"],
                    "optimal_threshold": v_thr,
                },
                best_hem_ckpt,
            )
            print(f"Saved improved HEM checkpoint -> {best_hem_ckpt}")


if __name__ == "__main__":
    main()
