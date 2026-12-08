"""Unified local PyTorch inference engine matching the Hugging Face Spaces ZeroGPU backend."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.audio.preprocessing import (
    DEFAULT_SR,
    HOP_LEN,
    SEG_LEN,
    decode_to_16k_mono,
    preprocess_waveform_inference,
    slice_windows,
)
from src.evaluation.calibration import calibrate_platt
from src.models.wav2vec2_aasist import build_wav2vec2_aasist


class VoiceDeepfakePredictor:
    """Load `best_wav2vec2_aasist_v3.pt` (local or Hugging Face Hub) and classify audio files."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        config_path: Optional[str | Path] = None,
        hf_model_repo: str = "uwscarlett/hl-voice-detector-v3",
        device: Optional[str] = None,
        batch_size: int = 8,
    ) -> None:
        self.batch_size = batch_size
        self.config: Dict[str, Any] = self._load_config(config_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        ckpt_file = self._resolve_checkpoint(checkpoint_path, hf_model_repo)
        self.model = build_wav2vec2_aasist(
            backbone_name=self.config.get("ssl_backbone", "facebook/wav2vec2-xls-r-300m"),
            pretrained_ssl=False,
            checkpoint_path=str(ckpt_file),
            device=self.device,
        )
        self.model.eval()

    @staticmethod
    def _load_config(config_path: Optional[str | Path]) -> Dict[str, Any]:
        default_cfg: Dict[str, Any] = {
            "selected_model": "Wav2Vec2-XLS-R + SA + AASIST + HEM",
            "ssl_backbone": "facebook/wav2vec2-xls-r-300m",
            "preprocessing": {
                "sample_rate": DEFAULT_SR,
                "seg_len_samples": SEG_LEN,
                "hop_len_samples": HOP_LEN,
                "highpass_hz": 30.0,
                "lowpass_hz": 7200.0,
                "vad_buffer_sec": 0.20,
                "target_rms_db": -20.0,
            },
            "platt_calibration": {"a": 4.209179, "b": 14.103546},
        }
        if config_path and Path(config_path).is_file():
            with Path(config_path).open("r", encoding="utf-8") as f:
                default_cfg.update(json.load(f))
        return default_cfg

    @staticmethod
    def _resolve_checkpoint(checkpoint_path: Optional[str | Path], hf_model_repo: str) -> Path:
        if checkpoint_path and Path(checkpoint_path).is_file():
            return Path(checkpoint_path)

        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=hf_model_repo, filename="best_wav2vec2_aasist_v3.pt"))

    @torch.no_grad()
    def predict(self, audio_path: str | Path) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prep = self.config.get("preprocessing", {})
        sr = int(prep.get("sample_rate", DEFAULT_SR))

        y_raw = decode_to_16k_mono(audio_path, target_sr=sr)
        y_clean, duration_sec = preprocess_waveform_inference(
            y_raw,
            sr=sr,
            highpass_hz=float(prep.get("highpass_hz", 30.0)),
            lowpass_hz=float(prep.get("lowpass_hz", 7200.0)),
            vad_buf_sec=float(prep.get("vad_buffer_sec", 0.20)),
            target_rms_db=float(prep.get("target_rms_db", -20.0)),
        )
        segs = slice_windows(
            y_clean,
            seg_len=int(prep.get("seg_len_samples", SEG_LEN)),
            hop_len=int(prep.get("hop_len_samples", HOP_LEN)),
        )

        use_cuda = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
        probs = []
        for i in range(0, len(segs), self.batch_size):
            xb = torch.from_numpy(segs[i : i + self.batch_size]).to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda):
                logits = self.model(xb)
            probs.extend(F.softmax(logits.float(), dim=1)[:, 1].cpu().numpy().tolist())

        raw_prob_ai = float(np.mean(probs))
        platt = self.config.get("platt_calibration", {})
        prob_ai = calibrate_platt(
            raw_prob_ai,
            a=float(platt.get("a", 4.209179)),
            b=float(platt.get("b", 14.103546)),
        )
        label = "ai" if prob_ai >= 0.65 else ("real" if prob_ai < 0.35 else "uncertain")

        return {
            "file": str(audio_path),
            "label": label,
            "prob_ai": round(prob_ai, 4),
            "prob_real": round(1.0 - prob_ai, 4),
            "raw_prob_ai": round(raw_prob_ai, 5),
            "duration_sec": round(duration_sec, 2),
            "num_windows": int(len(segs)),
            "inference_ms": int((time.perf_counter() - t0) * 1000),
            "model_name": self.config.get("selected_model", "Wav2Vec2-XLS-R + SA + AASIST + HEM"),
        }
