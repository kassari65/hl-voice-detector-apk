"""
HL Audio Forensics Lab — Hugging Face ZeroGPU + Gradio Backend (v3)
Sử dụng trực tiếp checkpoint PyTorch best_wav2vec2_aasist_v3.pt
(Wav2Vec2-XLS-R-300M + SA + AASIST + Hard Example Mining) với @spaces.GPU.

Hỗ trợ cả:
1. Giao diện Web Gradio trực tiếp trên Hugging Face Space
2. Gọi API từ App Android Expo (android_app/App.js) qua Gradio 5 HTTP API:
   - POST /gradio_api/upload
   - POST /gradio_api/call/predict
   - GET  /gradio_api/call/predict/{event_id}
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import gradio as gr
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, resample_poly, sosfiltfilt
from transformers import Wav2Vec2Config, Wav2Vec2Model

try:
    import spaces
except ImportError:
    class spaces:  # Cho phép chạy test cục bộ khi không có gói spaces
        @staticmethod
        def GPU(duration: int = 30):
            def decorator(fn):
                return fn
            return decorator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("hl-voice-zerogpu")

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

MAX_AUDIO_SEC = float(os.environ.get("MAX_AUDIO_SEC", "60"))
INFER_BATCH_SIZE = int(os.environ.get("INFER_BATCH_SIZE", "8"))

DEFAULT_CONFIG: Dict[str, Any] = {
    "version": "v3_11generators",
    "selected_model": "Wav2Vec2-XLS-R + SA + AASIST + HEM",
    "ssl_backbone": "facebook/wav2vec2-xls-r-300m",
    "optimal_threshold": 0.0248,
    "preprocessing": {
        "sample_rate": 16000,
        "channels": 1,
        "seg_len_samples": 64600,
        "hop_len_samples": 32000,
        "highpass_hz": 30.0,
        "lowpass_hz": 7200.0,
        "vad_buffer_sec": 0.2,
        "target_rms_db": -20.0,
        "per_window_zero_mean_unit_var_in_forward": True,
    },
    "platt_calibration": {
        "a": 4.209179,
        "b": 14.103546,
    },
}

# Cấu hình dự phòng chuẩn của facebook/wav2vec2-xls-r-300m (dùng khi không cần tải mạng)
FALLBACK_XLSR_CONFIG: Dict[str, Any] = {
    "activation_dropout": 0.0,
    "apply_spec_augment": True,
    "attention_dropout": 0.1,
    "conv_bias": True,
    "conv_dim": [512, 512, 512, 512, 512, 512, 512],
    "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
    "conv_stride": [5, 2, 2, 2, 2, 2, 2],
    "do_stable_layer_norm": True,
    "feat_extract_activation": "gelu",
    "feat_extract_norm": "layer",
    "feat_proj_dropout": 0.1,
    "hidden_act": "gelu",
    "hidden_dropout": 0.1,
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "intermediate_size": 4096,
    "layer_norm_eps": 1e-05,
    "layerdrop": 0.0,
    "mask_feature_prob": 0.0,
    "mask_time_prob": 0.05,
    "num_attention_heads": 16,
    "num_conv_pos_embedding_groups": 16,
    "num_conv_pos_embeddings": 128,
    "num_feat_extract_layers": 7,
    "num_hidden_layers": 24,
    "vocab_size": 32,
}


# ==============================================================================
# 1. KIẾN TRÚC MÔ HÌNH WAV2VEC2-XLS-R + SA + AASIST (KHỚP 100% NOTEBOOK 05)
# ==============================================================================
class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, temperature: float = 2.0):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.att_proj = nn.Linear(out_dim, out_dim)
        self.att_vec = nn.Parameter(torch.randn(out_dim, 1) * 0.02)
        self.temp = temperature
        self.bn = nn.BatchNorm1d(out_dim)
        self.act = nn.SELU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        _, N, _ = h.shape
        h_i = h.unsqueeze(2).expand(-1, -1, N, -1)
        h_j = h.unsqueeze(1).expand(-1, N, -1, -1)
        e = torch.matmul(torch.tanh(self.att_proj(h_i * h_j)), self.att_vec).squeeze(-1) / self.temp
        alpha = F.softmax(e, dim=-1)
        out = torch.bmm(alpha, h) + h
        out = self.bn(out.transpose(1, 2)).transpose(1, 2)
        return self.act(out)


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, temperature: float = 2.0):
        super().__init__()
        self.proj1 = nn.Linear(in_dim, out_dim)
        self.proj2 = nn.Linear(in_dim, out_dim)
        self.att_w = nn.Parameter(torch.randn(out_dim, 1) * 0.02)
        self.temp = temperature
        self.bn = nn.BatchNorm1d(out_dim)
        self.act = nn.SELU(inplace=True)
        self.stk_proj = nn.Linear(out_dim, out_dim)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, stk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h1, h2 = self.proj1(x1), self.proj2(x2)
        h_all = torch.cat([h1, h2, stk], dim=1)
        e = torch.matmul(torch.tanh(h_all.unsqueeze(2) * h_all.unsqueeze(1)), self.att_w).squeeze(-1) / self.temp
        alpha = F.softmax(e, dim=-1)
        agg = torch.bmm(alpha, h_all) + h_all
        agg = self.act(self.bn(agg.transpose(1, 2)).transpose(1, 2))
        n12 = h1.size(1) + h2.size(1)
        new_nodes = agg[:, :n12, :]
        new_stk = self.act(self.stk_proj(agg[:, n12:, :]))
        return new_nodes, new_stk


class GraphPool(nn.Module):
    def __init__(self, ratio: float, in_dim: int):
        super().__init__()
        self.ratio = ratio
        self.score = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = max(1, int(math.ceil(x.size(1) * self.ratio)))
        s = self.score(x).squeeze(-1)
        idx = torch.topk(s, k, dim=1)[1]
        idx, _ = torch.sort(idx, dim=1)
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, x.size(-1))
        gate = torch.sigmoid(torch.gather(s, 1, idx)).unsqueeze(-1)
        return torch.gather(x, 1, idx_exp) * gate


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=(2, 3), padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=(2, 3), padding=(0, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SELU(inplace=True)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        if h.shape[-2:] != x.shape[-2:]:
            h = F.interpolate(h, size=x.shape[-2:], mode="nearest")
        return self.act(h + self.skip(x))


class SelfAttentiveAggregation2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.att = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(channels // 2),
            nn.Conv2d(channels // 2, channels, kernel_size=1),
        )

    def forward(self, S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.att(S)
        w_f = F.softmax(logits, dim=2)
        t = torch.sum(S * w_f, dim=2)
        w_t = F.softmax(logits, dim=3)
        f = torch.sum(S * w_t, dim=3)
        return f.transpose(1, 2), t.transpose(1, 2)


class AASISTBackend(nn.Module):
    def __init__(self, ssl_dim: int = 1024):
        super().__init__()
        self.fc_ssl = nn.Linear(ssl_dim, 128)
        self.first_bn = nn.BatchNorm2d(1)
        self.selu = nn.SELU(inplace=True)
        self.encoder = nn.Sequential(
            ResBlock2D(1, 32), ResBlock2D(32, 32),
            ResBlock2D(32, 64), ResBlock2D(64, 64), ResBlock2D(64, 64), ResBlock2D(64, 64),
        )
        self.sa = SelfAttentiveAggregation2D(64)
        self.gat_s = GraphAttentionLayer(64, 64)
        self.pool_s = GraphPool(0.5, 64)
        self.gat_t = GraphAttentionLayer(64, 64)
        self.pool_t = GraphPool(0.5, 64)

        self.stack_node = nn.Parameter(torch.randn(1, 1, 32) * 0.02)
        self.proj_st = nn.Linear(64, 32)
        self.hs1_a = HtrgGraphAttentionLayer(32, 32)
        self.p1_a = GraphPool(0.5, 32)
        self.hs2_a = HtrgGraphAttentionLayer(32, 32)
        self.p2_a = GraphPool(0.5, 32)
        self.hs1_b = HtrgGraphAttentionLayer(32, 32)
        self.p1_b = GraphPool(0.5, 32)
        self.hs2_b = HtrgGraphAttentionLayer(32, 32)
        self.p2_b = GraphPool(0.5, 32)
        self.out_layer = nn.Linear(32 * 5, 2)

    def forward(self, ssl_hidden: torch.Tensor) -> torch.Tensor:
        o = self.fc_ssl(ssl_hidden).transpose(1, 2).unsqueeze(1)
        o = F.max_pool2d(o, kernel_size=3)
        S = self.encoder(self.selu(self.first_bn(o)))

        f, t = self.sa(S)
        Gs = self.pool_s(self.gat_s(f))
        Gt = self.pool_t(self.gat_t(t))

        Gs_p = self.proj_st(Gs)
        Gt_p = self.proj_st(Gt)
        stk = self.stack_node.expand(ssl_hidden.size(0), -1, -1)

        ns_ratio = Gs_p.size(1) / float(Gs_p.size(1) + Gt_p.size(1))
        n_a, stk_a = self.hs1_a(Gs_p, Gt_p, stk)
        n_a = self.p1_a(n_a)
        ns_a = max(1, min(n_a.size(1) - 1, int(round(n_a.size(1) * ns_ratio))))
        n_a, stk_a = self.hs2_a(n_a[:, :ns_a], n_a[:, ns_a:], stk_a)
        n_a = self.p2_a(n_a)

        n_b, stk_b = self.hs1_b(Gs_p, Gt_p, stk)
        n_b = self.p1_b(n_b)
        ns_b = max(1, min(n_b.size(1) - 1, int(round(n_b.size(1) * ns_ratio))))
        n_b, stk_b = self.hs2_b(n_b[:, :ns_b], n_b[:, ns_b:], stk_b)
        n_b = self.p2_b(n_b)

        g_st = torch.maximum(n_a, n_b)
        stk_m = torch.maximum(stk_a, stk_b).squeeze(1)

        ns_out = max(1, min(g_st.size(1) - 1, int(round(g_st.size(1) * ns_ratio))))
        gs_out, gt_out = g_st[:, :ns_out], g_st[:, ns_out:]
        feat = torch.cat(
            [
                gs_out.max(dim=1)[0],
                gs_out.mean(dim=1),
                gt_out.max(dim=1)[0],
                gt_out.mean(dim=1),
                stk_m,
            ],
            dim=1,
        )
        return self.out_layer(feat)


class Wav2Vec2AASIST(nn.Module):
    def __init__(self, ssl_config: Wav2Vec2Config):
        super().__init__()
        # Khởi tạo trước để giữ nguyên tham số ssl.masked_spec_embed khớp 100% state_dict Notebook 05
        self.ssl = Wav2Vec2Model(ssl_config)
        self.ssl.config.apply_spec_augment = False
        self.ssl.config.mask_time_prob = 0.0
        self.ssl.config.mask_feature_prob = 0.0
        self.backend = AASISTBackend(ssl_dim=ssl_config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - x.mean(dim=-1, keepdim=True)) / torch.sqrt(
            x.var(dim=-1, keepdim=True, unbiased=False) + 1e-7
        )
        ssl_hidden = self.ssl(x).last_hidden_state
        return self.backend(ssl_hidden)


# ==============================================================================
# 2. TÌM FILE & NẠP CHECKPOINT Ở MỨC MODULE (CHUẨN ZEROGPU)
# ==============================================================================
def find_artifact(filename: str, env_var: str) -> Optional[Path]:
    env_val = os.environ.get(env_var, "").strip()
    if env_val and Path(env_val).is_file():
        return Path(env_val)

    for p in [APP_DIR / filename, APP_DIR / "model" / filename, PROJECT_ROOT / "deploy_bundle_v3" / filename]:
        if p.is_file():
            return p

    bundle_dir = PROJECT_ROOT / "deploy_bundle_v3"
    if bundle_dir.is_dir():
        matches = sorted(bundle_dir.rglob(filename))
        if matches:
            return matches[0]

    hf_repo = os.environ.get("HF_MODEL_REPO", "uwscarlett/hl-voice-detector-v3").strip()
    if hf_repo:
        cache_dir = Path(os.environ.get("HL_CACHE_DIR", "/tmp/hl_model_cache"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_file = cache_dir / filename
        if cached_file.is_file() and cached_file.stat().st_size > 1000:
            logger.info("Dùng lại %s đã có trong cache (%s)", filename, cached_file)
            return cached_file

        token = os.environ.get("HF_TOKEN") or None
        try:
            from huggingface_hub import hf_hub_download

            logger.info("Đang tải %s từ Hugging Face Hub (%s)...", filename, hf_repo)
            return Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    filename=filename,
                    token=token,
                )
            )
        except Exception as exc:
            logger.warning("hf_hub_download gặp lỗi (%s) -> chuyển sang tải HTTP streaming trực tiếp...", exc)
            import urllib.request

            url = f"https://huggingface.co/{hf_repo}/resolve/main/{filename}"
            req = urllib.request.Request(url, headers={"User-Agent": "hl-voice-detector/3.0"})
            if token:
                req.add_header("Authorization", f"Bearer {token}")
            tmp_file = cache_dir / f"{filename}.part"
            with urllib.request.urlopen(req, timeout=300) as resp, tmp_file.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=4 * 1024 * 1024)
            tmp_file.replace(cached_file)
            logger.info("Đã tải xong %s (%.1f MB) vào %s", filename, cached_file.stat().st_size / (1024 * 1024), cached_file)
            return cached_file
    return None


def load_config() -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    cfg_path = find_artifact("deploy_config.json", "CONFIG_PATH")
    if cfg_path is not None:
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg.update(json.load(f))
        logger.info("Đã nạp deploy_config.json từ %s", cfg_path)
    return cfg


def build_and_load_model(cfg: Dict[str, Any]) -> nn.Module:
    t0 = time.perf_counter()
    backbone_name = cfg.get("ssl_backbone", "facebook/wav2vec2-xls-r-300m")
    try:
        ssl_cfg = Wav2Vec2Config.from_pretrained(backbone_name)
    except Exception:
        logger.warning("Dùng cấu hình XLS-R-300M nhúng sẵn (offline fallback).")
        ssl_cfg = Wav2Vec2Config(**FALLBACK_XLSR_CONFIG)

    model = Wav2Vec2AASIST(ssl_cfg)

    ckpt_path = find_artifact("best_wav2vec2_aasist_v3.pt", "MODEL_PATH")
    if ckpt_path is None:
        raise FileNotFoundError(
            "Không tìm thấy best_wav2vec2_aasist_v3.pt. "
            "Hãy upload file best_wav2vec2_aasist_v3.pt vào thư mục gốc Space!"
        )

    logger.info("Đang nạp checkpoint PyTorch từ %s ...", ckpt_path)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Chuẩn Hugging Face ZeroGPU: đặt model lên CUDA ngay lúc khởi động (CUDA emulation)
    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(target_device)
    logger.info(
        "Nạp model thành công sau %.2fs trên thiết bị: %s",
        time.perf_counter() - t0,
        target_device,
    )
    return model


CONFIG = load_config()
PREP = CONFIG.get("preprocessing", DEFAULT_CONFIG["preprocessing"])
SR = int(PREP.get("sample_rate", 16000))
SEG_LEN = int(PREP.get("seg_len_samples", 64600))
HOP_LEN = int(PREP.get("hop_len_samples", 32000))
VAD_BUF_SEC = float(PREP.get("vad_buffer_sec", 0.2))
TARGET_RMS_DB = float(PREP.get("target_rms_db", -20.0))
SOS_HP = butter(4, float(PREP.get("highpass_hz", 30.0)), btype="highpass", fs=SR, output="sos")
SOS_LP = butter(8, float(PREP.get("lowpass_hz", 7200.0)), btype="lowpass", fs=SR, output="sos")

# Cho phép skip nạp 1.2GB lúc unit-test DSP bằng biến môi trường SKIP_MODEL_LOAD=1
MODEL: Optional[nn.Module] = None
if os.environ.get("SKIP_MODEL_LOAD") != "1":
    MODEL = build_and_load_model(CONFIG)


# ==============================================================================
# 3. TIỀN XỬ LÝ DSP (CHẠY CPU NGOÀI @spaces.GPU ĐỂ TIẾT KIỆM QUOTA ZEROGPU)
# ==============================================================================
def decode_to_16k_mono(audio_path: str) -> np.ndarray:
    raw_path = Path(audio_path)
    if not raw_path.is_file():
        raise gr.Error("Không tìm thấy file âm thanh đầu vào.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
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
                str(SR),
                "-t",
                str(MAX_AUDIO_SEC),
                "-f",
                "wav",
                "-acodec",
                "pcm_f32le",
                str(wav_out),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if proc.returncode != 0 or not wav_out.is_file():
                err = (proc.stderr or "").strip()
                raise gr.Error(f"Không giải mã được file âm thanh: {err or 'định dạng không hỗ trợ'}")
            y, sr = sf.read(str(wav_out), dtype="float32", always_2d=True)
    else:
        try:
            y, sr = sf.read(str(raw_path), dtype="float32", always_2d=True)
        except Exception as exc:
            raise gr.Error("Thiếu ffmpeg để giải mã định dạng nén (.m4a/.mp3).") from exc

    y = y.mean(axis=1).astype(np.float32)
    if sr != SR:
        g = math.gcd(int(sr), int(SR))
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)

    max_samples = int(MAX_AUDIO_SEC * SR)
    if len(y) > max_samples:
        y = y[:max_samples]
    return y


def preprocess_audio(y: np.ndarray) -> Tuple[np.ndarray, float]:
    if len(y) < int(0.35 * SR):
        raise gr.Error("Đoạn âm thanh quá ngắn (< 0.35 giây). Hãy ghi âm rõ tối thiểu 2–4 giây.")

    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    y = y - float(np.mean(y))

    if float(np.sqrt(np.mean(y ** 2) + 1e-12)) < 1e-5:
        raise gr.Error("Âm thanh hầu như im lặng (không thu được tiếng nói). Hãy kiểm tra micro và thử lại.")

    y = sosfiltfilt(SOS_HP, y).astype(np.float32)
    y = sosfiltfilt(SOS_LP, y).astype(np.float32)

    fl, hl = int(0.025 * SR), int(0.010 * SR)
    if len(y) > fl:
        y_pad = np.pad(y, (0, fl))
        n_frames = 1 + (len(y_pad) - fl) // hl
        strides = (y_pad.strides[0] * hl, y_pad.strides[0])
        frames = np.lib.stride_tricks.as_strided(y_pad, shape=(n_frames, fl), strides=strides)
        e_db = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
        voiced = np.where(e_db >= float(np.max(e_db)) - 40.0)[0]
        if len(voiced) > 0:
            buf = int(VAD_BUF_SEC * SR)
            s_i = max(0, int(voiced[0] * hl) - buf)
            e_i = min(len(y), int((voiced[-1] + 1) * hl) + buf)
            if e_i - s_i >= int(0.35 * SR):
                y = y[s_i:e_i]

    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    target_rms = 10.0 ** (TARGET_RMS_DB / 20.0)
    y = np.clip(y * (target_rms / rms), -0.95, 0.95).astype(np.float32)
    return y, float(len(y) / SR)


def slice_windows(y: np.ndarray) -> np.ndarray:
    if len(y) <= SEG_LEN:
        n_rep = math.ceil(SEG_LEN / max(1, len(y)))
        return np.tile(y, n_rep)[:SEG_LEN][None, :].astype(np.float32)

    starts = list(range(0, len(y) - SEG_LEN + 1, HOP_LEN))
    if starts[-1] != len(y) - SEG_LEN:
        starts.append(len(y) - SEG_LEN)
    return np.stack([y[s : s + SEG_LEN] for s in starts]).astype(np.float32)


def calibrate_platt(raw_prob: float) -> float:
    platt = CONFIG.get("platt_calibration", {})
    a = float(platt.get("a", 4.209179))
    b = float(platt.get("b", 14.103546))
    p = float(np.clip(raw_prob, 1e-6, 1.0 - 1e-6))
    z = a * math.log(p / (1.0 - p)) + b
    if z >= 0:
        return float(1.0 / (1.0 + math.exp(-z)))
    ez = math.exp(z)
    return float(ez / (1.0 + ez))


# ==============================================================================
# 4. SUY LUẬN GPU TRÊN ZEROGPU (CHỈ GIỮ GPU < 0.5s MỖI LƯỢT!)
# ==============================================================================
@spaces.GPU(duration=25)
def run_gpu_inference(segs_np: np.ndarray) -> List[float]:
    if MODEL is None:
        raise gr.Error("Mô hình chưa được nạp.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16

    MODEL.eval()
    probs_all: List[float] = []
    with torch.no_grad():
        for i in range(0, len(segs_np), INFER_BATCH_SIZE):
            xb = torch.from_numpy(segs_np[i : i + INFER_BATCH_SIZE]).to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda):
                logits = MODEL(xb)
            probs = F.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
            probs_all.extend(float(p) for p in probs)
    return probs_all


def predict_voice(audio_path: Optional[str]) -> Tuple[Dict[str, Any], str]:
    if not audio_path:
        raise gr.Error("Hãy thu âm hoặc chọn một file âm thanh trước khi phân tích.")

    t0 = time.perf_counter()
    y_raw = decode_to_16k_mono(audio_path)
    y_clean, duration_sec = preprocess_audio(y_raw)
    segs_np = slice_windows(y_clean)

    seg_probs = run_gpu_inference(segs_np)
    raw_prob_ai = float(np.mean(seg_probs))
    prob_ai = calibrate_platt(raw_prob_ai)
    prob_real = float(1.0 - prob_ai)

    if prob_ai >= 0.65:
        label = "ai"
        verdict_banner = "### 🔴 PHÁT HIỆN: GIỌNG AI (DEEPFAKE)"
        explanation = (
            "Phát hiện đặc trưng tổng hợp nơ-ron / vocoder (TTS hoặc Voice Conversion) "
            f"trên {len(segs_np)} cửa sổ phân tích ({duration_sec:.1f}s)."
        )
    elif prob_ai < 0.35:
        label = "real"
        verdict_banner = "### 🟢 XÁC THỰC: GIỌNG NGƯỜI THẬT (REAL)"
        explanation = (
            "Tín hiệu phổ âm học ổn định, phù hợp với giọng nói người thật tự nhiên "
            f"({duration_sec:.1f}s sau lọc tạp âm)."
        )
    else:
        label = "uncertain"
        verdict_banner = "### 🟡 CẢNH BÁO: KHÔNG CHẮC CHẮN"
        explanation = (
            "Điểm số nằm trong vùng ranh giới nhạy cảm (nhiễu nền, nén mạnh hoặc câu quá ngắn). "
            "Hãy thử ghi âm lại rõ hơn trong 4–6 giây."
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    result = {
        "label": label,
        "prob_ai": round(prob_ai, 4),
        "prob_real": round(prob_real, 4),
        "raw_prob_ai": round(raw_prob_ai, 5),
        "duration_sec": round(duration_sec, 2),
        "num_windows": int(len(segs_np)),
        "inference_ms": elapsed_ms,
        "model_name": CONFIG.get("selected_model", "Wav2Vec2-XLS-R + SA + AASIST + HEM"),
        "explanation": explanation,
    }

    summary_md = (
        f"{verdict_banner}\n\n"
        f"- **Xác suất Giọng AI:** `{prob_ai * 100:.1f}%`\n"
        f"- **Xác suất Người thật:** `{prob_real * 100:.1f}%`\n"
        f"- **Thời lượng phân tích:** `{duration_sec:.1f}s` ({len(segs_np)} cửa sổ · `{elapsed_ms} ms`)\n"
        f"- **Nhận xét:** {explanation}"
    )
    return result, summary_md


# ==============================================================================
# 5. GIAO DIỆN GRADIO + ENDPOINT API (/gradio_api/call/predict) CHO APP ANDROID
# ==============================================================================
with gr.Blocks(
    title="HL Audio Forensics Lab — Nhận Diện Giọng Người & AI",
) as demo:
    gr.Markdown(
        """
        # 🎙️ HL Audio Forensics Lab — Nhận Diện Giọng Người & AI (v3)
        Mô hình **Wav2Vec2-XLS-R-300M + SA + AASIST + Hard Example Mining** chạy trên **Hugging Face ZeroGPU**.
        Thu âm trực tiếp hoặc tải file âm thanh (`.wav`, `.mp3`, `.m4a`, `.opus`...) để kiểm tra — hoặc kết nối từ **App Android HL Voice Detector**.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Âm thanh đầu vào (Thu âm hoặc Tải file)",
            )
            analyze_btn = gr.Button("Phân tích giọng nói", variant="primary", size="lg")
        with gr.Column(scale=1):
            verdict_output = gr.Markdown("### Sẵn sàng phân tích\nChọn file hoặc thu âm rồi bấm **Phân tích giọng nói**.")
            json_output = gr.JSON(label="Kết quả API (JSON cho App Android)")

    # Đặt json_output ở vị trí đầu tiên trong outputs để App Android đọc data[0] trực tiếp
    analyze_btn.click(
        fn=predict_voice,
        inputs=[audio_input],
        outputs=[json_output, verdict_output],
        api_name="predict",
    )


if __name__ == "__main__":
    demo.launch()
