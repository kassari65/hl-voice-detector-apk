"""Wav2Vec2-XLS-R-300M + 2D Self-Attentive Aggregation (SA) + AASIST architecture (v3)."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Config, Wav2Vec2Model

# Offline fallback config matching `facebook/wav2vec2-xls-r-300m` (preserves ssl.masked_spec_embed)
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


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, temperature: float = 2.0) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.att_proj = nn.Linear(out_dim, out_dim)
        self.att_vec = nn.Parameter(torch.randn(out_dim, 1) * 0.02)
        self.temp = temperature
        self.bn = nn.BatchNorm1d(out_dim)
        self.act = nn.SELU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        _, n_nodes, _ = h.shape
        h_i = h.unsqueeze(2).expand(-1, -1, n_nodes, -1)
        h_j = h.unsqueeze(1).expand(-1, n_nodes, -1, -1)
        e = torch.matmul(torch.tanh(self.att_proj(h_i * h_j)), self.att_vec).squeeze(-1) / self.temp
        alpha = F.softmax(e, dim=-1)
        out = torch.bmm(alpha, h) + h
        out = self.bn(out.transpose(1, 2)).transpose(1, 2)
        return self.act(out)


class HtrgGraphAttentionLayer(nn.Module):
    """Heterogeneous spectral-temporal graph attention layer with master stack node."""

    def __init__(self, in_dim: int, out_dim: int, temperature: float = 2.0) -> None:
        super().__init__()
        self.proj1 = nn.Linear(in_dim, out_dim)
        self.proj2 = nn.Linear(in_dim, out_dim)
        self.att_w = nn.Parameter(torch.randn(out_dim, 1) * 0.02)
        self.temp = temperature
        self.bn = nn.BatchNorm1d(out_dim)
        self.act = nn.SELU(inplace=True)
        self.stk_proj = nn.Linear(out_dim, out_dim)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        stk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
    def __init__(self, ratio: float, in_dim: int) -> None:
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
    def __init__(self, in_ch: int, out_ch: int) -> None:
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
    def __init__(self, channels: int) -> None:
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
    """AASIST graph attention backend operating on projected SSL hidden features."""

    def __init__(self, ssl_dim: int = 1024) -> None:
        super().__init__()
        self.fc_ssl = nn.Linear(ssl_dim, 128)
        self.first_bn = nn.BatchNorm2d(1)
        self.selu = nn.SELU(inplace=True)
        self.encoder = nn.Sequential(
            ResBlock2D(1, 32),
            ResBlock2D(32, 32),
            ResBlock2D(32, 64),
            ResBlock2D(64, 64),
            ResBlock2D(64, 64),
            ResBlock2D(64, 64),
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
    """End-to-end Wav2Vec2-XLS-R-300M + SA + AASIST classifier with per-window z-normalization."""

    def __init__(self, ssl_model: Wav2Vec2Model) -> None:
        super().__init__()
        self.ssl = ssl_model
        self.ssl.config.apply_spec_augment = False
        self.ssl.config.mask_time_prob = 0.0
        self.ssl.config.mask_feature_prob = 0.0
        self.backend = AASISTBackend(ssl_dim=self.ssl.config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - x.mean(dim=-1, keepdim=True)) / torch.sqrt(
            x.var(dim=-1, keepdim=True, unbiased=False) + 1e-7
        )
        ssl_hidden = self.ssl(x).last_hidden_state
        return self.backend(ssl_hidden)


def build_wav2vec2_aasist(
    backbone_name: str = "facebook/wav2vec2-xls-r-300m",
    pretrained_ssl: bool = False,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Wav2Vec2AASIST:
    """Instantiate Wav2Vec2AASIST for training (`pretrained_ssl=True`) or checkpoint loading."""
    if pretrained_ssl:
        ssl_model = Wav2Vec2Model.from_pretrained(backbone_name)
    else:
        try:
            ssl_cfg = Wav2Vec2Config.from_pretrained(backbone_name)
            ssl_cfg.apply_spec_augment = True
            ssl_cfg.mask_time_prob = 0.05
        except Exception:
            ssl_cfg = Wav2Vec2Config(**FALLBACK_XLSR_CONFIG)
        ssl_model = Wav2Vec2Model(ssl_cfg)

    model = Wav2Vec2AASIST(ssl_model)

    if checkpoint_path is not None:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)

    if device is not None:
        model.to(device)
    return model
