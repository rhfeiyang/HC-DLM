"""Building blocks shared by the encoder, decoder and denoiser."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

T_EMB_SCALE = 1000.0      # t in [0, 1] -> the timestep embedder's 0..1000 range


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dtype)


class RotaryEmbedding(nn.Module):
    """fp32 (cos, sin) tables [seq, head_dim], cached per (seq_len, device). No buffers, so nothing to load."""

    def __init__(self, head_dim: int, base: int = 10_000):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.inv_freq = None
        self._seq_len = None
        self._cos = self._sin = None

    def forward(self, seq_len: int, device: torch.device):
        if self.inv_freq is None or self.inv_freq.device != device:
            self.inv_freq = 1.0 / (self.base ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim))
            self._seq_len = None
        if self._seq_len != seq_len or self._cos is None or self._cos.device != device:
            freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self._cos, self._sin = emb.cos(), emb.sin()
            self._seq_len = seq_len
        return self._cos, self._sin


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """RoPE on x [B, H, S, D] in fp32, cast back."""
    dtype = x.dtype
    x = x.float()
    return (x * cos[None, None].float() + rotate_half(x) * sin[None, None].float()).to(dtype)


def attention(q, k, v):
    """Bidirectional SDPA, q/k/v [B, H, S, D]."""
    return F.scaled_dot_product_attention(q, k, v)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    """Sinusoidal features of t (already scaled to 0..1000) -> MLP -> [B, hidden]."""

    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.freq_dim = freq_dim

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.timestep_embedding(t=t, dim=self.freq_dim))


def init_weights(model: nn.Module):
    """Linear / Embedding ~ N(0, 0.02) with zero bias, RMSNorm = 1, then each module's own zero init."""
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)
    for m in model.modules():
        if hasattr(m, "reset_zero_init"):
            m.reset_zero_init()
