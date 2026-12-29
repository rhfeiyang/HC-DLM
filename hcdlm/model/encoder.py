"""Encoder: Ls learned latent queries (one shared start vector + RoPE) self-attend and cross-attend to the token
embeddings of [quiz | tokens]. A linear head gives (mu, log var); mu is normalized by LayerNorm (no affine) except
for Countdown."""
import math

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm, RotaryEmbedding, apply_rotary_emb, attention


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = RMSNorm(dim)
        self.self_attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.self_attn_out = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(dim // n_heads)
        self.k_norm = RMSNorm(dim // n_heads)
        self.dropout1 = nn.Dropout(dropout)
        self.cross_norm = RMSNorm(dim)
        self.cross_kv_norm = RMSNorm(dim)
        self.cross_q = nn.Linear(dim, dim, bias=False)
        self.cross_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.cross_attn_out = nn.Linear(dim, dim, bias=False)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(approximate="tanh"),
                                 nn.Linear(mlp_ratio * dim, dim))
        self.dropout3 = nn.Dropout(dropout)

    def _self_attn(self, x, rotary):
        qkv = einops.rearrange(self.self_attn_qkv(x), "b s (three h d) -> b three h s d", three=3, h=self.n_heads)
        q, k, v = qkv.unbind(dim=1)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = rotary
        q, k = apply_rotary_emb(x=q, cos=cos, sin=sin), apply_rotary_emb(x=k, cos=cos, sin=sin)
        return einops.rearrange(attention(q=q, k=k, v=v), "b h s d -> b s (h d)")

    def _cross_attn(self, x, source, rotary, src_rotary):
        q = einops.rearrange(self.cross_q(x), "b s (h d) -> b h s d", h=self.n_heads)
        k, v = self.cross_kv(source).chunk(2, dim=-1)
        k = einops.rearrange(k, "b s (h d) -> b h s d", h=self.n_heads)
        v = einops.rearrange(v, "b s (h d) -> b h s d", h=self.n_heads)
        q = apply_rotary_emb(x=q, cos=rotary[0], sin=rotary[1])
        k = apply_rotary_emb(x=k, cos=src_rotary[0], sin=src_rotary[1])
        return einops.rearrange(attention(q=q, k=k, v=v), "b h s d -> b s (h d)")

    def forward(self, x, source, rotary, src_rotary):
        x = x + self.dropout1(self.self_attn_out(self._self_attn(x=self.norm1(x), rotary=rotary)))
        x = x + self.dropout2(self.cross_attn_out(self._cross_attn(
            x=self.cross_norm(x), source=self.cross_kv_norm(source), rotary=rotary, src_rotary=src_rotary)))
        return x + self.dropout3(self.mlp(self.norm2(x)))


class EncoderBackbone(nn.Module):
    def __init__(self, arch):
        super().__init__()
        head_dim = arch.enc_hidden // arch.enc_heads
        self.rotary_emb = RotaryEmbedding(head_dim)
        self.src_rotary_emb = RotaryEmbedding(head_dim)
        self.blocks = nn.ModuleList([EncoderBlock(dim=arch.enc_hidden, n_heads=arch.enc_heads,
                                                  mlp_ratio=arch.mlp_ratio, dropout=arch.dropout)
                                     for _ in range(arch.enc_blocks)])
        self.start_latent = nn.Parameter(torch.randn(1, 1, arch.enc_hidden) * 0.02)

    def forward(self, source, n_latents: int):
        x = self.start_latent.expand(source.shape[0], n_latents, -1)
        rotary = self.rotary_emb(seq_len=n_latents, device=x.device)
        src_rotary = self.src_rotary_emb(seq_len=source.shape[1], device=source.device)
        for block in self.blocks:
            x = block(x=x, source=source, rotary=rotary, src_rotary=src_rotary)
        return x


class EmbeddingLayer(nn.Module):
    def __init__(self, dim: int, vocab_size: int):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty(vocab_size, dim))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x):
        return self.embedding[x]


class LatentEncoder(nn.Module):
    def __init__(self, task, arch, bert_mask: bool = False):
        super().__init__()
        self.backbone = EncoderBackbone(arch)
        self.vocab_embed = EmbeddingLayer(dim=arch.enc_hidden, vocab_size=task.vocab_size)
        self.output_proj = nn.Linear(arch.enc_hidden, 2 * arch.feature_dim)
        # stage 1 only: the embedding of masked input tokens for the masked-reconstruction loss
        self.bert_mask_embed = nn.Parameter(torch.zeros(1, 1, arch.enc_hidden)) if bert_mask else None
        self.latent_len = task.latent_len
        self.enc_ln = arch.enc_ln

    def forward(self, tokens, quiz=None, mask=None):
        """(mu, std), each [B, Ls, D]; ``mask`` [B, L] marks token positions (never quiz positions) replaced by the
        mask embedding."""
        source = self.vocab_embed(tokens if quiz is None else torch.cat([quiz, tokens], dim=1))
        if mask is not None:
            L = tokens.shape[1]
            sol = torch.where(mask.unsqueeze(-1), self.bert_mask_embed.to(source.dtype), source[:, -L:])
            source = torch.cat([source[:, :-L], sol], dim=1)
        mu, log_var = self.output_proj(self.backbone(source=source, n_latents=self.latent_len)).chunk(2, dim=-1)
        if self.enc_ln:
            mu = F.layer_norm(mu, mu.shape[-1:])
        std = torch.exp(log_var.clamp(min=-20.0, max=10.0) / 2)
        return mu, std
