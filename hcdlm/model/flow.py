"""Continuous denoiser: a DiT that predicts the clean latent z_0 from z_t = (1 - t) z_0 + t eps, the token scaffold
k_t and, for the puzzle tasks, the quiz.

The input stream is [quiz | embed(k_t) | z_t] (RoPE over the whole stream); the output is read off the latent
positions. In training, k_t is the clean sequence with each token replaced by a uniform random id with probability
t, and a share of rows gets the null scaffold (all random ids) for CFG. The denoiser works on the per-dim
standardized latent (z - fm_shift_vec) * fm_scale_vec.
"""
import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm, RotaryEmbedding, T_EMB_SCALE, TimestepEmbedder, apply_rotary_emb, attention, modulate

T_EPS = 1e-4              # training t is clamped to [T_EPS, 1 - T_EPS]


class DiTBlock(nn.Module):
    """adaLN-zero block: self-attention (RoPE, QK-norm) + MLP, modulated by the timestep."""

    def __init__(self, dim: int, n_heads: int, cond_dim: int, mlp_ratio: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.norm1 = RMSNorm(dim)
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(dim // n_heads)
        self.k_norm = RMSNorm(dim // n_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(approximate="tanh"),
                                 nn.Linear(mlp_ratio * dim, dim))
        self.reset_zero_init()

    def reset_zero_init(self):
        nn.init.zeros_(self.adaLN_modulation.weight)
        nn.init.zeros_(self.adaLN_modulation.bias)

    def _residual(self, h, gate, x):
        return x + gate * F.dropout(h, p=self.dropout, training=self.training)

    def forward(self, x, rotary, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
        qkv = einops.rearrange(self.attn_qkv(modulate(x=self.norm1(x), shift=shift_msa, scale=scale_msa)),
                               "b s (three h d) -> b three h s d", three=3, h=self.n_heads)
        q, k, v = qkv.unbind(dim=1)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = rotary
        q, k = apply_rotary_emb(x=q, cos=cos, sin=sin), apply_rotary_emb(x=k, cos=cos, sin=sin)
        h = self.attn_out(einops.rearrange(attention(q=q, k=k, v=v), "b h s d -> b s (h d)"))
        x = self._residual(h=h, gate=gate_msa, x=x)
        h = self.mlp(modulate(x=self.norm2(x), shift=shift_mlp, scale=scale_mlp))
        return self._residual(h=h, gate=gate_mlp, x=x)


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int, cond_dim: int):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size)
        self.reset_zero_init()

    def reset_zero_init(self):
        for p in (self.linear.weight, self.linear.bias, self.adaLN_modulation.weight, self.adaLN_modulation.bias):
            nn.init.zeros_(p)

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        return self.linear(modulate(x=self.norm_final(x), shift=shift, scale=scale))


class DiT(nn.Module):
    def __init__(self, in_dim: int, arch):
        super().__init__()
        dim = arch.flow_hidden
        self.input_proj = nn.Linear(in_dim, dim)
        self.sigma_map = TimestepEmbedder(arch.flow_cond)
        self.rotary_emb = RotaryEmbedding(dim // arch.flow_heads)
        self.blocks = nn.ModuleList([DiTBlock(dim=dim, n_heads=arch.flow_heads, cond_dim=arch.flow_cond,
                                              mlp_ratio=arch.mlp_ratio, dropout=arch.dropout)
                                     for _ in range(arch.flow_blocks)])
        if arch.flow_shared:          # one adaLN projection and one attention (qkv, out) shared by all blocks
            ada = nn.Linear(arch.flow_cond, 6 * dim)
            qkv, out = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim, bias=False)
            for block in self.blocks:
                block.adaLN_modulation, block.attn_qkv, block.attn_out = ada, qkv, out
        self.output_layer = FinalLayer(hidden_size=dim, out_channels=in_dim, cond_dim=arch.flow_cond)

    def forward(self, x, t):
        x = self.input_proj(x)
        c = F.silu(self.sigma_map(t))
        rotary = self.rotary_emb(seq_len=x.shape[1], device=x.device)
        for block in self.blocks:
            x = block(x=x, rotary=rotary, c=c)
        return self.output_layer(x=x, c=c)


class FlowNet(nn.Module):
    def __init__(self, task, arch):
        super().__init__()
        self.vocab_size = task.vocab_size
        self.latent_len = task.latent_len
        self.latent_dim = arch.feature_dim
        self.backbone = DiT(in_dim=arch.feature_dim, arch=arch)
        self.quiz_embed = nn.Embedding(task.vocab_size, arch.feature_dim) if task.quiz_len else None
        self.sol_embed = nn.Embedding(task.vocab_size, arch.feature_dim)        # scaffold embedding
        # Per-dim standardization of the frozen encoder's latents (installed by install_calibration).
        self.register_buffer("fm_scale_vec", torch.ones(arch.feature_dim))
        self.register_buffer("fm_shift_vec", torch.zeros(arch.feature_dim))
        # Corpus surprisal -log p(v) of every token id; the text samplers re-noise frequent readouts first.
        self.register_buffer("token_surprisal", torch.zeros(task.vocab_size))

    def to_flow(self, z):
        return (z - self.fm_shift_vec) * self.fm_scale_vec

    def from_flow(self, z):
        return z / self.fm_scale_vec + self.fm_shift_vec

    def forward(self, z_t, t, k_t, quiz=None):
        """pred z_0 [B, Ls, D] (standardized space) from z_t [B, Ls, D], t [B], scaffold ids k_t [B, L] and the
        quiz [B, Lq] (puzzle tasks)."""
        parts = [self.sol_embed(k_t), z_t]
        if quiz is not None:
            parts.insert(0, self.quiz_embed(quiz))
        return self.backbone(x=torch.cat(parts, dim=1), t=t * T_EMB_SCALE)[:, -z_t.shape[1]:]

    def random_ids(self, shape, device, dtype=torch.long):
        """Uniform random token ids (a full row is the null scaffold)."""
        return torch.randint(0, self.vocab_size, shape, device=device, dtype=dtype)

    def noise_tokens(self, tokens, t):
        """Replace each token by a uniform random id with probability t [B]."""
        t = t.view(tokens.shape[0], 1)
        rand_tok = self.random_ids(shape=tokens.shape, device=tokens.device, dtype=tokens.dtype)
        keep = torch.rand(tokens.shape, device=tokens.device) >= t
        return torch.where(keep, tokens, rand_tok)

    # ------------------------------------------------------------------ training

    @torch.no_grad()
    def install_calibration(self, s, ss, n, latent_std: float):
        """Per-dim shift (mean) and scale (latent_std / std) from the sums s, ss [Ls, D] of z and z^2 over n
        encoder samples; the variance is taken per (position, dim), then averaged over positions."""
        mean = (s / n).mean(dim=0)
        var = ((ss - s.pow(2) / n) / (n - 1)).mean(dim=0).clamp_min(0)
        coef = (latent_std / var.clamp_min(1e-12).sqrt()).clamp(1e-2, 1e2)
        self.fm_scale_vec.copy_(coef.to(self.fm_scale_vec.dtype))
        self.fm_shift_vec.copy_(mean.to(self.fm_shift_vec.dtype))
        return coef

    def sample_t(self, B, device, logit_normal_loc):
        if logit_normal_loc is None:
            return torch.rand(B, device=device) * (1.0 - 2 * T_EPS) + T_EPS
        return torch.sigmoid(torch.randn(B, device=device) + logit_normal_loc).clamp(T_EPS, 1.0 - T_EPS)

    def loss(self, z, tokens, cfg, quiz=None):
        """x0-MSE in the standardized space. Returns (loss, pred z_0 in the latent's own space, t)."""
        B = z.shape[0]
        eps = torch.randn_like(z)
        t = self.sample_t(B=B, device=z.device, logit_normal_loc=cfg.t_logit_normal_loc)
        z_s = self.to_flow(z)
        tb = t[:, None, None]
        z_t = (1.0 - tb) * z_s + tb * eps
        k_t = self.noise_tokens(tokens=tokens, t=t)
        if self.training and cfg.scaffold_drop > 0:
            drop = torch.rand(B, device=z.device) < cfg.scaffold_drop
            k_t = torch.where(drop[:, None], self.random_ids(shape=tokens.shape, device=tokens.device), k_t)
        pred_s = self.forward(z_t=z_t, t=t, k_t=k_t, quiz=quiz).float()
        return F.mse_loss(pred_s, z_s.float()), self.from_flow(pred_s), t
