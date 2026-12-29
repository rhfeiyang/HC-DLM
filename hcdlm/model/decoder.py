"""Token predictor (decoder): latent z [B, Ls, D] -> token logits [B, L, V], and decoder_t, its t-conditioned copy.

Self-attention over [input_proj(quiz_embed(quiz)) | input_proj(z) | L output queries] with learned absolute
positions (the quiz only for the puzzle tasks); the logits are read off the output queries. decoder_t adds a
zero-initialized timestep embedding to every position, so it reads the denoiser's prediction of z_0 at level t.
"""
import einops
import torch
import torch.nn as nn

from .layers import RMSNorm, T_EMB_SCALE, TimestepEmbedder, attention

_IGNORE_INDEX = -100


class DecoderBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = RMSNorm(dim)
        self.self_attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.self_attn_out = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(dim // n_heads)
        self.k_norm = RMSNorm(dim // n_heads)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(approximate="tanh"),
                                 nn.Linear(mlp_ratio * dim, dim))
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x):
        qkv = einops.rearrange(self.self_attn_qkv(self.norm1(x)), "b s (three h d) -> b three h s d",
                               three=3, h=self.n_heads)
        q, k, v = qkv.unbind(dim=1)
        h = attention(q=self.q_norm(q), k=self.k_norm(k), v=v)
        x = x + self.dropout1(self.self_attn_out(einops.rearrange(h, "b h s d -> b s (h d)")))
        return x + self.dropout3(self.mlp(self.norm2(x)))


class DecoderBackbone(nn.Module):
    def __init__(self, max_seq_len: int, arch):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, arch.dec_hidden) * 0.02)
        self.blocks = nn.ModuleList([DecoderBlock(dim=arch.dec_hidden, n_heads=arch.dec_heads,
                                                  mlp_ratio=arch.mlp_ratio, dropout=arch.dropout)
                                     for _ in range(arch.dec_blocks)])
        self.norm = RMSNorm(arch.dec_hidden)

    def forward(self, enc, queries):
        x = torch.cat([enc, queries], dim=1)
        x = x + self.pos_embed[:, :x.shape[1], :]
        for block in self.blocks:
            x = block(x)
        return self.norm(x[:, enc.shape[1]:, :])


class LatentDecoder(nn.Module):
    def __init__(self, task, arch, t_cond: bool = False):
        super().__init__()
        self.backbone = DecoderBackbone(max_seq_len=task.max_seq_len, arch=arch)
        self.output_len = task.seq_len
        self.vocab_size = task.vocab_size
        self.input_proj = nn.Linear(arch.feature_dim, arch.dec_hidden)
        self.output_proj = nn.Linear(arch.dec_hidden, task.vocab_size)
        self.bos = nn.Parameter(torch.randn(1, 1, arch.dec_hidden) * 0.02)
        self.quiz_embed = nn.Embedding(task.vocab_size, arch.feature_dim) if task.quiz_len else None
        self.t_embed = TimestepEmbedder(arch.dec_hidden) if t_cond else None

    def reset_zero_init(self):
        """decoder_t starts as the decoder: its timestep embedding outputs zero."""
        if self.t_embed is not None:
            nn.init.zeros_(self.t_embed.mlp[-1].weight)
            nn.init.zeros_(self.t_embed.mlp[-1].bias)

    def hidden(self, z, t=None, quiz=None):
        """[B, L_out, hidden]; t [B] is read only by decoder_t, quiz [B, Lq] only by the puzzle tasks."""
        enc = self.input_proj(z)
        if quiz is not None:
            enc = torch.cat([self.input_proj(self.quiz_embed(quiz)), enc], dim=1)
        queries = self.bos.expand(z.shape[0], self.output_len, -1).clone()
        if self.t_embed is not None:
            t_bias = self.t_embed(t.reshape(-1).float() * T_EMB_SCALE)[:, None, :]
            enc, queries = enc + t_bias, queries + t_bias
        return self.backbone(enc=enc, queries=queries)

    def forward(self, z, t=None, quiz=None):
        return self.output_proj(self.hidden(z=z, t=t, quiz=quiz))

    @torch._dynamo.disable
    def head_ce(self, hidden, target, rows: int = 8):
        """Mean token CE of output_proj(hidden) against target, fused over ``rows`` rows at a time so the
        [B, L, V] logits never exist at once."""
        B, L = target.shape
        h = hidden.reshape(B * L, -1)
        dev = h.device.type
        h = h.to(torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else h.dtype)
        # autograd.Function.apply takes positional arguments only: (hidden, weight, bias, target, chunk)
        total = _LinearCE.apply(h, self.output_proj.weight, self.output_proj.bias, target.reshape(-1), rows * L)
        return total / (B * L)


@torch.compile(dynamic=True)
def _ce_chunk_grad(logits, target):
    """(CE sum, d CE_sum / d logits in logits.dtype) for logits [n, V], target [n]."""
    lf = logits.float()
    valid = target != _IGNORE_INDEX
    tgt = torch.where(valid, target, 0)
    lse = torch.logsumexp(lf, dim=-1)
    loss = ((lse - lf.gather(1, tgt[:, None]).squeeze(1)) * valid).sum()
    hit = torch.arange(lf.shape[1], device=lf.device)[None, :] == tgt[:, None]
    grad = ((torch.exp(lf - lse[:, None]) - hit.to(lf.dtype)) * valid[:, None]).to(logits.dtype)
    return loss, grad


class _LinearCE(torch.autograd.Function):
    """CE sum of (hidden @ weight.T + bias) against target, ``chunk`` rows at a time; the gradients are formed
    chunk by chunk in the forward pass, so only one [chunk, V] logits buffer is alive."""

    @staticmethod
    def forward(ctx, hidden, weight, bias, target, chunk):
        need_h, need_w, need_b = ctx.needs_input_grad[:3]
        dt = hidden.dtype
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            w, b = weight.to(dt), bias.to(dt)
            total = hidden.new_zeros((), dtype=torch.float32)
            dh = torch.empty_like(hidden) if need_h else None
            dw = torch.zeros_like(weight, dtype=torch.float32) if need_w else None
            db = torch.zeros_like(bias, dtype=torch.float32) if need_b else None
            for s in range(0, hidden.shape[0], chunk):
                h, t = hidden[s:s + chunk], target[s:s + chunk]
                loss, g = _ce_chunk_grad(logits=torch.addmm(b, h, w.t()), target=t)
                if dh is not None:
                    dh[s:s + chunk] = g @ w
                if dw is not None:
                    dw.add_(g.t() @ h)
                if db is not None:
                    db.add_(g.sum(0, dtype=torch.float32))
                total = total + loss
        ctx.w_dtype, ctx.b_dtype = weight.dtype, bias.dtype
        ctx.save_for_backward(dh, dw, db)
        return total

    @staticmethod
    def backward(ctx, grad_out):
        dh, dw, db = ctx.saved_tensors
        return (None if dh is None else dh * grad_out.to(dh.dtype),
                None if dw is None else (dw * grad_out).to(ctx.w_dtype),
                None if db is None else (db * grad_out).to(ctx.b_dtype),
                None, None)
