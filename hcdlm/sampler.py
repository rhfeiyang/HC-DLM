"""The HC-DLM sampler (Algorithm 2 of the paper). One step from t to t' < t:

1. predict z_0 from (z_t, t, k_t [, quiz]). Above ``scaffold_t_max`` the denoiser sees the null scaffold instead of
   k_t; below it, CFG over the scaffold: pred = pred(null) + w * (pred(k_t) - pred(null));
2. move z to level t' by an Euler step (ODE), or by the same step from a slightly re-noised z_t (SDE, ``sde_offset``);
3. read the prediction out to tokens at level t (argmax, or a draw at ``readout_temp``);
4. re-noise the readout to level t' through the uniform kernel to form k_t'. With ``freq_share > 0`` exactly
   n = round(L t') positions are re-noised: the round(freq_share n) most frequent readouts, then the rest at random.

The final latent is decoded at t = 0 by argmax. z lives in the denoiser's standardized space. ``decoder(z, t, quiz)``
is decoder_t when the model has one, else the stage-1 decoder (which ignores t).
"""
import math

import torch


def _euler(z, pred, t_curr, t_next):
    """Step along the linear path z_t = (1 - t) z_0 + t eps implied by pred z_0."""
    eps_hat = (z - (1 - t_curr) * pred) / t_curr.clamp_min(1e-8)
    return (1 - t_next) * pred + t_next * eps_hat


def _sde_renoise(z, t: float, offset: float):
    """Re-noise z_t to the level t_b whose log noise-to-signal ratio is higher by ``offset``: (z_b, t_b)."""
    r = t / (1 - t) * math.exp(offset / 2)
    t_b = r / (1 + r)
    z_b = (1 - t_b) / (1 - t) * z + t_b * math.sqrt(-math.expm1(-offset)) * torch.randn_like(z)
    return z_b, t_b


def _guided(flow, z, t, k_t, w, quiz):
    """CFG over the token scaffold in one 2B pass: rows [:B] see k_t, rows [B:] the null scaffold."""
    null = flow.random_ids(shape=k_t.shape, device=z.device)
    q2 = None if quiz is None else torch.cat([quiz, quiz])
    pred2 = flow(z_t=torch.cat([z, z]), t=torch.cat([t, t]), k_t=torch.cat([k_t, null]), quiz=q2).float()
    pred_c, pred_u = pred2.chunk(2, dim=0)
    return torch.lerp(pred_u, pred_c, w)


def _freq_first_renoise(flow, tokens, t_k: float, share: float):
    """Re-noise n = round(L t_k) positions per row: the round(share n) readouts with the lowest corpus surprisal
    (most frequent ids), then the remaining ones at random."""
    B, L = tokens.shape
    n = torch.full((B,), round(t_k * L), device=tokens.device, dtype=torch.float32)
    n_rank = (share * n).round()
    surp = flow.token_surprisal[tokens]
    score = surp + 1e-4 * torch.rand_like(surp)                  # random tie-break between equal ids
    hidden = score.argsort(dim=-1).argsort(dim=-1) < n_rank[:, None]
    rest = torch.rand_like(score).masked_fill(hidden, 2.0)
    hidden = hidden | (rest.argsort(dim=-1).argsort(dim=-1) < (n - n_rank)[:, None])
    return torch.where(hidden, flow.random_ids(shape=tokens.shape, device=tokens.device, dtype=tokens.dtype), tokens)


def _next_scaffold(flow, decoder, pred_z0, t_read: float, t_next: float, cfg, quiz):
    """Read pred z_0 out at level t_read and re-noise the readout to t_next."""
    B = pred_z0.shape[0]
    logits = decoder(z=pred_z0, t=torch.full((B,), t_read, device=pred_z0.device), quiz=quiz)
    tokens = sample_from_logits(logits=logits, temperature=cfg.readout_temp)
    if cfg.freq_share > 0:
        return _freq_first_renoise(flow=flow, tokens=tokens, t_k=t_next, share=cfg.freq_share)
    return flow.noise_tokens(tokens=tokens, t=torch.full((B,), t_next, device=pred_z0.device))


@torch.no_grad()
def sample_latents(flow, decoder, cfg, num_samples: int = 0, quiz=None):
    """Clean latents [B, Ls, D] in the latent's own space."""
    dev = flow.fm_scale_vec.device
    B = num_samples if quiz is None else quiz.shape[0]
    Ls, L = flow.latent_len, decoder.output_len
    ts = torch.linspace(0.0, 1.0, cfg.steps + 1, device=dev)
    if cfg.t_pow != 1.0:
        ts = ts ** cfg.t_pow
    z = torch.randn(B, Ls, flow.latent_dim, device=dev)
    k_t = flow.random_ids(shape=(B, L), device=dev)   # k_T ~ uniform: the first step already sees the null scaffold
    n = cfg.steps
    for i in range(n, 0, -1):
        t_curr, t_next = ts[i], ts[i - 1]
        tv = t_curr.item()
        t = torch.full((B,), tv, device=dev)
        w = 0.0 if tv > cfg.scaffold_t_max else cfg.cfg_scale
        use_null = w == 0.0 and i < n
        k_in = flow.random_ids(shape=(B, L), device=dev) if use_null else k_t
        z_in, t_in, t_from = z, t, t_curr
        if cfg.sde_offset is not None and 0 < tv < 1 - 1e-6:
            z_in, t_b = _sde_renoise(z=z, t=tv, offset=cfg.sde_offset)
            t_in = torch.full_like(t, t_b)
            t_from = torch.as_tensor(t_b, device=dev, dtype=t_next.dtype)
        if not use_null and w != 1.0 and i < n:
            pred = _guided(flow=flow, z=z_in, t=t_in, k_t=k_in, w=w, quiz=quiz)
        else:
            pred = flow(z_t=z_in, t=t_in, k_t=k_in, quiz=quiz)
        z = _euler(z=z_in, pred=pred, t_curr=t_from, t_next=t_next)
        if i > 1:
            k_t = _next_scaffold(flow=flow, decoder=decoder, pred_z0=flow.from_flow(pred), t_read=float(t_curr),
                                 t_next=float(t_next), cfg=cfg, quiz=quiz)
    return flow.from_flow(z)


@torch.no_grad()
def sample(flow, decoder, cfg, num_samples: int = 0, quiz=None):
    """Token ids [B, L]: ``num_samples`` unconditional samples, or one solution per row of ``quiz`` [B, Lq].
    Run it under torch.autocast(bfloat16)."""
    z0 = sample_latents(flow=flow, decoder=decoder, cfg=cfg, num_samples=num_samples, quiz=quiz)
    return decoder(z=z0, t=torch.zeros(z0.shape[0], device=z0.device), quiz=quiz).argmax(-1)


def sample_from_logits(logits, temperature: float):
    """Argmax at temperature 0; else Gumbel-max, i.e. a draw from softmax(logits / temperature)."""
    if temperature == 0.0:
        return logits.argmax(dim=-1)
    shape, V = logits.shape[:-1], logits.shape[-1]
    flat = logits.reshape(-1, V)
    out = torch.empty(flat.shape[0], dtype=torch.long, device=logits.device)
    chunk = max(1, min(flat.shape[0], (1 << 28) // V))
    for i in range(0, flat.shape[0], chunk):
        x = flat[i:i + chunk].float() / temperature
        out[i:i + chunk] = (x - torch.empty_like(x).exponential_().log()).argmax(-1)
    return out.view(shape)
