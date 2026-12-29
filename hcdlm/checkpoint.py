"""Checkpoint directory layout:

    config.json            {"task": "lm1b" | "owt" | "sudoku" | "cd5", "stage": "vae" | "denoiser", "step": int}
    model.safetensors      all parameters and buffers of the model at that stage
    ema.pt                 EMA of the trainable parameters under their state_dict names, a shared module under each
                           of its names (training checkpoints with EMA only)
    training_state.pt      optimizer state and step (training checkpoints only)

Released checkpoints (export_checkpoint.py) carry the EMA weights inside model.safetensors and no ema.pt; with
decoder_t they leave out the stage-1 decoder, which sampling does not use. They are fetched from the Hugging Face Hub
by task name: ``resolve_checkpoint("lm1b")`` (see hub.py).
"""
import json
import os

import torch
from safetensors.torch import load_file, save_file

from .configs import get
from .model.decoder import LatentDecoder
from .model.encoder import LatentEncoder
from .model.flow import FlowNet
from .hub import CHECKPOINTS, fetch


def resolve_checkpoint(ckpt: str) -> str:
    """A checkpoint directory, or the name of a released model (lm1b, owt, sudoku, cd5), downloaded on first
    use."""
    if os.path.isdir(ckpt):
        return ckpt
    assert ckpt in CHECKPOINTS, f"{ckpt} is neither a directory nor a released model ({', '.join(CHECKPOINTS)})"
    return fetch(kind="checkpoint", name=ckpt)


def read_config(ckpt_dir: str) -> dict:
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        return json.load(f)


def load_state(ckpt_dir: str, use_ema: bool = True) -> dict:
    """model.safetensors with the EMA weights (ema.pt) copied over the parameters they cover."""
    state = load_file(os.path.join(ckpt_dir, "model.safetensors"))
    ema_path = os.path.join(ckpt_dir, "ema.pt")
    if use_ema and os.path.isfile(ema_path):
        ema = torch.load(ema_path, map_location="cpu")
        unknown = [k for k in ema if k not in state]
        assert not unknown, f"ema.pt has parameters the model does not: {unknown[:5]}"
        state.update(ema)
    return state


def expand_shared(model, params: dict) -> dict:
    """``params`` keyed by ``model.named_parameters()`` names, which name a shared parameter once (Sudoku's shared
    denoiser modules: under block 0) -> keyed by every name ``state_dict()`` gives it. ``load_state_dict`` writes a
    shared parameter once per name, the last one winning, so every name must carry the same value."""
    by_id = {id(p): params[n] for n, p in model.named_parameters() if n in params}
    return {n: by_id[id(p)] for n, p in model.named_parameters(remove_duplicate=False) if id(p) in by_id}


def save_checkpoint(ckpt_dir: str, model, task: str, stage: str, step: int, ema: dict | None = None,
                    training_state: dict | None = None, exclude: tuple[str, ...] = ()):
    """exclude: key prefixes left out of model.safetensors."""
    os.makedirs(ckpt_dir, exist_ok=True)
    save_file({k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()
               if not k.startswith(exclude)},
              os.path.join(ckpt_dir, "model.safetensors"))
    if ema:
        torch.save({k: v.cpu() for k, v in expand_shared(model=model, params=ema).items()},
                   os.path.join(ckpt_dir, "ema.pt"))
    if training_state is not None:
        torch.save(training_state, os.path.join(ckpt_dir, "training_state.pt"))
    with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
        json.dump({"task": task, "stage": stage, "step": step}, f, indent=1)


def load_sampler_modules(ckpt_dir: str, device, use_ema: bool = True):
    """(task name, denoiser, decoder) of a stage-2 checkpoint, in eval mode: all that sampling needs. The decoder
    (decoder_t when the model has one, else the stage-1 decoder) does every readout and the final decoding."""
    cfg = read_config(ckpt_dir)
    assert cfg["stage"] == "denoiser", f"{ckpt_dir} is a {cfg['stage']} checkpoint; sampling needs a denoiser"
    dataset_cfg = get(cfg["task"])
    task, arch = dataset_cfg.task, dataset_cfg.arch
    state = load_state(ckpt_dir=ckpt_dir, use_ema=use_ema)
    flow = FlowNet(task=task, arch=arch)
    dec = LatentDecoder(task=task, arch=arch, t_cond=arch.decoder_t)
    prefix = "decoder_t." if arch.decoder_t else "decoder."
    for pre, module in (("flow.", flow), (prefix, dec)):
        module.load_state_dict({k[len(pre):]: v for k, v in state.items() if k.startswith(pre)}, strict=True)
    if task.tokenizer is not None:
        assert flow.token_surprisal.abs().sum() > 0, "checkpoint has no token surprisal table"
    return task.name, flow.to(device).eval(), dec.to(device).eval()


def load_encoder(ckpt_dir: str, device, use_ema: bool = True):
    """(task name, encoder) of a stage-1 or stage-2 checkpoint, in eval mode. ``encoder(tokens, quiz)`` returns the
    posterior (mu, std) of the latents, [B, latent_len, feature_dim] each; the denoiser was trained on
    z = mu + std * eps."""
    dataset_cfg = get(read_config(ckpt_dir)["task"])
    task, arch = dataset_cfg.task, dataset_cfg.arch
    full = load_state(ckpt_dir=ckpt_dir, use_ema=use_ema)
    state = {k[len("encoder."):]: v for k, v in full.items() if k.startswith("encoder.")}
    enc = LatentEncoder(task=task, arch=arch, bert_mask="bert_mask_embed" in state)
    enc.load_state_dict(state, strict=True)
    return task.name, enc.to(device).eval()
