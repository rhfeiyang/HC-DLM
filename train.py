"""Train stage 1 (VAE) or stage 2 (denoiser) with the fixed hyperparameters of hcdlm/configs/<task>.py.

    torchrun --nproc_per_node=<gpus> train.py --task lm1b --stage vae      --data_dir data --out_dir runs/lm1b_vae
    torchrun --nproc_per_node=<gpus> train.py --task lm1b --stage denoiser --data_dir data \
        --out_dir runs/lm1b_denoiser --vae_ckpt runs/lm1b_vae/checkpoint-80000
(tasks: lm1b, owt, sudoku, cd5)

The global batch size is fixed per task and stage; --micro_batch only sets the per-GPU batch, and the gradient is
accumulated over global_batch / (gpus * micro_batch) micro-batches. Multi-GPU runs use torch.distributed + DDP
(one process per GPU, started by torchrun); a plain ``python train.py`` runs on one GPU.
"""
import argparse
import contextlib
import json
import math
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from hcdlm.tasks import data as D
from hcdlm.checkpoint import load_state, read_config, save_checkpoint
from hcdlm.configs import CONFIGS, get
from hcdlm.model import HCDLM
from hcdlm.sampler import sample


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=sorted(CONFIGS))
    p.add_argument("--stage", required=True, choices=["vae", "denoiser"])
    p.add_argument("--data_dir", required=True, help="directory written by prepare_data.py")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--vae_ckpt", default=None, help="stage 2: the stage-1 checkpoint to start from")
    p.add_argument("--resume", default=None, help="checkpoint directory of this run to continue from")
    p.add_argument("--micro_batch", type=int, default=None, help="per-GPU batch (default: global batch / GPUs)")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--log_every", type=int, default=100)
    return p.parse_args()


def setup_dist():
    """(rank, world size, local GPU index); torchrun sets RANK / LOCAL_RANK, a plain python run is a single process."""
    if "RANK" not in os.environ:
        return 0, 1, 0
    dist.init_process_group("nccl")
    rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    return rank, world, local


def unpack(batch, device):
    """(tokens, quiz or None) on the device: text batches are token tensors, puzzle batches (quiz, solution)."""
    if isinstance(batch, (list, tuple)):
        quiz, tokens = batch
        return tokens.to(device, non_blocking=True), quiz.to(device, non_blocking=True)
    return batch.to(device, non_blocking=True), None


def batches(loader, sampler, epoch: int):
    """Endless stream of batches, reshuffled every epoch."""
    while True:
        sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def all_reduce_sum(t, world):
    if world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


class EMA:
    """Exponential moving average of the trainable parameters, kept on the GPU next to them."""

    def __init__(self, model, decay: float):
        self.decay = decay
        self.params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        """ema <- ema + (1 - decay) * (live - ema), one fused op over all parameters."""
        named = dict(model.named_parameters())
        ema = list(self.params.values())
        cur = [named[n].detach() for n in self.params]
        torch._foreach_lerp_(ema, cur, 1 - self.decay)

    @torch.no_grad()
    def swap(self, model):
        """Exchange the live and EMA weights (call twice to restore)."""
        named = dict(model.named_parameters())
        for n, e in self.params.items():
            tmp = named[n].detach().clone()
            named[n].copy_(e)
            e.copy_(tmp)


@torch.no_grad()
def calibrate(model, loader, cfg, world, device):
    """Per-dim scale/shift of the frozen encoder's latents (z = mu + std * eps) over cfg.calib_samples training
    examples."""
    model.eval()
    s = ss = None
    n = torch.zeros((), dtype=torch.float64, device=device)
    for batch in loader:
        tokens, quiz = unpack(batch=batch, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.latents(tokens=tokens, quiz=quiz).double()
        s = z.sum(0) if s is None else s + z.sum(0)
        ss = z.pow(2).sum(0) if ss is None else ss + z.pow(2).sum(0)
        n += z.shape[0]
        if n >= math.ceil(cfg.calib_samples / world):
            break
    for t in (s, ss, n):
        all_reduce_sum(t=t, world=world)
    coef = model.flow.install_calibration(s=s, ss=ss, n=n, latent_std=cfg.latent_std)
    model.train()
    return coef


def eval_batches(data_dir, task, device, n, batch):
    """The first n held-out examples (all of them when there are fewer), ``batch`` at a time."""
    ds = D.eval_dataset(data_dir=data_dir, task=task)
    n = min(n, len(ds))
    for s in range(0, n, batch):
        items = [ds[j] for j in range(s, min(s + batch, n))]
        batch_items = torch.stack(items) if torch.is_tensor(items[0]) else tuple(torch.stack(x) for x in zip(*items))
        yield unpack(batch=batch_items, device=device)


@torch.no_grad()
def eval_vae(model, data_dir, task, device, n=512, batch=64):
    """Reconstruction token accuracy on the held-out split."""
    model.eval()
    hit = total = 0
    for tokens, quiz in eval_batches(data_dir=data_dir, task=task, device=device, n=n, batch=batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.decoder(z=model.latents(tokens=tokens, quiz=quiz), quiz=quiz).argmax(-1)
        hit += (pred == tokens).sum().item()
        total += tokens.numel()
    model.train()
    return hit / total


def _sampler_modules(model):
    """(denoiser, decoder) as load_sampler_modules gives them for the exported checkpoint."""
    return model.flow, model.decoder_t if model.decoder_t is not None else model.decoder


@torch.no_grad()
def write_samples(model, task, path, step, n=4):
    """Text: append n samples to samples.txt."""
    from hcdlm.tasks.text import detokenize
    model.eval()
    flow, decoder = _sampler_modules(model)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ids = sample(flow=flow, decoder=decoder, cfg=get(task.name).sampler, num_samples=n)
    model.train()
    with open(path, "a") as f:
        texts = [detokenize(task=task.name, ids=r) for r in ids.cpu()]
        f.write(f"===== step {step} =====\n" + "\n\n".join(texts) + "\n\n")


@torch.no_grad()
def eval_puzzles(model, data_dir, task, device, n=1000):
    """Puzzles: accuracy on the first n problems of the first test split (all of them when there are fewer)."""
    from hcdlm.tasks.puzzles import correct
    model.eval()
    hit = total = 0
    flow, decoder = _sampler_modules(model)
    batches_ = eval_batches(data_dir=data_dir, task=task, device=device, n=n, batch=get(task.name).eval.batch_size)
    for solution, quiz in batches_:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = sample(flow=flow, decoder=decoder, cfg=get(task.name).sampler, quiz=quiz)
        hit += correct(task_name=task.name, pred=pred, quiz=quiz, solution=solution).sum().item()
        total += quiz.shape[0]
    model.train()
    return hit / total


def main():
    # ---- processes, config, batch split
    args = parse_args()
    rank, world, local = setup_dist()
    device = torch.device("cuda", local)
    dataset_cfg = get(args.task)
    task = dataset_cfg.task
    cfg = dataset_cfg.train_config(args.stage)
    micro = args.micro_batch or cfg.global_batch // world
    accum = cfg.global_batch // (world * micro)
    assert accum * world * micro == cfg.global_batch, \
        f"global batch {cfg.global_batch} is not divisible into {world} GPUs x {micro} x accumulation"
    main_proc = rank == 0
    if main_proc:
        os.makedirs(args.out_dir, exist_ok=True)
    log = (lambda msg: print(msg, flush=True)) if main_proc else (lambda msg: None)

    # ---- model: the same initialization on every rank; then one of three starts:
    #      resume this run / stage 2 from a stage-1 checkpoint / stage 1 from scratch
    torch.manual_seed(args.seed)
    model = HCDLM(task=task, arch=dataset_cfg.arch, stage=args.stage, train_cfg=cfg).to(device)
    step = 0
    if args.resume:
        model.load_state_dict(load_state(ckpt_dir=args.resume, use_ema=False), strict=True)
        if args.stage == "denoiser":
            for p in list(model.encoder.parameters()) + list(model.decoder.parameters()):
                p.requires_grad_(False)
        step = read_config(args.resume)["step"]
    elif args.stage == "denoiser":
        assert args.vae_ckpt, "stage 2 needs --vae_ckpt"
        assert read_config(args.vae_ckpt)["stage"] == "vae"
        model.init_from_vae(load_state(ckpt_dir=args.vae_ckpt, use_ema=True))     # frozen parts take the stage-1 EMA
        if task.tokenizer is not None:
            surprisal = D.token_surprisal(data_dir=args.data_dir, task=task, max_tokens=cfg.surprisal_max_tokens)
            model.flow.token_surprisal.copy_(surprisal.to(device))
    torch.manual_seed(args.seed + rank)          # each rank draws its own t, noise and masks from here on

    # ---- data: each rank reads its own shard, reshuffled every epoch
    train_ds = D.train_dataset(data_dir=args.data_dir, task=task, augment=cfg.augment)
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed + step,
                                 drop_last=True)
    loader = DataLoader(train_ds, batch_size=micro, sampler=sampler, num_workers=args.num_workers, pin_memory=True,
                        drop_last=True, persistent_workers=args.num_workers > 0)
    # ---- stage 2: latent standardization for the denoiser (a resumed run has it in its checkpoint)
    if args.stage == "denoiser" and not args.resume:
        coef = calibrate(model=model, loader=loader, cfg=cfg, world=world, device=device)
        log(f"latent scale calibrated: coef min/median/max {coef.min():.4g}/{coef.median():.4g}/{coef.max():.4g}")

    # ---- optimizer (constant lr after a linear warmup), EMA, and their state when resuming
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, s / max(1, cfg.warmup_steps)))
    ema = EMA(model=model, decay=cfg.ema_decay) if cfg.ema_decay > 0 else None
    if args.resume:
        st = torch.load(os.path.join(args.resume, "training_state.pt"), map_location="cpu")
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        if ema is not None:
            saved = torch.load(os.path.join(args.resume, "ema.pt"), map_location="cpu")
            ema.params = {k: saved[k].to(device) for k in ema.params}     # ema.pt also names shared modules per block
    # ---- clipping groups: decoder_t is clipped on its own, so its CE cannot shrink the denoiser's step
    clip_groups = [trainable]
    if args.stage == "denoiser":
        clip_groups = [list(model.flow.parameters())]
        if model.decoder_t is not None:
            clip_groups.insert(0, list(model.decoder_t.parameters()))

    # ---- compiled forward; DDP all-reduces the gradients across ranks in backward
    fwd = model if args.no_compile else torch.compile(model)
    net = DDP(fwd, device_ids=[local]) if world > 1 else fwd
    log(f"task={args.task} stage={args.stage} gpus={world} micro_batch={micro} accum={accum} "
        f"global_batch={cfg.global_batch} steps={cfg.max_steps} "
        f"trainable={sum(p.numel() for p in trainable) / 1e6:.1f}M")
    if main_proc:
        with open(os.path.join(args.out_dir, "run.json"), "w") as f:
            json.dump({"args": vars(args), "config": cfg.__dict__, "world": world}, f, indent=1)

    # ---- training loop
    model.train()
    stream = batches(loader=loader, sampler=sampler, epoch=step * cfg.global_batch // max(len(train_ds), 1))
    t0 = time.time()
    while step < cfg.max_steps:
        loss_avg, metrics_avg = 0.0, {}          # means over the micro-batches of the step, for the log
        # gradient accumulation: only the last micro-batch all-reduces (DDP decides this at forward time)
        for k in range(accum):
            tokens, quiz = unpack(batch=next(stream), device=device)
            ctx = net.no_sync() if (world > 1 and k < accum - 1) else contextlib.nullcontext()
            with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
                loss, metrics = net(tokens=tokens, quiz=quiz)
            (loss / accum).backward()
            loss_avg = loss_avg + loss.detach() / accum
            for name, v in metrics.items():
                metrics_avg[name] = metrics_avg.get(name, 0.0) + v / accum
        # clip, update, then fold the new weights into the EMA
        for group in clip_groups:
            torch.nn.utils.clip_grad_norm_(group, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(model)
        step += 1

        # log rank 0's step means
        if step % args.log_every == 0 and main_proc:
            rec = {"step": step, "lr": scheduler.get_last_lr()[0], "loss": loss_avg.item(),
                   **{k: v.item() for k, v in metrics_avg.items()},
                   "it_per_s": args.log_every / (time.time() - t0)}
            t0 = time.time()
            log(json.dumps(rec))
            with open(os.path.join(args.out_dir, "log.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        # checkpoint + a quick evaluation with the EMA weights, on rank 0 while the others wait at the barrier
        if step % cfg.save_steps == 0 or step == cfg.max_steps:
            if main_proc:
                ckpt = os.path.join(args.out_dir, f"checkpoint-{step}")
                save_checkpoint(ckpt_dir=ckpt, model=model, task=args.task, stage=args.stage, step=step,
                                ema=None if ema is None else ema.params,
                                training_state={"optimizer": optimizer.state_dict(),
                                                "scheduler": scheduler.state_dict()})
                if ema is not None:
                    ema.swap(model)
                if args.stage == "vae":
                    acc = eval_vae(model=model, data_dir=args.data_dir, task=task, device=device)
                    log(json.dumps({"step": step, "eval_recon_token_acc": acc}))
                elif task.quiz_len:
                    acc = eval_puzzles(model=model, data_dir=args.data_dir, task=task, device=device)
                    log(json.dumps({"step": step, "eval_acc_1000": acc}))
                else:
                    write_samples(model=model, task=task, path=os.path.join(args.out_dir, "samples.txt"), step=step)
                if ema is not None:
                    ema.swap(model)
                log(f"saved {ckpt}")
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
