"""Samples from a checkpoint with the samplers of hcdlm/configs/<task>.py, and optionally their evaluation.

--ckpt is a released model name (lm1b, owt, sudoku, cd5: downloaded from the Hugging Face Hub), a released checkpoint
directory, or a training checkpoint-<step> directory (its EMA weights are used when it has them).

Text (lm1b, owt): unconditional samples; --eval adds generative perplexity (gpt2-large) and entropy.
    python sample.py --ckpt lm1b --out out/lm1b.jsonl --eval
    python sample.py --ckpt owt  --out out/owt.jsonl  --eval [--sde]
Puzzles (sudoku, cd5): solutions to the test problems; --eval adds the accuracy. Without --data_dir the released test
sets are downloaded.
    python sample.py --ckpt sudoku --out out/sudoku.jsonl --eval
    python sample.py --ckpt cd5    --out out/cd5.jsonl    --eval

The default --num_samples / --batch_size / --seed are the evaluation protocol of the paper (lm1b: 1024 samples in
batches of 64; owt: 256 in batches of 32; puzzles: every test problem in batches of 1000). --set overrides sampler
fields, e.g. --set steps=64 (see SamplerConfig).
"""
import argparse
import dataclasses
import json
import os

import torch

from hcdlm.checkpoint import load_sampler_modules, resolve_checkpoint
from hcdlm.configs import SamplerConfig, get
from hcdlm.hub import fetch
from hcdlm.sampler import sample


def sample_text(name, flow, decoder, cfg, args):
    from hcdlm.tasks.text import detokenize, entropy, gen_ppl, scored_text
    ev = get(name).eval
    n = args.num_samples or ev.num_samples
    bs = args.batch_size or ev.batch_size
    ids = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, n, bs):
            ids.append(sample(flow=flow, decoder=decoder, cfg=cfg, num_samples=min(bs, n - s)).cpu())
            print(f"sampled {s + ids[-1].shape[0]}/{n}", flush=True)
    ids = torch.cat(ids)
    texts = [scored_text(task=name, ids=r) for r in ids]
    with open(args.out, "w") as f:
        for r, t in zip(ids, texts):
            row = {"text": detokenize(task=name, ids=r), "ids": r.tolist()}
            if name == "lm1b":
                row["scored_text"] = t           # the LangFlow-format text that gen_ppl scores
            f.write(json.dumps(row) + "\n")
    if not args.eval:
        return None
    torch.cuda.empty_cache()
    return {"num_samples": n,
            "gen_ppl": gen_ppl(texts=texts, scorer_name=ev.scorer, device=args.device, max_length=ev.max_length,
                               count_first_eos=ev.count_first_eos),
            "entropy": entropy(task=name, ids=ids, texts=texts, seq_len=get(name).task.seq_len)}


def solve_puzzles(name, flow, decoder, cfg, args):
    from hcdlm.tasks.puzzles import correct, dataset, render
    ev = get(name).eval
    bs = args.batch_size or ev.batch_size
    res = {}
    with open(args.out, "w") as f:
        for split, fname in ev.splits.items():
            ds = dataset(task=get(name).task, path=os.path.join(args.data_dir, fname))
            n = min(args.num_samples or len(ds), len(ds))
            torch.manual_seed(args.seed)
            hit = 0
            for s in range(0, n, bs):
                quiz, sol = (torch.stack(x) for x in zip(*(ds[i] for i in range(s, min(s + bs, n)))))
                quiz, sol = quiz.to(args.device), sol.to(args.device)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = sample(flow=flow, decoder=decoder, cfg=cfg, quiz=quiz)
                ok = correct(task_name=name, pred=pred, quiz=quiz, solution=sol)
                hit += ok.sum().item()
                for q, p, o in zip(quiz.cpu(), pred.cpu(), ok.tolist()):
                    row = {"split": split, "sample": render(task_name=name, quiz=q, pred=p), "correct": o}
                    f.write(json.dumps(row) + "\n")
                print(f"[{split}] {s + quiz.shape[0]}/{n}  acc {hit / (s + quiz.shape[0]):.4f}", flush=True)
            res[split] = {"num_problems": n, "accuracy": hit / n}
    return res if args.eval else None


def parse_overrides(pairs):
    """["steps=64", "sde_offset=0.1"] -> {"steps": 64, "sde_offset": 0.1}, typed after SamplerConfig."""
    fields = {f.name: f for f in dataclasses.fields(SamplerConfig)}
    out = {}
    for pair in pairs:
        key, _, val = pair.partition("=")
        assert key in fields, f"--set {key}: SamplerConfig has no such field ({', '.join(fields)})"
        out[key] = None if val.lower() == "none" else (int(val) if key == "steps" else float(val))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="released model name or checkpoint directory")
    p.add_argument("--out", required=True, help="jsonl, one sample per line")
    p.add_argument("--data_dir", default=None,
                   help="puzzles: the directory with the test jsonl files (default: the released test sets)")
    p.add_argument("--sde", action="store_true", help="the task's SDE sampler (sde_sampler of its config; OWT) instead of Euler")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="override sampler fields")
    p.add_argument("--num_samples", type=int, default=None, help="text: samples; puzzles: first n problems per split")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval", action="store_true", help="also report the metrics")
    p.add_argument("--no_ema", action="store_true", help="training checkpoints: the raw weights instead of the EMA")
    args = p.parse_args()
    args.device = torch.device("cuda")

    name, flow, decoder = load_sampler_modules(ckpt_dir=resolve_checkpoint(args.ckpt), device=args.device,
                                               use_ema=not args.no_ema)
    dataset_cfg = get(name)
    base = dataset_cfg.sde_sampler if args.sde else dataset_cfg.sampler
    assert base is not None, f"{name} has no SDE sampler"
    overrides = parse_overrides(args.set)
    cfg = dataclasses.replace(base, **overrides)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if dataset_cfg.task.quiz_len:
        args.data_dir = args.data_dir or fetch(kind="test_data", name=name)
        res = solve_puzzles(name=name, flow=flow, decoder=decoder, cfg=cfg, args=args)
    else:
        res = sample_text(name=name, flow=flow, decoder=decoder, cfg=cfg, args=args)
    if res is not None:
        res = {"task": name, "sampler": "sde" if args.sde else "default", "overrides": overrides, "seed": args.seed,
               **res}
        print(json.dumps(res), flush=True)
        with open(os.path.splitext(args.out)[0] + ".metrics.json", "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
