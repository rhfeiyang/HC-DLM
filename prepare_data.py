"""Prepare the training / evaluation data in <out_dir>/<task>/ (sources: docs/training.md).

    python prepare_data.py --task lm1b --out_dir data      # dvruette/lm1b, Qwen3-Embedding tokenizer
    python prepare_data.py --task owt  --out_dir data      # Skylion007/openwebtext, GPT-2 tokenizer
    python prepare_data.py --task sudoku --out_dir data    # train and test sets of this release (Hugging Face Hub)
    python prepare_data.py --task cd5 --out_dir data --cd5_dir <diffusion-vs-ar data dir>

Text: flat int32 token streams (meta.json, <split>.bin). lm1b puts ``<|endoftext|>`` before every sentence. owt puts
it after every document, keeps the last 100k documents as "valid", and stores the token offsets of its packing groups
(1000 documents each) in <split>.groups.npy.
Puzzles: Sudoku is downloaded from this release; the hand-downloaded Countdown files are copied.
"""
import argparse
import json
import os
import time

import numpy as np

DTYPE = np.int32
OWT_N_DOCS = 8_013_769
OWT_N_VALID = 100_000
PRESETS = {
    "lm1b": dict(dataset="dvruette/lm1b", tokenizer="Qwen/Qwen3-Embedding-0.6B", splits=("train", "test"),
                 sep_position="prepend", block_bos_eos=False),
    "owt": dict(dataset="Skylion007/openwebtext", tokenizer="gpt2", splits=("valid", "train"),
                sep_position="append", block_bos_eos=True, group_shards=16, group_rows=1000),
}
SEP = "<|endoftext|>"


def load_split(task, split, num_proc):
    from datasets import load_dataset
    name = PRESETS[task]["dataset"]
    if task == "lm1b":
        return load_dataset(name, split=split, num_proc=num_proc)
    full = load_dataset(name, split="train", num_proc=num_proc)
    assert len(full) == OWT_N_DOCS, f"{name} has {len(full):,} documents, expected {OWT_N_DOCS:,}"
    return full if split == "train" else full.select(range(len(full) - OWT_N_VALID, len(full)))


def tokenize(ds, tokenizer, sep_id, sep_position, num_proc):
    tokenizer.model_max_length = 10_000_000

    def fn(batch):
        ids = tokenizer(batch["text"], truncation=False, padding=False, add_special_tokens=False)["input_ids"]
        ids = [[sep_id] + x for x in ids] if sep_position == "prepend" else [x + [sep_id] for x in ids]
        return {"input_ids": ids}

    return ds.map(fn, batched=True, batch_size=1000, num_proc=num_proc, remove_columns=["text"], desc="tokenize")


def group_row_bounds(n_rows: int, n_shards: int, group_rows: int) -> np.ndarray:
    """Start rows of the batches of HF ``map(batched=True, batch_size=group_rows, num_proc=n_shards)``, plus n_rows."""
    n_shards = min(n_shards, n_rows)
    div, mod = divmod(n_rows, n_shards)
    starts = []
    for i in range(n_shards):
        a = div * i + min(i, mod)
        starts.extend(range(a, a + div + (1 if i < mod else 0), group_rows))
    return np.asarray(starts + [n_rows], dtype=np.int64)


def write_stream(ds, path, flush_tokens=16 * 1024 * 1024):
    """All rows into one flat int32 file. Returns (n_tokens, n_rows, row offsets [n_rows + 1])."""
    buf, buf_len, total, lens = [], 0, 0, []
    t0 = time.time()
    with open(path + ".tmp", "wb") as f:
        for row in ds:
            buf.append(np.asarray(row["input_ids"], dtype=DTYPE))
            lens.append(len(row["input_ids"]))
            buf_len += lens[-1]
            if buf_len >= flush_tokens:
                np.concatenate(buf).tofile(f)
                total += buf_len
                buf, buf_len = [], 0
                print(f"  {total / 1e6:.0f}M tokens ({total / (time.time() - t0) / 1e6:.2f}M tok/s)", flush=True)
        if buf:
            np.concatenate(buf).tofile(f)
            total += buf_len
    os.replace(path + ".tmp", path)
    offsets = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    return total, len(lens), offsets


def prepare_sudoku(args, root):
    from hcdlm.hub import unpack
    for kind in ("train_data", "test_data"):
        unpack(kind=kind, name="sudoku", root=os.path.dirname(root))


def prepare_cd5(args, root):
    import shutil
    for split in ("train", "test"):
        shutil.copyfile(os.path.join(args.cd5_dir, f"cd5_{split}.jsonl"), os.path.join(root, f"cd5_{split}.jsonl"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=sorted(PRESETS) + ["sudoku", "cd5"])
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_proc", type=int, default=min(64, os.cpu_count() or 8))
    p.add_argument("--cd5_dir", help="cd5: the directory with cd5_train.jsonl / cd5_test.jsonl")
    args = p.parse_args()
    if args.task in ("sudoku", "cd5"):
        root = os.path.join(args.out_dir, args.task)
        os.makedirs(root, exist_ok=True)
        return prepare_sudoku(args=args, root=root) if args.task == "sudoku" else prepare_cd5(args=args, root=root)
    from transformers import AutoTokenizer

    pre = PRESETS[args.task]
    tok = AutoTokenizer.from_pretrained(pre["tokenizer"])
    sep_id = tok.convert_tokens_to_ids(SEP)
    root = os.path.join(args.out_dir, args.task)
    os.makedirs(root, exist_ok=True)
    meta = {"dataset": pre["dataset"], "tokenizer": pre["tokenizer"], "vocab_size": len(tok), "sep_id": sep_id,
            "sep_position": pre["sep_position"], "block_bos_eos": pre["block_bos_eos"], "n_tokens": {}}
    if pre["block_bos_eos"]:
        meta.update(bos_id=tok.bos_token_id, group_shards=pre["group_shards"], group_rows=pre["group_rows"])
    for split in pre["splits"]:
        print(f"[{split}] loading + tokenizing", flush=True)
        ds = tokenize(ds=load_split(task=args.task, split=split, num_proc=args.num_proc), tokenizer=tok, sep_id=sep_id,
                      sep_position=pre["sep_position"], num_proc=args.num_proc)
        total, rows, offsets = write_stream(ds=ds, path=os.path.join(root, f"{split}.bin"))
        if pre["block_bos_eos"]:
            bounds = group_row_bounds(n_rows=rows, n_shards=pre["group_shards"], group_rows=pre["group_rows"])
            np.save(os.path.join(root, f"{split}.groups.npy"), offsets[bounds])
            if split == "train":       # training documents (all but the valid tail), packed on their own
                bounds = group_row_bounds(n_rows=rows - OWT_N_VALID, n_shards=pre["group_shards"],
                                          group_rows=pre["group_rows"])
                np.save(os.path.join(root, "train_split.groups.npy"), offsets[bounds])
        meta["n_tokens"][split] = total
        print(f"[{split}] {total:,} tokens from {rows:,} rows", flush=True)
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
