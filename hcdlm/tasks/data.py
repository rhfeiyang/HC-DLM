"""Training / evaluation data written by prepare_data.py.

Text tasks: packed token streams cut into fixed-length training blocks (items: token tensors [L]).

lm1b: Qwen3-Embedding ids, ``<|endoftext|>`` before every sentence, contiguous blocks of 128 tokens.
owt:  GPT-2 ids, ``<|endoftext|>`` after every document, blocks ``<|endoftext|> ... <|endoftext|>`` of 1024 packed
      within groups of 1000 documents (group tails dropped). "train" = all but the last 100k documents,
      "valid" = the last 100k documents.
Puzzle tasks (items: (quiz, solution) tensors): sudoku/{sudoku-train, sudoku-test, sudoku-hard-test}.jsonl
(training on sudoku-train with random symmetries), cd5/{cd5_train, cd5_test}.jsonl.
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

DTYPE = np.int32


class PackedTextDataset(Dataset):
    def __init__(self, root: str, split: str, seq_len: int, max_tokens: int | None = None, groups: str | None = None):
        with open(os.path.join(root, "meta.json")) as f:
            meta = json.load(f)
        self.path = os.path.join(root, f"{split}.bin")
        self.wrap_ids = (meta["bos_id"], meta["sep_id"]) if meta.get("block_bos_eos") else None
        self.inner_len = seq_len - 2 if self.wrap_ids else seq_len
        n_total = os.path.getsize(self.path) // np.dtype(DTYPE).itemsize
        avail = n_total if max_tokens is None else min(max_tokens, n_total)
        self.avail = avail
        if meta.get("group_rows"):
            bounds = np.load(os.path.join(root, f"{groups or split}.groups.npy"))
            per_group = np.diff(bounds) // self.inner_len
            k = np.arange(per_group.sum()) - np.repeat(np.cumsum(per_group) - per_group, per_group)
            starts = np.repeat(bounds[:-1], per_group) + k * self.inner_len
            self.starts = starts[starts + self.inner_len <= avail]
            self.n_blocks = len(self.starts)
        else:
            self.starts = None
            self.n_blocks = avail // self.inner_len
        self._mm = None

    def _memmap(self):
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=DTYPE, mode="r")
        return self._mm

    def __getstate__(self):
        return {**self.__dict__, "_mm": None}

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, idx):
        s = self.starts[idx] if self.starts is not None else idx * self.inner_len
        ids = self._memmap()[s:s + self.inner_len].astype(np.int64)
        if self.wrap_ids:
            ids = np.concatenate([[self.wrap_ids[0]], ids, [self.wrap_ids[1]]])
        return torch.from_numpy(ids)

    def token_counts(self, vocab_size: int) -> torch.Tensor:
        """Occurrences of every id: in the whole stream prefix for contiguous data, over the blocks (wrapper tokens
        included) for grouped data."""
        mm = self._memmap()
        if self.starts is None:
            counts = np.bincount(mm[:self.avail], minlength=vocab_size)
        else:
            counts = np.zeros(vocab_size, dtype=np.int64)
            breaks = np.flatnonzero(np.diff(self.starts) != self.inner_len) + 1
            for run in np.split(self.starts, breaks):
                counts += np.bincount(mm[run[0]:run[-1] + self.inner_len], minlength=vocab_size)
        if self.wrap_ids:
            for i in self.wrap_ids:
                counts[i] += self.n_blocks
        assert counts.shape[0] == vocab_size, f"token ids beyond vocab_size={vocab_size}"
        return torch.from_numpy(counts.astype(np.int64))


def data_root(data_dir: str, task: str) -> str:
    return os.path.join(data_dir, task)


PUZZLE_TRAIN = {"sudoku": "sudoku-train.jsonl", "cd5": "cd5_train.jsonl"}


def train_dataset(data_dir: str, task, augment: bool = False):
    root = data_root(data_dir=data_dir, task=task.name)
    if task.quiz_len:
        from .puzzles import dataset
        return dataset(task=task, path=os.path.join(root, PUZZLE_TRAIN[task.name]), augment=augment)
    if task.name == "owt":
        with open(os.path.join(root, "meta.json")) as f:
            n = json.load(f)["n_tokens"]
        return PackedTextDataset(root=root, split="train", seq_len=task.seq_len, max_tokens=n["train"] - n["valid"],
                                 groups="train_split")
    return PackedTextDataset(root=root, split="train", seq_len=task.seq_len)


def eval_dataset(data_dir: str, task, split: str | None = None):
    """Held-out data: the text tasks' valid/test stream, or a puzzle test file (the eval.splits[split] of the
    task's config, default the first)."""
    root = data_root(data_dir=data_dir, task=task.name)
    if task.quiz_len:
        from ..configs import get
        from .puzzles import dataset
        splits = get(task.name).eval.splits
        return dataset(task=task, path=os.path.join(root, splits[split or next(iter(splits))]))
    return PackedTextDataset(root=root, split="valid" if task.name == "owt" else "test", seq_len=task.seq_len)


def token_surprisal(data_dir: str, task, max_tokens: int | None) -> torch.Tensor:
    """-log p(v), add-one smoothed, counted on the first ``max_tokens`` train-stream tokens (all if None)."""
    ds = PackedTextDataset(root=data_root(data_dir=data_dir, task=task.name), split="train", seq_len=task.seq_len,
                           max_tokens=max_tokens)
    counts = ds.token_counts(task.vocab_size).double()
    p = (counts + 1) / (counts.sum() + task.vocab_size)
    return (-p.log()).float()
