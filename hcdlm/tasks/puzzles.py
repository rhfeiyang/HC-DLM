"""Sudoku and Countdown-5: tokenization, training-time augmentation, datasets and accuracy.

Sudoku: quiz and solution are the 81 cells (row-major), ids 0-9 with 0 = blank (quiz only).
Countdown-5: quiz "n1,...,n5=target" (18 ids), solution "a op b=c,...," (52 ids); ids 0-9 digits,
10-15 "+ - * / = ,", 16 = padding (right-padded).
Files are the jsonl files written by prepare_data.py: {"quizzes", "solutions"} (Sudoku), {"input", "output"}
(Countdown, input "n1,...,n5,target").
"""
import json
import re

import numpy as np
import torch
from torch.utils.data import Dataset

# ------------------------------------------------------------------ Sudoku


def load_sudoku(path: str):
    """(quiz, solution) uint8 tensors [N, 81]."""
    quizzes, solutions = [], []
    with open(path) as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                quizzes.append(np.frombuffer(item["quizzes"].encode("ascii"), dtype=np.uint8))
                solutions.append(np.frombuffer(item["solutions"].encode("ascii"), dtype=np.uint8))
    zero = ord("0")
    return torch.from_numpy(np.stack(quizzes) - zero), torch.from_numpy(np.stack(solutions) - zero)


def augment_sudoku(quiz, solution):
    """A random validity-preserving symmetry of both boards ([81] long): digit relabelling, band / stack and
    within-band row / column permutations, and a transpose with probability 1/2."""
    q, s = quiz.view(9, 9), solution.view(9, 9)
    lut = torch.empty(10, dtype=quiz.dtype)
    lut[0] = 0
    lut[1:] = torch.randperm(9) + 1
    q, s = lut[q], lut[s]
    row_idx = torch.cat([torch.randperm(3) + 3 * b for b in torch.randperm(3)])
    col_idx = torch.cat([torch.randperm(3) + 3 * b for b in torch.randperm(3)])
    q, s = q[row_idx][:, col_idx], s[row_idx][:, col_idx]
    if torch.rand(()) < 0.5:
        q, s = q.t(), s.t()
    return q.reshape(81), s.reshape(81)


class SudokuDataset(Dataset):
    def __init__(self, path: str, augment: bool = False):
        self.quizzes, self.solutions = load_sudoku(path)
        self.augment = augment

    def __len__(self):
        return self.quizzes.shape[0]

    def __getitem__(self, idx):
        quiz, solution = self.quizzes[idx].long(), self.solutions[idx].long()
        if self.augment:
            quiz, solution = augment_sudoku(quiz=quiz, solution=solution)
        return quiz, solution


# ------------------------------------------------------------------ Countdown

OP_TO_ID = {"+": 10, "-": 11, "*": 12, "/": 13, "=": 14, ",": 15}
ID_TO_OP = {v: k for k, v in OP_TO_ID.items()}
PAD_ID = 16


def cd_encode(s: str) -> list[int]:
    return [ord(ch) - ord("0") if "0" <= ch <= "9" else OP_TO_ID[ch] for ch in s]


def cd_decode(ids) -> str:
    ids = ids.tolist() if torch.is_tensor(ids) else ids
    return "".join(chr(ord("0") + i) if 0 <= i < 10 else ID_TO_OP.get(i, "?") for i in ids if i != PAD_ID)


_LHS_OK = re.compile(r"^-?\d+(?:[+\-*/]-?\d+)+$")


def cd_correct(pred: str, target: int) -> bool:
    """A comma-separated chain of true equations "lhs=rhs" (lhs: integers and + - * /) whose last rhs is the
    target."""
    if not pred:
        return False
    parts = pred.split(",")
    for p in parts:
        if "=" not in p:
            return False
        lhs, _, rhs = p.partition("=")
        if not _LHS_OK.match(lhs):
            return False
        try:
            if eval(lhs, {"__builtins__": {}}, {}) != int(rhs):
                return False
        except (ValueError, ZeroDivisionError, SyntaxError, NameError, TypeError):
            return False
    try:
        return int(parts[-1].split("=", 1)[1]) == target
    except (ValueError, IndexError):
        return False


class CountdownDataset(Dataset):
    """Problems whose quiz or solution does not fit (quiz_len, seq_len) are skipped."""

    def __init__(self, path: str, quiz_len: int, sol_len: int):
        self.examples = []
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                k = item["input"].rfind(",")
                quiz = cd_encode(item["input"][:k] + "=" + item["input"][k + 1:])
                sol = cd_encode(item["output"])
                if len(quiz) <= quiz_len and len(sol) <= sol_len:
                    self.examples.append((quiz + [PAD_ID] * (quiz_len - len(quiz)),
                                          sol + [PAD_ID] * (sol_len - len(sol))))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        quiz, sol = self.examples[idx]
        return torch.tensor(quiz, dtype=torch.long), torch.tensor(sol, dtype=torch.long)


# ------------------------------------------------------------------ shared


def dataset(task, path: str, augment: bool = False) -> Dataset:
    if task.name == "sudoku":
        return SudokuDataset(path=path, augment=augment)
    assert not augment
    return CountdownDataset(path=path, quiz_len=task.quiz_len, sol_len=task.seq_len)


def correct(task_name: str, pred, quiz, solution):
    """Bool [B]: Sudoku board fully right; Countdown chain valid and reaching the quiz's target."""
    if task_name == "sudoku":
        return (pred == solution).all(-1)
    out = []
    for p, q in zip(pred.cpu(), quiz.cpu()):
        out.append(cd_correct(pred=cd_decode(p), target=int(cd_decode(q).rsplit("=", 1)[-1])))
    return torch.tensor(out)


def render(task_name: str, quiz, pred) -> str:
    if task_name == "sudoku":
        return "".join(map(str, quiz.tolist())) + " -> " + "".join(map(str, pred.tolist()))
    return cd_decode(quiz) + " -> " + cd_decode(pred)
