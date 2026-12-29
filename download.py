"""Download and unpack released checkpoints and test sets from the Hugging Face Hub.

    python download.py --checkpoints lm1b sudoku --test_data sudoku cd5 --dest .   # ./checkpoints, ./data

Without --dest the files go to the caches that sample.py reads (checkpoints: the Hugging Face cache; data:
~/.cache/hcdlm, or $HCDLM_CACHE). sample.py also downloads what it needs by itself. The Sudoku training set
(--train_data sudoku) is what prepare_data.py --task sudoku downloads.
"""
import argparse

from hcdlm.hub import CHECKPOINTS, TEST_DATA, TRAIN_DATA, fetch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="+", default=[], choices=CHECKPOINTS, help="released checkpoints")
    p.add_argument("--test_data", nargs="+", default=[], choices=TEST_DATA, help="released puzzle test sets")
    p.add_argument("--train_data", nargs="+", default=[], choices=TRAIN_DATA, help="released puzzle training sets")
    p.add_argument("--dest", default=None, help="target directory (default: the sample.py cache)")
    args = p.parse_args()
    for name in args.checkpoints:
        print(fetch(kind="checkpoint", name=name, dest=args.dest))
    for name in args.test_data:
        print(fetch(kind="test_data", name=name, dest=args.dest))
    for name in args.train_data:
        print(fetch(kind="train_data", name=name, dest=args.dest))


if __name__ == "__main__":
    main()
