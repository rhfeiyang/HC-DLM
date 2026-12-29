"""The released files on the Hugging Face Hub (HF_REPO):

    checkpoints/{lm1b,owt,sudoku,cd5}/{config.json, model.safetensors}
    data/sudoku_train.tar.gz           -> sudoku/sudoku-train.jsonl
    data/{sudoku,cd5}_test.tar.gz      -> sudoku/{sudoku-test, sudoku-hard-test}.jsonl, cd5/cd5_test.jsonl

``fetch`` downloads one checkpoint folder, or downloads and unpacks one data archive, on first use. Without ``dest``,
checkpoints stay in the Hugging Face cache and data is unpacked into CACHE.
"""
import os
import tarfile

HF_REPO = "rhfeiyang/HC-DLM"
CACHE = os.environ.get("HCDLM_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "hcdlm"))
CHECKPOINTS = ("lm1b", "owt", "sudoku", "cd5")
TEST_DATA = ("sudoku", "cd5")
TRAIN_DATA = ("sudoku",)


def fetch(kind: str, name: str, dest: str | None = None) -> str:
    """Local directory of the released checkpoint ("checkpoint"), test set ("test_data") or training set
    ("train_data") ``name``. Data is unpacked into <dest or CACHE>/data/<name>/."""
    import huggingface_hub
    if kind == "checkpoint":
        assert name in CHECKPOINTS, f"no released checkpoint {name!r} ({', '.join(CHECKPOINTS)})"
        root = huggingface_hub.snapshot_download(HF_REPO, allow_patterns=[f"checkpoints/{name}/*"], local_dir=dest)
        return os.path.join(root, "checkpoints", name)
    return unpack(kind=kind, name=name, root=os.path.join(dest or CACHE, "data"))


def unpack(kind: str, name: str, root: str) -> str:
    """Download the data archive of ``name`` and unpack it into <root>/<name>/, once."""
    import huggingface_hub
    names = {"test_data": TEST_DATA, "train_data": TRAIN_DATA}
    assert name in names.get(kind, ()), f"no released {kind} {name!r}"
    split = kind.split("_")[0]
    out = os.path.join(root, name)
    done = os.path.join(out, f".{split}.complete")
    if not os.path.isfile(done):
        archive = huggingface_hub.hf_hub_download(HF_REPO, f"data/{name}_{split}.tar.gz")
        os.makedirs(root, exist_ok=True)
        with tarfile.open(archive) as tar:
            _extract(tar=tar, root=root)
        open(done, "w").close()
    return out


def _extract(tar, root):
    """extractall with the "data" filter; Python < 3.10.12 has no filters, so the members are checked by hand."""
    try:
        tar.extractall(root, filter="data")
    except TypeError:
        for m in tar.getmembers():
            assert (m.isfile() or m.isdir()) and not os.path.isabs(m.name) and ".." not in m.name.split("/"), \
                f"unexpected archive member {m.name!r}"
        tar.extractall(root)
