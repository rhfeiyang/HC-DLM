"""Turn a stage-2 training checkpoint into a release checkpoint: the EMA weights (when the run kept them) are
written into model.safetensors and the optimizer state is dropped. With decoder_t the stage-1 decoder is dropped
too: decoder_t does every readout and the final decoding.

    python export_checkpoint.py --src runs/owt_denoiser/checkpoint-300000 --out release/owt
"""
import argparse

from hcdlm.checkpoint import load_state, read_config, save_checkpoint
from hcdlm.configs import get
from hcdlm.model import HCDLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cfg = read_config(args.src)
    assert cfg["stage"] == "denoiser", f"{args.src} is a {cfg['stage']} checkpoint"
    dataset_cfg = get(cfg["task"])
    model = HCDLM(task=dataset_cfg.task, arch=dataset_cfg.arch, stage="denoiser")
    model.load_state_dict(load_state(ckpt_dir=args.src, use_ema=True), strict=True)
    exclude = ("decoder.",) if dataset_cfg.arch.decoder_t else ()
    save_checkpoint(ckpt_dir=args.out, model=model, task=cfg["task"], stage="denoiser", step=cfg["step"],
                    exclude=exclude)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
