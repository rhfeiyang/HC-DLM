#!/bin/bash
# Sudoku end to end: data -> stage 1 (VAE, 500k steps) -> stage 2 (denoiser, 1M steps) -> release
# checkpoint -> test accuracy. The released model was trained with 2 GPUs for stage 1 (2 x 448) and 1 GPU for
# stage 2 (1 x 1792); with other GPU counts the global batch stays the same.
#   VAE_GPUS=2 DENOISER_GPUS=1 DATA=data RUNS=runs bash scripts/sudoku.sh     (prepare_data.py --task sudoku first)
set -e                                   # stop at the first failing step
cd "$(dirname "$0")/.."                  # run from the repository root
# GPUs per stage and the data / run directories (overridable from the environment)
VAE_GPUS=${VAE_GPUS:-2}; DENOISER_GPUS=${DENOISER_GPUS:-1}; DATA=${DATA:-data}; RUNS=${RUNS:-runs}

# stage 1: train the VAE (encoder + token predictor) on $DATA/sudoku/; checkpoints in $RUNS/sudoku_vae/
torchrun --standalone --nproc_per_node="$VAE_GPUS" train.py --task sudoku --stage vae --data_dir "$DATA" \
    --out_dir "$RUNS/sudoku_vae"

# stage 2: freeze the final VAE and train the denoiser on its latents
torchrun --standalone --nproc_per_node="$DENOISER_GPUS" train.py --task sudoku --stage denoiser --data_dir "$DATA" \
    --out_dir "$RUNS/sudoku_denoiser" --vae_ckpt "$RUNS/sudoku_vae/checkpoint-500000"

# release checkpoint: the final stage-2 checkpoint with its EMA weights, without the optimizer state
python export_checkpoint.py --src "$RUNS/sudoku_denoiser/checkpoint-1000000" --out "$RUNS/release/sudoku"

# evaluation: accuracy on the easy and hard test sets -> sudoku_samples.jsonl and sudoku_samples.metrics.json
python sample.py --ckpt "$RUNS/release/sudoku" --data_dir "$DATA/sudoku" \
    --out "$RUNS/release/sudoku_samples.jsonl" --eval
