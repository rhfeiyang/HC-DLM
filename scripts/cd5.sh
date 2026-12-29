#!/bin/bash
# Countdown-5 end to end: data -> stage 1 (VAE, 500k steps) -> stage 2 (denoiser, 1M steps) -> release
# checkpoint -> test accuracy. The released model was trained with 2 GPUs for stage 1 (2 x 448) and 2 GPUs for
# stage 2 (2 x 896); with other GPU counts the global batch stays the same.
#   VAE_GPUS=2 DENOISER_GPUS=2 DATA=data RUNS=runs bash scripts/cd5.sh     (prepare_data.py --task cd5 first)
set -e                                   # stop at the first failing step
cd "$(dirname "$0")/.."                  # run from the repository root
# GPUs per stage and the data / run directories (overridable from the environment)
VAE_GPUS=${VAE_GPUS:-2}; DENOISER_GPUS=${DENOISER_GPUS:-2}; DATA=${DATA:-data}; RUNS=${RUNS:-runs}

# stage 1: train the VAE (encoder + token predictor) on $DATA/cd5/; checkpoints in $RUNS/cd5_vae/
torchrun --standalone --nproc_per_node="$VAE_GPUS" train.py --task cd5 --stage vae --data_dir "$DATA" \
    --out_dir "$RUNS/cd5_vae"

# stage 2: freeze the final VAE and train the denoiser on its latents
torchrun --standalone --nproc_per_node="$DENOISER_GPUS" train.py --task cd5 --stage denoiser --data_dir "$DATA" \
    --out_dir "$RUNS/cd5_denoiser" --vae_ckpt "$RUNS/cd5_vae/checkpoint-500000"

# release checkpoint: the final stage-2 checkpoint with its EMA weights, without the optimizer state
python export_checkpoint.py --src "$RUNS/cd5_denoiser/checkpoint-1000000" --out "$RUNS/release/cd5"

# evaluation: accuracy on the test set -> cd5_samples.jsonl and cd5_samples.metrics.json
python sample.py --ckpt "$RUNS/release/cd5" --data_dir "$DATA/cd5" --out "$RUNS/release/cd5_samples.jsonl" --eval
