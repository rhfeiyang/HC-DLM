#!/bin/bash
# LM1B end to end: data -> stage 1 (VAE, 80k steps) -> stage 2 (denoiser, 1M steps) -> release checkpoint -> eval.
# The released model was trained with 1 GPU for each stage; with other GPU counts the global batch stays the same.
#   VAE_GPUS=1 DENOISER_GPUS=1 DATA=data RUNS=runs bash scripts/lm1b.sh
set -e                                   # stop at the first failing step
cd "$(dirname "$0")/.."                  # run from the repository root
# GPUs per stage and the data / run directories (overridable from the environment)
VAE_GPUS=${VAE_GPUS:-1}; DENOISER_GPUS=${DENOISER_GPUS:-1}; DATA=${DATA:-data}; RUNS=${RUNS:-runs}

# data: download and tokenize LM1B into $DATA/lm1b/ (skipped when it is already there)
[ -f "$DATA/lm1b/meta.json" ] || python prepare_data.py --task lm1b --out_dir "$DATA"

# stage 1: train the VAE (encoder + token predictor); checkpoints in $RUNS/lm1b_vae/checkpoint-<step>
torchrun --standalone --nproc_per_node="$VAE_GPUS" train.py --task lm1b --stage vae --data_dir "$DATA" \
    --out_dir "$RUNS/lm1b_vae"

# stage 2: freeze the final VAE and train the denoiser and decoder_t on its latents
torchrun --standalone --nproc_per_node="$DENOISER_GPUS" train.py --task lm1b --stage denoiser --data_dir "$DATA" \
    --out_dir "$RUNS/lm1b_denoiser" --vae_ckpt "$RUNS/lm1b_vae/checkpoint-80000"

# release checkpoint: the final stage-2 checkpoint with its EMA weights, without the optimizer state
python export_checkpoint.py --src "$RUNS/lm1b_denoiser/checkpoint-1000000" --out "$RUNS/release/lm1b"

# evaluation: 1,024 samples, Gen. PPL and entropy -> lm1b_samples.jsonl and lm1b_samples.metrics.json
python sample.py --ckpt "$RUNS/release/lm1b" --out "$RUNS/release/lm1b_samples.jsonl" --eval
