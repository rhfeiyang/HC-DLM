#!/bin/bash
# OpenWebText end to end: data -> stage 1 (VAE, 80k steps) -> stage 2 (denoiser, 300k steps) -> release checkpoint
# -> eval. The released model was trained with 4 GPUs for stage 1 (4 x 32) and 8 GPUs for stage 2 (8 x 64,
# ~75 GB per GPU); set MICRO to a smaller per-GPU batch on smaller cards (gradient accumulation keeps the global batch).
#   VAE_GPUS=4 DENOISER_GPUS=8 DATA=data RUNS=runs bash scripts/owt.sh
set -e                                   # stop at the first failing step
cd "$(dirname "$0")/.."                  # run from the repository root
# GPUs per stage and the data / run directories (overridable from the environment)
VAE_GPUS=${VAE_GPUS:-4}; DENOISER_GPUS=${DENOISER_GPUS:-8}; DATA=${DATA:-data}; RUNS=${RUNS:-runs}

# data: download and tokenize OpenWebText into $DATA/owt/ (skipped when it is already there)
[ -f "$DATA/owt/meta.json" ] || python prepare_data.py --task owt --out_dir "$DATA"

# stage 1: train the VAE (encoder + token predictor); checkpoints in $RUNS/owt_vae/checkpoint-<step>
torchrun --standalone --nproc_per_node="$VAE_GPUS" train.py --task owt --stage vae --data_dir "$DATA" \
    --out_dir "$RUNS/owt_vae"

# stage 2: freeze the final VAE and train the denoiser and decoder_t on its latents (--micro_batch only if MICRO is set)
torchrun --standalone --nproc_per_node="$DENOISER_GPUS" train.py --task owt --stage denoiser --data_dir "$DATA" \
    --out_dir "$RUNS/owt_denoiser" --vae_ckpt "$RUNS/owt_vae/checkpoint-80000" ${MICRO:+--micro_batch $MICRO}

# release checkpoint: the final stage-2 checkpoint with its EMA weights, without the optimizer state
python export_checkpoint.py --src "$RUNS/owt_denoiser/checkpoint-300000" --out "$RUNS/release/owt"

# evaluation with the default (ODE) sampler: 256 samples, Gen. PPL and entropy
python sample.py --ckpt "$RUNS/release/owt" --out "$RUNS/release/owt_samples.jsonl" --eval
# evaluation with the SDE sampler
python sample.py --ckpt "$RUNS/release/owt" --out "$RUNS/release/owt_sde_samples.jsonl" --eval --sde
