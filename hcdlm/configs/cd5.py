"""Countdown-5: an equation chain (52 ids) conditioned on five numbers and a target (18 ids); one latent position."""
from .base import (ArchConfig, DatasetConfig, DenoiserTrainConfig, PuzzleEvalConfig, SamplerConfig, TaskConfig,
                   VAETrainConfig)

CONFIG = DatasetConfig(
    task=TaskConfig(name="cd5", tokenizer=None, vocab_size=17, seq_len=52, quiz_len=18, latent_len=1, max_seq_len=200),
    arch=ArchConfig(feature_dim=256, flow_hidden=192, flow_blocks=8, flow_heads=8, decoder_t=False, enc_ln=False),
    vae_train=VAETrainConfig(global_batch=896, max_steps=500_000, warmup_steps=2_500, ema_decay=0.999,
                             save_steps=50_000),
    denoiser_train=DenoiserTrainConfig(global_batch=1792, max_steps=1_000_000, warmup_steps=14_000, ema_decay=0.999,
                                       scaffold_drop=0.0, save_steps=50_000, latent_std=0.3, t_logit_normal_loc=1.0),
    sampler=SamplerConfig(steps=50, t_pow=0.75, scaffold_t_max=0.95, cfg_scale=1.25, readout_temp=0.5),
    # accuracy: a valid equation chain reaching the target
    eval=PuzzleEvalConfig(splits={"test": "cd5_test.jsonl"}, batch_size=1000),
)
