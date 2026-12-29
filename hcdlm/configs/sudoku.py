"""Sudoku: the 81 cells of the solution conditioned on the 81 cells of the quiz; one latent position."""
from .base import (ArchConfig, DatasetConfig, DenoiserTrainConfig, PuzzleEvalConfig, SamplerConfig, TaskConfig,
                   VAETrainConfig)

CONFIG = DatasetConfig(
    task=TaskConfig(name="sudoku", tokenizer=None, vocab_size=10, seq_len=81, quiz_len=81, latent_len=1,
                    max_seq_len=200),
    arch=ArchConfig(feature_dim=256, flow_hidden=256, flow_blocks=8, flow_heads=8, decoder_t=False,
                    flow_shared=True),
    vae_train=VAETrainConfig(global_batch=896, max_steps=500_000, warmup_steps=2_500, ema_decay=0.999,
                             save_steps=50_000, augment=True),
    denoiser_train=DenoiserTrainConfig(global_batch=1792, max_steps=1_000_000, warmup_steps=50_300, ema_decay=0.999,
                                       scaffold_drop=0.0, save_steps=50_000, latent_std=0.1,
                                       t_logit_normal_loc=None, augment=True),
    sampler=SamplerConfig(steps=50, t_pow=0.5),
    # accuracy: every cell right
    eval=PuzzleEvalConfig(splits={"easy": "sudoku-test.jsonl", "hard": "sudoku-hard-test.jsonl"}, batch_size=1000),
)
