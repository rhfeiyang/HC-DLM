"""LM1B: unconditional text, Qwen3-Embedding tokenizer, 128 tokens per sample."""
from .base import (ArchConfig, DatasetConfig, DenoiserTrainConfig, SamplerConfig, TaskConfig, TextEvalConfig,
                   VAETrainConfig)

CONFIG = DatasetConfig(
    task=TaskConfig(name="lm1b", tokenizer="Qwen/Qwen3-Embedding-0.6B", vocab_size=151669, seq_len=128, quiz_len=0,
                    latent_len=128, max_seq_len=256),
    arch=ArchConfig(feature_dim=32, flow_hidden=768, flow_blocks=14, flow_heads=12, decoder_t=True),
    vae_train=VAETrainConfig(global_batch=128, max_steps=80_000, warmup_steps=400, ema_decay=0.0, save_steps=20_000),
    denoiser_train=DenoiserTrainConfig(global_batch=256, max_steps=1_000_000, warmup_steps=5_000, ema_decay=0.9999,
                                       scaffold_drop=0.2, save_steps=20_000, latent_std=1.0,
                                       t_logit_normal_loc=None),
    # set to the entropy of real text (~4.30)
    sampler=SamplerConfig(steps=128, scaffold_t_max=0.8, cfg_scale=2.0, readout_temp=0.5, freq_share=0.5),
    eval=TextEvalConfig(num_samples=1024, batch_size=64, max_length=128, count_first_eos=True),
)
