"""OpenWebText: unconditional text, GPT-2 tokenizer, 1024 tokens per sample."""
from .base import (ArchConfig, DatasetConfig, DenoiserTrainConfig, SamplerConfig, TaskConfig, TextEvalConfig,
                   VAETrainConfig)

CONFIG = DatasetConfig(
    task=TaskConfig(name="owt", tokenizer="gpt2", vocab_size=50257, seq_len=1024, quiz_len=0, latent_len=1024,
                    max_seq_len=2048),
    arch=ArchConfig(feature_dim=32, flow_hidden=768, flow_blocks=14, flow_heads=12, decoder_t=True),
    vae_train=VAETrainConfig(global_batch=128, max_steps=80_000, warmup_steps=400, ema_decay=0.999,
                             save_steps=20_000),
    denoiser_train=DenoiserTrainConfig(global_batch=512, max_steps=300_000, warmup_steps=2_500, ema_decay=0.9999,
                                       scaffold_drop=0.5, save_steps=10_000, latent_std=1.0,
                                       t_logit_normal_loc=None, surprisal_max_tokens=300_000_000),
    # both samplers give an entropy near that of real text (~5.44)
    sampler=SamplerConfig(steps=256, t_pow=0.5, scaffold_t_max=0.7, cfg_scale=4.0, freq_share=0.5),
    sde_sampler=SamplerConfig(steps=256, t_pow=0.5, scaffold_t_max=0.725, cfg_scale=4.0, readout_temp=0.6,
                              freq_share=0.5, sde_offset=0.1),
    eval=TextEvalConfig(num_samples=256, batch_size=32, max_length=1024, count_first_eos=False),
)
