"""The configuration schema. Every dataset fills one DatasetConfig in its own module of this package."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskConfig:
    name: str
    tokenizer: str | None     # HF tokenizer of the token stream (None: the puzzle tasks' own small vocabularies)
    vocab_size: int
    seq_len: int              # tokens per sample (the solution for the puzzle tasks)
    quiz_len: int             # conditioning tokens before the solution (0: unconditional)
    latent_len: int           # latent positions per sample
    max_seq_len: int          # decoder position table ([quiz | latents | output tokens])


@dataclass(frozen=True)
class ArchConfig:
    feature_dim: int          # latent channels per position
    flow_hidden: int
    flow_blocks: int
    flow_heads: int
    decoder_t: bool           # stage 2 also trains decoder_t
    flow_shared: bool = False  # one adaLN projection and one attention projection shared by all denoiser blocks
    enc_ln: bool = True       # LayerNorm (no affine) on the encoder mean
    flow_cond: int = 128
    # encoder: latent queries that cross-attend to the token embeddings
    enc_hidden: int = 256
    enc_blocks: int = 8
    enc_heads: int = 8
    # decoder and decoder_t: self-attention over [quiz | latents | output queries]
    dec_hidden: int = 256
    dec_blocks: int = 2
    dec_heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.1


@dataclass(frozen=True)
class VAETrainConfig:
    """Stage 1: encoder + decoder, no denoiser."""
    global_batch: int
    max_steps: int
    warmup_steps: int
    ema_decay: float          # 0 = no EMA; stage 2 starts from the EMA weights when there are any
    save_steps: int
    augment: bool = False     # Sudoku symmetries on every training example
    lr: float = 3e-4
    kl_weight: float = 1e-4
    bert_weight: float = 0.2  # masked-token reconstruction through the encoder
    bert_mask_ratio: float = 0.15


@dataclass(frozen=True)
class DenoiserTrainConfig:
    """Stage 2: frozen encoder/decoder; trains the denoiser (and decoder_t)."""
    global_batch: int
    max_steps: int
    warmup_steps: int
    ema_decay: float
    scaffold_drop: float      # share of rows whose scaffold is replaced by the null scaffold (for CFG)
    save_steps: int
    latent_std: float         # the latents are standardized to this per-dim std (and centered) for the denoiser
    t_logit_normal_loc: float | None   # training t ~ sigmoid(N(loc, 1)); None: t ~ U(0, 1)
    augment: bool = False
    lr: float = 3e-4
    flow_weight: float = 0.5
    decoder_t_weight: float = 1.0
    calib_samples: int = 1024     # latent statistics for the per-dim standardization
    surprisal_max_tokens: int | None = None   # train-stream prefix the token frequencies are counted on (None = all)


@dataclass(frozen=True)
class SamplerConfig:
    steps: int
    t_pow: float = 1.0        # time grid linspace(0, 1) ** t_pow (< 1: more steps at high noise)
    scaffold_t_max: float = 1.0   # above this t the denoiser sees the null scaffold instead of k_t
    cfg_scale: float = 1.0    # CFG weight over the scaffold at t <= scaffold_t_max (1 = off)
    readout_temp: float = 0.0  # temperature of the per-step token readout (0 = argmax)
    freq_share: float = 0.0   # share of the re-noised scaffold positions given to the most frequent readouts
    sde_offset: float | None = None   # None: Euler (ODE); else SDE, re-noising z_t before each step


@dataclass(frozen=True)
class TextEvalConfig:
    """Unconditional samples scored by generative perplexity under ``scorer``, and their entropy."""
    num_samples: int
    batch_size: int
    max_length: int           # scorer tokens per sample
    count_first_eos: bool     # a text shorter than max_length also predicts one trailing eos
    scorer: str = "gpt2-large"


@dataclass(frozen=True)
class PuzzleEvalConfig:
    """Accuracy on the test files ``splits`` (split name -> jsonl file in the task's data directory)."""
    splits: dict[str, str]
    batch_size: int


@dataclass(frozen=True)
class DatasetConfig:
    task: TaskConfig
    arch: ArchConfig
    vae_train: VAETrainConfig
    denoiser_train: DenoiserTrainConfig
    sampler: SamplerConfig                    # the default sampler
    eval: TextEvalConfig | PuzzleEvalConfig
    sde_sampler: SamplerConfig | None = None  # sample.py --sde

    def train_config(self, stage: str):
        return self.vae_train if stage == "vae" else self.denoiser_train
