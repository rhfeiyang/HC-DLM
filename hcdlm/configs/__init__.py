"""Hyperparameters of the four released models, one module per dataset: lm1b.py and owt.py (unconditional text),
sudoku.py and cd5.py (a solution conditioned on a quiz). Each defines ``CONFIG``, a DatasetConfig (base.py) with the
task, architecture, both training stages, samplers and evaluation.

Every hyperparameter is set there. To run a variant, edit or add a dataset module (training) or override sampler
fields on the command line (``sample.py --set steps=64``). To add a dataset, add its module and list it in CONFIGS.

Code names for the paper's terms:
    z, z_t          latent x_0, x_t
    k_t             token scaffold k_t
    flow            continuous denoiser d_phi(x_t, k_t, t)
    decoder         token predictor p_theta(k_0 | x_0) of stage 1
    decoder_t       the token predictor further trained in stage 2 on the denoiser's prediction, with t as input
    null scaffold   the uninformative scaffold (uniform random ids)
"""
from . import cd5, lm1b, owt, sudoku
from .base import (ArchConfig, DatasetConfig, DenoiserTrainConfig, PuzzleEvalConfig, SamplerConfig, TaskConfig,
                   TextEvalConfig, VAETrainConfig)

CONFIGS: dict[str, DatasetConfig] = {m.CONFIG.task.name: m.CONFIG for m in (lm1b, owt, sudoku, cd5)}


def get(name: str) -> DatasetConfig:
    assert name in CONFIGS, f"no dataset config {name!r} ({', '.join(CONFIGS)})"
    return CONFIGS[name]
