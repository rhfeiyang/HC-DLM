<h1 align="center">Hierarchical Continuous Diffusion Language Models</h1>

<p align="center">
  <img alt="ICLR 2027" src="https://img.shields.io/badge/ICLR-2027-4b44ce">
  <a href="https://hc-dlm.github.io/"><img alt="Project page" src="https://img.shields.io/badge/%F0%9F%8C%90%20Project-Page-1f4a8a"></a>
  <a href="https://arxiv.org/abs/2610.02193"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2610.02193-b31b1b"></a>
  <a href="https://huggingface.co/papers/2610.02193"><img alt="Hugging Face Paper" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-ffd21e"></a>
  <a href="https://huggingface.co/rhfeiyang/HC-DLM"><img alt="Hugging Face Artifacts" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Artifacts-ffd21e"></a>
</p>

<p align="center">
  <a href="https://rhfeiyang.top/">Hui Ren</a><sup>1</sup>,
  <a href="https://prime-ppzi.github.io/">Zihan Li</a><sup>1</sup>,
  <a href="https://ruachang.github.io/">Chang Liu</a><sup>1</sup>,
  <a href="https://harryliew.github.io/">Huidong Liu</a><sup>2</sup>,
  <a href="https://www.alexander-schwing.de/">Alexander Schwing</a><sup>1</sup><br>
  <sup>1</sup>University of Illinois Urbana-Champaign    <sup>2</sup>Amazon.com, Inc.
</p>

<p align="center"><i><b>HC-DLM</b> augments continuous diffusion language models with discrete token guidance:<br>a shared latent plans every token jointly, while tokens read out at each step keep it anchored to valid text.</i></p>

<p align="center">
  <a href="https://hc-dlm.github.io/"><img src="assets/demo.gif" alt="One simulated HC-DLM generation of a sentence. Sampling starts from a noisy latent x_T and random tokens k_T. Together they give the less noisy latent x_{T-1}, which is read out to tokens k_{T-1} and gives x_{T-2}. The draft k_{T-2} reads “Fly to Los York”, mixing two cities. After further steps the clean latent x_0 is read out to the consistent final sequence “Fly to New York”." width="860"></a>
</p>
<p align="center"><sub>Tokens are read out of the noisy latent at every step and guide its next update. Interactive version on the <a href="https://hc-dlm.github.io/">project page</a>.</sub></p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#checkpoints">Checkpoints</a> ·
  <a href="#sampling">Sampling</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#training">Training</a> ·
  <a href="#code-map">Code map</a> ·
  <a href="#building-on-hc-dlm">Building on HC-DLM</a> ·
  <a href="#citation">Citation</a>
</p>

## 📰 News

- **[2026.12]** Code, checkpoints and data are released.
- **[2026.12]** 🎉 HC-DLM is accepted to **ICLR 2027**!

<a id="overview"></a>

## 💡 Overview

- **Discrete diffusion** samples the tokens decoded together **independently**.
- **Continuous diffusion** shares one latent across all tokens, but ties it to tokens **only at the end**.

**HC-DLM** is a continuous diffusion model augmented with discrete tokens: at every step, tokens are read out of the
latent and fed back to guide the next latent update.

<p align="center">
  <img src="assets/comparison.png" alt="One denoising step in four diffusion language model families. (a) Discrete diffusion: tokens k_t go to k_{t-1} through a learned predictor, with no latent. (b) Continuous diffusion: the latent x_t goes to x_{t-1}; tokens are decoded only at t = 0. (c) Augmented discrete diffusion: a discrete chain and a continuous chain run side by side, and one network predicts both. (d) HC-DLM: the tokens have no transition of their own; they are read out of x_t and condition the latent update p_phi(x_{t-1} | x_t, k_t)." width="860">
</p>
<p align="center"><sub>One denoising step in each family. Augmented discrete diffusion (e.g. CADD, CCDD) keeps a token chain of its own. HC-DLM reads the tokens out of the latent.</sub></p>

$$
p_{\theta,\phi}(k_{0:T},x_{0:T})=p(x_T)\,p_\theta(k_0\mid x_0)\prod_{t=1}^{T}\underbrace{p_\theta(k_t\mid x_t,x_{t+1})}_{\text{read out tokens}}\;\underbrace{p_\phi(x_{t-1}\mid x_t,k_t)}_{\text{token-guided latent denoising}}
$$

<a id="results"></a>

## 📊 Results

- **Sudoku / Countdown** (6M): best hard Sudoku (72.63) and best CD5 at 6M (38.00 vs. CCDD 25.35).
- **LM1B**: Gen. PPL 86.9 without CFG and 73.6 with CFG (LangFlow: 92.3), with half of LangFlow's training sequences.
- **OpenWebText**: lowest Gen. PPL near real-text entropy, with 30% of LangFlow's training steps.

<p align="center">
  <img src="assets/ode_frontier.webp" alt="Gen. PPL against entropy with the ODE sampler, log scale. Left, LM1B at 1M training steps: HC-DLM with and without CFG lies below CCDD-MDiT, CCDD-MMDiT, continuous self-conditioning, latent diffusion and LangFlow. Right, OpenWebText at 300k training steps: near the entropy of real text (5.44), HC-DLM lies below MDLM, Duo, LangFlow, ELF-B and ELF-M." width="860">
</p>
<p align="center"><sub>ODE sampler. At the same entropy, lower Gen. PPL is better.</sub></p>

<a id="installation"></a>

## 🔧 Installation

```bash
git clone https://github.com/rhfeiyang/HC-DLM.git && cd HC-DLM
pip install -r requirements.txt          # Python >= 3.10, CUDA GPU
```

<a id="checkpoints"></a>

## 📦 Checkpoints

Models and puzzle data: [rhfeiyang/HC-DLM](https://huggingface.co/rhfeiyang/HC-DLM).

| Name     | Task                                     | Sampling-time params |
| -------- | ---------------------------------------- | -------------------- |
| `lm1b`   | LM1B, unconditional, 128 tokens          | 110M                 |
| `owt`    | OpenWebText, unconditional, 1,024 tokens | 125M                 |
| `sudoku` | Sudoku                                   | 6M                   |
| `cd5`    | Countdown with 5 numbers                 | 6M                   |

`sample.py` downloads what it needs. To download ahead of time:

```bash
python download.py --checkpoints lm1b owt sudoku cd5 --test_data sudoku cd5 --dest .   # ./checkpoints, ./data
```

<a id="sampling"></a>

## ✨ Sampling

```bash
python sample.py --ckpt lm1b --out out/lm1b.jsonl --num_samples 8        # 8 unconditional LM1B samples
```

Each task has a default sampler ([details](docs/sampling.md)). `--set` overrides it, e.g. `--set steps=64`.

From Python:

```python
import torch
from hcdlm.checkpoint import load_sampler_modules, resolve_checkpoint
from hcdlm.configs import get
from hcdlm.sampler import sample
from hcdlm.tasks.text import detokenize

name, flow, decoder = load_sampler_modules(ckpt_dir=resolve_checkpoint("lm1b"), device="cuda")
with torch.autocast("cuda", dtype=torch.bfloat16):
    ids = sample(flow=flow, decoder=decoder, cfg=get("lm1b").sampler, num_samples=4)
print(detokenize(task="lm1b", ids=ids[0]))
```

<a id="evaluation"></a>

## 📏 Evaluation

`--eval` writes Gen. PPL and entropy (text) or accuracy (puzzles) to `<out>.metrics.json`
([protocols](docs/sampling.md#evaluation-protocols)).

```bash
python sample.py --ckpt lm1b   --out out/lm1b.jsonl     --eval         # ODE sampler, 1,024 samples
python sample.py --ckpt owt    --out out/owt.jsonl      --eval         # ODE sampler, 256 samples
python sample.py --ckpt owt    --out out/owt_sde.jsonl  --eval --sde   # SDE sampler
python sample.py --ckpt sudoku --out out/sudoku.jsonl   --eval         # easy and hard test sets
python sample.py --ckpt cd5    --out out/cd5.jsonl      --eval
```

<a id="training"></a>

## 🏋️ Training

Stage 1, VAE (encoder + token predictor):

```bash
python prepare_data.py --task owt --out_dir data
torchrun --standalone --nproc_per_node=4 train.py --task owt --stage vae \
    --data_dir data --out_dir runs/owt_vae
```

Stage 2, denoiser:

```bash
torchrun --standalone --nproc_per_node=8 train.py --task owt --stage denoiser \
    --data_dir data --out_dir runs/owt_denoiser --vae_ckpt runs/owt_vae/checkpoint-80000
python export_checkpoint.py --src runs/owt_denoiser/checkpoint-300000 --out runs/release/owt
```

Settings: one file per task in [`hcdlm/configs/`](hcdlm/configs). Data sources, batching and checkpoints: [`docs/training.md`](docs/training.md). End-to-end scripts for every
task: [`scripts/`](scripts).

<a id="code-map"></a>

## 🗂️ Code map

```
hcdlm/
  configs/           every hyperparameter, one file per task (lm1b.py, owt.py, sudoku.py, cd5.py):
                     task, architecture, both training stages, samplers, evaluation; the schema in base.py
  sampler.py         the sampler (Algorithm 2): CFG, Euler / SDE step, readout, scaffold re-noising
  checkpoint.py      checkpoint format and loading
  hub.py             download of the released checkpoints and data
  model/
    hcdlm.py         HCDLM: the stage-1 (VAE) and stage-2 (denoiser) losses
    encoder.py       encoder q_psi(x_0 | k_0): latent queries over the token embeddings
    decoder.py       token predictor p_theta(k | x): decoder, decoder_t
    flow.py          continuous denoiser d_phi(x_t, k_t, t): DiT over [quiz | k_t | x_t], and its training loss
    layers.py        shared blocks: RMSNorm, RoPE, timestep embedding, initialization
  tasks/
    data.py          packed text datasets, corpus token surprisal
    text.py          LM1B / OWT decoding, Gen. PPL and entropy
    puzzles.py       Sudoku / Countdown tokenization, augmentation and accuracy
train.py             stage 1 or stage 2 (torchrun, DDP, gradient accumulation, EMA)
sample.py            sampling and evaluation
download.py          download of the released files
prepare_data.py      data preparation
export_checkpoint.py training checkpoint -> release checkpoint (EMA weights baked in)
scripts/             end-to-end pipelines per task
```

<details>
<summary><b>From the paper to the code</b></summary>
<br>

| Paper                                                             | Code                                                                                   |
| ----------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| latent $x_t$                                                      | `z`, `z_t`; the denoiser works in a standardized space (`FlowNet.to_flow` / `from_flow`) |
| token scaffold $k_t$                                              | `k_t`                                                                                  |
| encoder $q_\psi(x_0 \mid k_0)$                                    | `model.encoder.LatentEncoder`                                                          |
| continuous denoiser $d_\phi(x_t, k_t, t/T)$                       | `model.flow.FlowNet`                                                                   |
| token predictor $p_\theta$                                        | `model.decoder.LatentDecoder`: `decoder` (stage 1), `decoder_t` (further trained in stage 2, with t as input) |
| uniform kernel $q(k_t \mid k_0)$                                  | `FlowNet.noise_tokens`                                                                 |
| uninformative scaffold $\varnothing$                              | null scaffold: uniform random ids (`FlowNet.random_ids`)                               |
| $\mathcal{J}_\mathrm{recon} + \mathcal{J}_\mathrm{ent}$ (stage 1) | `HCDLM._vae_loss`: reconstruction CE + KL, plus CE on masked input tokens              |
| $\mathcal{J}_\mathrm{cont}$ (stage 2)                             | `FlowNet.loss`: clean-latent MSE, called by `HCDLM._denoiser_loss`                     |
| Algorithm 1 (training)                                            | `train.py`, `--stage vae` then `--stage denoiser`                                      |
| Algorithm 2 (sampling)                                            | `sampler.sample_latents`. Line 3: `flow(...)` or `_guided`. Line 4: `_euler`. Lines 5–6: `_next_scaffold` |

The sampler settings of the paper are fields of `SamplerConfig` ([`hcdlm/configs/base.py`](hcdlm/configs/base.py)):

| Paper                                                                  | `SamplerConfig` field |
| ---------------------------------------------------------------------- | --------------------- |
| number of sampling steps                                               | `steps`               |
| time grid with more steps at high noise                                | `t_pow`               |
| noise level above which the denoiser receives no scaffold              | `scaffold_t_max`      |
| scaffold guidance weight $w$                                           | `cfg_scale`           |
| temperature of the per-step readout                                    | `readout_temp`        |
| share of the re-noised positions taken from the most frequent readouts | `freq_share`          |
| SDE sampler: slight re-noising of the latent before each step          | `sde_offset`          |

</details>

<a id="building-on-hc-dlm"></a>

## 🧩 Building on HC-DLM

- **Sampler variants:** `--set key=value` overrides `SamplerConfig`. A task's samplers are in its file under `hcdlm/configs/`.
- **New tasks:** add a config file under `hcdlm/configs/` (listed in its `__init__.py`) and a dataset in `tasks/data.py` or `tasks/puzzles.py`.
- **Latent space:** `hcdlm.checkpoint.load_encoder` loads the stage-1 encoder of any checkpoint.

<a id="citation"></a>

## 📖 Citation

If you find this work useful, please consider citing:

```bibtex
@misc{ren2026hcdlm,
      title={Hierarchical Continuous Diffusion Language Models}, 
      author={Hui Ren and Zihan Li and Chang Liu and Huidong Liu and Alexander Schwing},
      year={2026},
      eprint={2610.02193},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2610.02193}, 
}
```

<a id="license"></a>

## 📄 License

Apache-2.0. See [LICENSE](LICENSE).
