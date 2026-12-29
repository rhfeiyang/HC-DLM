# Training

Every hyperparameter is in the task's file under [`hcdlm/configs/`](../hcdlm/configs); the command line only takes
paths and hardware settings. The commands are in the README, and [`scripts/`](../scripts) runs the whole pipeline of
each task.

## Data

```bash
python prepare_data.py --task lm1b --out_dir data     # dvruette/lm1b, Qwen3-Embedding tokenizer (~3.7 GB)
python prepare_data.py --task owt  --out_dir data     # Skylion007/openwebtext, GPT-2 tokenizer (~37 GB)
python prepare_data.py --task sudoku --out_dir data 
python prepare_data.py --task cd5 --out_dir data --cd5_dir <diffusion-vs-ar data dir>
```

The text corpora are downloaded from the Hugging Face Hub.

- Sudoku: the train, easy test and hard test sets of this release
  ([rhfeiyang/HC-DLM](https://huggingface.co/rhfeiyang/HC-DLM)), downloaded by `prepare_data.py`.
- Countdown: `cd5_train.jsonl` and `cd5_test.jsonl` of [HKUNLP/diffusion-vs-ar](https://github.com/HKUNLP/diffusion-vs-ar),
  downloaded by hand. The test set is also released (`python download.py --test_data cd5 --dest .`).

## Running

- **Batching.** The global batch size is part of the configuration. `--micro_batch` sets the per-GPU batch, and the
  gradient is accumulated up to the global batch, so any number of GPUs gives the same optimization. For example,
  OWT stage 2 on 8 × 80 GB GPUs: `--micro_batch 32`.
- **Checkpoints.** A run saves `checkpoint-<step>/` every `save_steps`, with the weights (`model.safetensors`), the
  EMA weights (`ema.pt`) when the stage keeps an EMA, and the optimizer state (`training_state.pt`).
  `--resume <checkpoint dir>` continues a run.
- **Logging.** Training logs go to `log.jsonl` in the run directory. At every checkpoint:
  - VAE runs log the reconstruction accuracy on the held-out split;
  - text denoiser runs append 4 samples to `samples.txt`;
  - puzzle denoiser runs log the accuracy on the first 1,000 test problems.
- **Export.** `export_checkpoint.py` writes the EMA weights into `model.safetensors` and drops the optimizer state.
  With `decoder_t` it also drops the stage-1 decoder, which sampling does not use.

## Hardware

GPUs of the released models (VAE / denoiser): LM1B 1 / 1, OWT 4 / 8, Sudoku 2 / 1, Countdown-5 2 / 2.
LM1B stage 2 takes about 110 hours on one NVIDIA RTX PRO 6000; stage 1 takes about 6 hours.
