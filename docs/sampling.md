# Sampling and evaluation

## Samplers

Each task's samplers are in its file under [`hcdlm/configs/`](../hcdlm/configs): `sampler`, and for OWT also
`sde_sampler` (`sample.py --sde`). [`hcdlm/sampler.py`](../hcdlm/sampler.py) describes what every field does. Any
field can be overridden on the command line:

```bash
python sample.py --ckpt lm1b --out out/lm1b_64.jsonl --eval --set steps=64
python sample.py --ckpt lm1b --out out/lm1b_nocfg.jsonl --eval --set cfg_scale=1 readout_temp=0.4   # LM1B without CFG
```

The corpus token frequencies that the text samplers use to choose the re-noised positions are stored in the
checkpoint (LM1B: counted on the whole training stream; OWT: on the first 300M training tokens).

## Evaluation protocols

- **LM1B** (the protocol of LangFlow):
  - every sample is split at `<|endoftext|>`;
  - the sentences are detokenized and re-encoded with `bert-base-uncased` (this lowercases them);
  - they are joined by `[CLS]` and the sample is wrapped in `[CLS] ... [CLS]` within 128 BERT ids;
  - `gpt2-large` scores the text cut at 128 tokens, counting the first end-of-text;
  - entropy is the unigram entropy of each sample over the BERT ids, averaged over samples.
- **OWT**: GPT-2 decoding with `<|endoftext|>` kept; `gpt2-large` scores the text cut at 1024 tokens; entropy is
  over the sampled GPT-2 ids.
- gen_ppl is token-weighted: exp(total NLL / total scored tokens) over all samples.
- **Sudoku**: a board counts as solved when all 81 cells are right. Easy and hard are the released test sets of
  99,999 puzzles each.
- **Countdown-5**: an answer counts when the solution is a chain of true equations that ends at the target (1,000
  test problems).

Tokenizers (`Qwen/Qwen3-Embedding-0.6B` for LM1B, `gpt2` for OWT, `bert-base-uncased` for the LM1B evaluation
text) and the `gpt2-large` scorer are downloaded from the Hugging Face Hub on first use. The puzzle test sets are
downloaded from the Hugging Face Hub when `--data_dir` is not given.

## Output

`sample.py` writes one sample per line to `--out`:

- text: the decoded sample (`text`) and its token ids (`ids`). For LM1B, `scored_text` is the LangFlow-format text
  that gen_ppl scores;
- puzzles: the quiz and the predicted solution (`sample`), and whether it is correct (`correct`).

With `--eval`, the metrics also go to `<out>.metrics.json`.
Without `--eval` only the samples are written; `--num_samples` sets how many (for the puzzles: the first n problems
of each test split).
