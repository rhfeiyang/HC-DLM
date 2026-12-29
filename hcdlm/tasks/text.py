"""Decoding samples to text and the generative-perplexity / entropy protocol.

lm1b (LangFlow protocol): samples are split at ``<|endoftext|>``, each sentence is detokenized and re-encoded with
bert-base-uncased, sentences are joined by ``[CLS]`` and the block is wrapped in ``[CLS] ... [CLS]`` within 128
BERT ids; gpt2-large scores the text cut at 128 tokens (counting the first eos); entropy is over the BERT ids.
owt: GPT-2 decode keeping ``<|endoftext|>``; gpt2-large cut at 1024 tokens; entropy over the sampled GPT-2 ids.
gen_ppl = exp(total NLL / total scored tokens) over all samples (token-weighted).
"""
import math
import re

import torch
import torch.nn.functional as F

from ..configs import get

_TOKENIZERS = {}
QWEN_SEP_ID = 151643      # <|endoftext|> in Qwen3-Embedding
BERT_CLS_ID = 101


def get_tokenizer(name: str):
    if name not in _TOKENIZERS:
        from transformers import AutoTokenizer, BertTokenizer
        _TOKENIZERS[name] = BertTokenizer.from_pretrained(name) if name == "bert-base-uncased" \
            else AutoTokenizer.from_pretrained(name)
    return _TOKENIZERS[name]


def lm1b_detokenizer(x: str) -> str:
    """LangFlow's lm1b detokenizer."""
    x = x.replace('http : / / ', 'http://')
    x = x.replace('https : / / ', 'https://')
    x = re.sub(r' \'(\w+)', r"'\1", x)
    x = re.sub(r' (\w+) \. ', r' \1. ', x)
    x = re.sub(r' (\w+) \.$', r' \1.', x)
    x = x.replace(' ? ', '? ')
    x = re.sub(r' \?$', '?', x)
    x = x.replace(' ! ', '! ')
    x = re.sub(r' \!$', '!', x)
    x = x.replace(' , ', ', ')
    x = x.replace(' : ', ': ')
    x = x.replace(' ; ', '; ')
    x = x.replace(' / ', '/')
    x = re.sub(r'\" ([^\"]+) \"', r'"\1"', x)
    x = re.sub(r'\' ([^\']+) \'', r"'\1'", x)
    x = re.sub(r'\( ([^\(\)]+) \)', r"(\1)", x)
    x = re.sub(r'\[ ([^\[\]]+) \]', r"[\1]", x)
    x = x.replace('$ ', '$')
    x = x.replace('£ ', '£')
    return x


def lm1b_text(ids, block_len: int = 128) -> str:
    """Qwen ids of one sample -> the LangFlow-format text scored by gen_ppl."""
    qwen, bert = get_tokenizer(get("lm1b").task.tokenizer), get_tokenizer("bert-base-uncased")
    segs, cur = [], []
    for i in ids:
        if i == QWEN_SEP_ID:
            segs.append(cur)
            cur = []
        else:
            cur.append(i)
    segs.append(cur)
    out = []
    for k, s in enumerate(segs):
        if k:
            out.append(BERT_CLS_ID)
        sent = lm1b_detokenizer(qwen.decode(s, skip_special_tokens=True).strip())
        out += bert(sent, add_special_tokens=False)["input_ids"]
    while out and out[0] == BERT_CLS_ID:
        out.pop(0)
    while out and out[-1] == BERT_CLS_ID:
        out.pop()
    return bert.decode([BERT_CLS_ID] + out[:block_len - 2] + [BERT_CLS_ID], skip_special_tokens=False)


def detokenize(task: str, ids) -> str:
    """The sample as text, with the tokenizer of the task (``<|endoftext|>`` kept)."""
    ids = ids.tolist() if torch.is_tensor(ids) else list(ids)
    return get_tokenizer(get(task).task.tokenizer).decode(ids, skip_special_tokens=False)


def scored_text(task: str, ids) -> str:
    """The text that gen_ppl scores: the LangFlow format for lm1b, the plain decoding for owt."""
    if task == "lm1b":
        return lm1b_text(ids.tolist() if torch.is_tensor(ids) else list(ids))
    return detokenize(task=task, ids=ids)


def sample_entropy(rows) -> float:
    """Mean over samples of the unigram entropy (nats) of the sample's ids."""
    total, n = 0.0, 0
    for row in rows:
        if len(row) == 0:
            continue
        _, counts = torch.unique(row, return_counts=True)
        total += torch.special.entr(counts.float() / counts.sum()).sum().item()
        n += 1
    return total / max(n, 1)


def entropy(task: str, ids, texts, seq_len: int) -> float:
    if task == "lm1b":
        bert = get_tokenizer("bert-base-uncased")
        rows = [torch.tensor(bert(t, add_special_tokens=False)["input_ids"][:seq_len]) for t in texts]
    else:
        rows = list(ids)
    return sample_entropy(rows)


def load_scorer(name: str, device):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    tok = get_tokenizer(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


@torch.no_grad()
def score_text(text: str, model, tok, device, max_length: int, count_first_eos: bool):
    """(sum NLL, number of scored tokens) of one text under the scorer, cut at ``max_length`` tokens;
    ``count_first_eos``: a text shorter than ``max_length`` also predicts one trailing eos."""
    ids = tok([text], return_tensors="pt", truncation=True, max_length=max_length)["input_ids"].to(device)
    if ids.shape[1] == 0:
        return 0.0, 0
    if count_first_eos and ids.shape[1] < max_length:
        ids = torch.cat([ids, torch.full((1, 1), tok.eos_token_id, dtype=ids.dtype, device=device)], 1)
    logits = model(input_ids=ids, use_cache=False).logits[:, :-1]
    nll = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), reduction="sum")
    return nll.item(), ids.shape[1] - 1


def gen_ppl(texts, scorer_name: str, device, max_length: int, count_first_eos: bool) -> float:
    model, tok = load_scorer(name=scorer_name, device=device)
    nll = n = 0.0
    for t in texts:
        a, b = score_text(text=t, model=model, tok=tok, device=device, max_length=max_length,
                          count_first_eos=count_first_eos)
        nll, n = nll + a, n + b
    del model
    return math.exp(nll / max(n, 1))
