"""Speed check without downloading a model: Qwen3-1.7B's exact shape filled with random numbers.

The words are nonsense, but the work per word is the same as the real model, so timings count.
Guessing ahead stays off, because random output repeats itself and would flatter the result.
"""
import random
import time

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from engine.cache import Pool
from engine.engine import Engine
from engine.model import Config, Qwen3

SECTIONS, QUESTIONS, SECTION, QUESTION, ANSWER = 4, 8, 1000, 30, 48
hf_config = Qwen3Config(vocab_size=151936, hidden_size=2048, intermediate_size=6144,
                        num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                        head_dim=128, tie_word_embeddings=True, max_position_embeddings=40960,
                        bos_token_id=None, eos_token_id=None, pad_token_id=0)
rng = random.Random(0)
words = lambda n: [rng.randrange(1000, 100000) for _ in range(n)]
questions = [words(QUESTION) for _ in range(QUESTIONS)]
prompts = [s + q for s in [words(SECTION) for _ in range(SECTIONS)] for q in questions]


def timed(name, run):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t = time.perf_counter()
    run()
    torch.cuda.synchronize()
    t = time.perf_counter() - t
    print(f"{name:34}{t:7.1f} s   {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    return t


torch.manual_seed(0)
torch.set_default_dtype(torch.bfloat16)
with torch.device("cuda"):
    hf = Qwen3ForCausalLM(hf_config).eval()
torch.set_default_dtype(torch.float32)


def one_by_one():
    for p in prompts:
        hf.generate(torch.tensor([p], device="cuda"), max_new_tokens=ANSWER, do_sample=False)


def hf_batch():
    for i in range(0, len(prompts), 8):
        hf.generate(torch.tensor(prompts[i:i + 8], device="cuda"), max_new_tokens=ANSWER, do_sample=False)


one = [torch.tensor([prompts[0][:50]], device="cuda")]
hf.generate(one[0], max_new_tokens=4, do_sample=False)  # warm up
print(f"{len(prompts)} questions, {SECTION}-token sections, {ANSWER}-token answers")
base = timed("Hugging Face, one by one", one_by_one)
timed("Hugging Face, 8 at a time", hf_batch)

with torch.device("meta"):
    model = Qwen3(Config.from_dict(hf_config.to_dict()))
state = {k.removeprefix("model."): v for k, v in hf.state_dict().items()}
model.load_state_dict(state, assign=True)  # same memory, no second copy
model.eval()
for name, kw in [("Engine, no shared reading", dict(share_prefixes=False, max_batch=8)),
                 ("Engine, shared, 8 at a time", dict(max_batch=8)),
                 ("Engine, shared, 32 at a time", dict(max_batch=32))]:
    pool = Pool(model.config, 330, 32)
    e = Engine(model, pool, **kw)
    t = timed(name, lambda: e.generate(prompts, ANSWER))
    print(f"    {base / t:.1f}x   {e.stats}", flush=True)
    del pool, e
