"""Every shortcut must give exactly the same words as the standard Hugging Face implementation."""
import random

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from engine.cache import Pool
from engine.engine import Engine
from engine.model import Batch, Config, Qwen3

HF = Qwen3Config(vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=3,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                 tie_word_embeddings=True, max_position_embeddings=1024,
                 bos_token_id=None, eos_token_id=None, pad_token_id=0)


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(1)
    hf = Qwen3ForCausalLM(HF).eval().float()
    mine = Qwen3(Config.from_dict(HF.to_dict())).eval().load_state(hf.state_dict())
    return hf, mine


def prompts(n, shared=0, seed=0):
    rng = random.Random(seed)
    start = [rng.randrange(64) for _ in range(shared)]
    return [start + [rng.randrange(64) for _ in range(rng.randint(1, 70))] for _ in range(n)]


def slow(hf, prompt, n):
    """Plain greedy decoding that recomputes everything for each word."""
    t = list(prompt)
    with torch.inference_mode():
        for _ in range(n):
            t.append(hf(torch.tensor([t])).logits[0, -1].argmax().item())
    return t[len(prompt):]


def make(model, blocks=200, **kw):
    return Engine(model, Pool(model.config, blocks, 8, torch.float32, "cpu"), **kw)


def test_same_scores_as_hugging_face(models):
    hf, mine = models
    t = torch.randint(0, 64, (2, 40))
    pool = Pool(mine.config, 12, 8, torch.float32, "cpu")
    table = torch.tensor([[3, 1, 7, 2, 5], [4, 6, 8, 10, 9]])  # blocks out of order on purpose
    pos = torch.arange(40).expand(2, -1)
    slots = table.gather(1, pos // 8) * 8 + pos % 8
    got = mine.logits(mine(Batch(t, pos, slots, table), pool))
    with torch.inference_mode():
        torch.testing.assert_close(got, hf(t).logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("kw", [
    dict(),
    dict(draft=6, ngram=2),
    dict(chunk=5, prefill_tokens=11),
    dict(share_prefixes=False),
    dict(blocks=26, draft=4, ngram=2),
    dict(blocks=26, chunk=7, max_batch=3),
])
def test_same_words(models, kw):
    hf, mine = models
    batch = prompts(6) + prompts(6, shared=45, seed=3)
    e = make(mine, **kw)
    assert e.generate(batch, 20) == [slow(hf, p, 20) for p in batch]
    assert e.pool.available() == e.pool.num_blocks - 1  # no memory leaked
    assert not any(e.pool.refs)


def test_shared_text_is_read_once(models):
    e = make(models[1])
    e.generate(prompts(8, shared=80, seed=5), 4)
    assert e.stats["reused"] == 7 * 80


def test_guessing_saves_steps(models):
    batch = prompts(1, seed=2)
    plain, fast = make(models[1]), make(models[1], draft=6, ngram=2)
    assert plain.generate(batch, 120) == fast.generate(batch, 120)
    assert fast.stats["accepted"] > 0
    assert fast.stats["steps"] < plain.stats["steps"]


def test_running_out_of_memory_pauses_and_recovers(models):
    hf, mine = models
    batch = prompts(4, seed=9)
    e = make(mine, blocks=18)
    assert e.generate(batch, 60) == [slow(hf, p, 60) for p in batch]
    assert e.stats["preempted"] > 0


def test_stops_at_end_token(models):
    hf, mine = models
    p = prompts(1, seed=4)[0]
    full = slow(hf, p, 20)
    e = make(mine, eos=[full[5]], draft=6, ngram=2)
    assert e.generate([p], 20)[0] == full[:full.index(full[5]) + 1]


def test_refuses_what_cannot_fit(models):
    with pytest.raises(ValueError):
        make(models[1], blocks=4).add([1] * 100, 10)


def test_yes_no_score(models):
    hf, mine = models
    batch = prompts(5, shared=30, seed=7)
    e = make(mine, draft=4, ngram=2)
    requests = [e.add(p, 3, compare=(7, 9)) for p in batch]
    while e.waiting or e.running:
        e.step()
    for p, r in zip(batch, requests):
        with torch.inference_mode():
            last = hf(torch.tensor([p])).logits[0, -1]
        assert r.score == pytest.approx((last[7] - last[9]).item(), abs=1e-3)
