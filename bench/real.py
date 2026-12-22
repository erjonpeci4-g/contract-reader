"""Speed on real contracts: the same questions to the same model, each way in its own process.

python -m bench.real hf | engine | engine-no-guess
"""
import sys
import time

import torch
from tokenizers import Tokenizer

from evals.cuad import split
from reader.ask import Model
from reader.clauses import CLAUSES
from reader.contract import read_pages, sections, sentences

FOLDER, CONTRACTS = "models/qwen3-1.7b", 3


def questions(m):
    """Every clause asked of every section, then one copied sentence per clause and contract."""
    short, long = [], []
    for _, path in split()["dev"][10:10 + CONTRACTS]:
        parts = sections(sentences(read_pages(path)), m.count)
        for i, part in enumerate(parts):
            short += [m.prompt(part, f"Does this section {c.question}? Answer Yes or No.") for c in CLAUSES]
            c = CLAUSES[i % len(CLAUSES)]
            long.append(m.prompt(part, f"Copy the one sentence that best matches this: it must {c.question}. "
                                       "Copy it exactly, without its number. Reply with only the sentence."))
    return short, long


if __name__ == "__main__":
    way = sys.argv[1]
    if way == "hf":
        from transformers import Qwen3ForCausalLM
        m = Model.__new__(Model)
        m.tokenizer = Tokenizer.from_file(f"{FOLDER}/tokenizer.json")
        short, long = questions(m)
        hf = Qwen3ForCausalLM.from_pretrained(FOLDER, dtype=torch.bfloat16, use_kernels=False).to("cuda").eval()
        torch.cuda.empty_cache()

        def ask(prompts, n):
            return [hf.generate(torch.tensor([p], device="cuda"), max_new_tokens=n, do_sample=False,
                                temperature=None, top_p=None, top_k=None)[0, len(p):].tolist() for p in prompts]
    elif way == "ollama":
        # Ollama as installed (its own 4-bit copy of Qwen3-1.7B), the same prompts sent as raw text,
        # 8 at a time so its own batching can work. Greedy, so the work matches.
        import json
        import urllib.request
        from concurrent.futures import ThreadPoolExecutor
        m = Model.__new__(Model)
        m.tokenizer = Tokenizer.from_file(f"{FOLDER}/tokenizer.json")
        short, long = questions(m)

        def one(p, n):
            body = {"model": "qwen3:1.7b", "prompt": m.tokenizer.decode(p, skip_special_tokens=False), "raw": True,
                    "stream": False, "options": {"num_predict": n, "temperature": 0, "num_ctx": 4096}}
            req = urllib.request.Request("http://127.0.0.1:11434/api/generate", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=600))
            return [0] * r.get("eval_count", 0)

        def ask(prompts, n):
            with ThreadPoolExecutor(8) as pool:
                return list(pool.map(lambda p: one(p, n), prompts))
    else:
        m = Model(max_batch=32, draft=0 if way == "engine-no-guess" else 8)
        short, long = questions(m)
        ask = lambda prompts, n: m.engine.generate(prompts, n)
    ask(long[:1], 4)  # warm up
    for name, prompts, n in (("yes/no", short, 1), ("copying", long, 160)):
        torch.cuda.synchronize()
        t = time.perf_counter()
        words = sum(map(len, ask(prompts, n)))
        print(f"{way:16} {name:8} {len(prompts):4} questions {words:6} tokens out "
              f"{time.perf_counter() - t:7.1f} s   peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
