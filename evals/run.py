"""Reads a set of contracts and saves every passage found: python -m evals.run dev contract-reader"""
import json
import sys
import time

from evals.cuad import load, split
from reader.ask import Model
from reader.clauses import CLAUSES
from reader.contract import sections, sentences

if __name__ == "__main__":
    name, which, top = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2
    model, out, t = Model(f"models/{which}", max_batch=32, draft=8), [], time.perf_counter()
    for pair in split()[name]:
        x = load(pair)
        found = model.find(sections(sentences(x.pages), model.count), CLAUSES, top)
        out.append(dict(title=x.title, pages=len(x.pages), gold=x.gold, found=found))
        print(len(out), f"{time.perf_counter() - t:.0f} s", x.title[:60], flush=True)
    with open(f"evals/{name}-{which}{f'-top{top}' if top != 2 else ''}.json", "w", encoding="utf-8") as f:
        json.dump(out, f)
