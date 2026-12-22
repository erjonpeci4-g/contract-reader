"""Training examples from the spare contracts: one section, many questions, the lawyers' answers."""
import json
import random
import re

from tokenizers import Tokenizer

from evals.cuad import load, split
from reader.ask import yes_no, which
from reader.clauses import CLAUSES
from reader.contract import sections, sentences


def company(title):
    return re.sub(r"[^a-z]", "", re.split(r"_| - ", title.lower())[0])[:12]


def belongs(s, spans):
    """A sentence belongs to a clause when a real part of either is in the other."""
    return any(min(s.end, e) - max(s.start, a) >= 0.4 * min(s.end - s.start, e - a) for a, e in spans)


if __name__ == "__main__":
    rng, parts = random.Random(1), split()
    # Companies in dev or test are left out, so the model can't have seen their wording.
    used = {company(d["title"]) for name in ("dev", "test") for d, _ in parts[name]}
    chosen = [p for p in parts["spare"] if company(p[0]["title"]) not in used]
    tok = Tokenizer.from_file("models/qwen3-1.7b/tokenizer.json")
    count = lambda t: len(tok.encode(t, add_special_tokens=False).ids)
    out, kept = [], 0
    for pair in chosen:
        x = load(pair)
        for part in sections(sentences(x.pages), count):
            truth = {c.id: [i for i, s in enumerate(part, 1) if belongs(s, x.gold[c.id])] for c in CLAUSES}
            if not any(truth.values()) and rng.random() > 0.3:
                continue
            kept += any(truth.values())
            asked = [(yes_no(c), "Yes" if truth[c.id] else "No") for c in CLAUSES]
            empty = [c for c in CLAUSES if not truth[c.id]]
            for c in [c for c in CLAUSES if truth[c.id]] + rng.sample(empty, 1):
                asked.append((which(c), ", ".join(map(str, truth[c.id])) or "None"))
            rng.shuffle(asked)
            out.append(dict(sentences=[s.text for s in part], asked=asked))
    rng.shuffle(out)
    with open("data/train.json", "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"{len(chosen)} of {len(parts['spare'])} contracts, {len(out)} sections, {kept} with a clause")
