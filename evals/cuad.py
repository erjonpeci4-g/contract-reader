"""Loads CUAD and places the lawyers' markings in the text of the PDFs."""
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from reader.clauses import CLAUSES
from reader.contract import read_pages

ROOT = Path(__file__).parent.parent / "data/cuad/CUAD_v1"


@dataclass
class Example:
    title: str
    path: Path
    pages: list
    gold: dict  # clause id -> list of (start, end) in the joined pages


def squash(text):
    """Letters and digits only, with the place each one came from."""
    kept = [(c.lower(), i) for i, c in enumerate(text) if c.isascii() and c.isalnum()]
    return "".join(c for c, _ in kept), [i for _, i in kept]


def split():
    """Fixed, random split. `test` must only be used for final scores."""
    name = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    files = {name(f.stem): f for f in (ROOT / "full_contract_pdf").rglob("*") if f.suffix.lower() == ".pdf"}
    data = json.loads((ROOT / "CUAD_v1.json").read_text(encoding="utf-8"))["data"]
    data = sorted((d for d in data if name(d["title"]) in files), key=lambda d: d["title"])
    random.Random(7).shuffle(data)
    pairs = [(d, files[name(d["title"])]) for d in data]
    return {"dev": pairs[:40], "test": pairs[40:140], "spare": pairs[140:]}


def load(pair):
    d, path = pair
    pages = read_pages(path)
    text, where = squash("\n".join(pages))
    context = d["paragraphs"][0]["context"]
    answers = {q["id"].split("__")[-1]: q["answers"] for q in d["paragraphs"][0]["qas"]}
    gold = {}
    for c in CLAUSES:
        gold[c.id] = []
        for a in answers[c.cuad]:
            wanted = squash(a["text"])[0]
            if not wanted:
                continue
            spots = [m.start() for m in re.finditer(re.escape(wanted), text)]
            if spots:  # the same words can appear twice: take the spot closest to the marking
                guess = a["answer_start"] / max(1, len(context)) * len(text)
                at = min(spots, key=lambda s: abs(s - guess))
                gold[c.id].append((where[at], where[at + len(wanted) - 1] + 1))
    return Example(d["title"], path, pages, gold)
