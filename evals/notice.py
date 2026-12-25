"""Scores the second look for the notice period: python -m evals.notice dev|test|apart

It only ever changes the notice clause, so for dev and test it starts from the passages already
saved by evals.run and the other nine clauses keep their scores.
"""
import json
import sys

from evals.apart import real, rewritten
from evals.cuad import load, split
from evals.score import count, report
from reader.ask import Model, shown
from reader.clauses import CLAUSES
from reader.contract import sections, sentences


def right(found, gold):
    """Whether a shown sentence is the marked one, and whether anything is shown at all."""
    places = [s for f in shown(found, "notice") for s in f["sentences"]]
    return any(s["start"] < e and a < s["end"] for s in places for a, e in gold), bool(places)


def apart(model):
    clauses, tally = [c for c in CLAUSES if c.id in ("renewal", "notice")], {}
    contracts = [x for pair in split()["dev"] for x in rewritten(pair)] + list(real("dev"))
    for kind, title, found, gold in contracts:
        hit, any_shown = right(model.find(sections(found, model.count), clauses, 6), gold)
        t = tally.setdefault(kind, [0, 0, 0])
        for i, v in enumerate((hit, any_shown and not hit, True)):
            t[i] += v
    for kind, (r, w, n) in tally.items():
        print(f"{kind:12} right {r} of {n}   wrong sentence {w}")


if __name__ == "__main__":
    name, model = sys.argv[1], Model("models/contract-reader", max_batch=32, draft=8)
    if name == "apart":
        apart(model)
        sys.exit()
    data = json.load(open(f"evals/{name}-contract-reader.json", encoding="utf-8"))
    cuts = {c.id: 0.0 for c in CLAUSES}
    report("before", {c.id: count(data, c.id, cuts[c.id]) for c in CLAUSES})
    for c, pair in zip(data, split()[name]):
        x = load(pair)
        assert x.title == c["title"]
        old, c["found"] = c["found"], model.find_notice(sections(sentences(x.pages), model.count), CLAUSES, c["found"])
        if old != c["found"]:
            gold = c["gold"]["notice"]
            print("changed", x.title[:45], "| marked:", bool(gold), "| before", right(old, gold)[0],
                  "| after", right(c["found"], gold)[0], "|", shown(c["found"], "notice")[0]["sentences"][0]["text"][:230])
    report("after", {c.id: count(data, c.id, cuts[c.id]) for c in CLAUSES})
    json.dump(data, open(f"evals/{name}-contract-reader-notice.json", "w", encoding="utf-8"))
