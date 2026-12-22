"""Compares what was found with the lawyers' markings.

A clause counts as found when a sentence shown for it overlaps the lawyers' marking.
Showing a clause that isn't there, or the wrong place for it, counts as a false alarm.

python -m evals.score contract-reader         chooses cut-offs on dev and saves them
python -m evals.score contract-reader test    uses the saved cut-offs, unchanged
"""
import json
import sys

from reader.clauses import CLAUSES


def best(contract, clause):
    """The surest section where the model also pointed at a sentence."""
    rows = [f for f in contract["found"] if f["clause"] == clause and f["sentences"]]
    return max(rows, key=lambda f: f["score"], default=None)


def count(data, clause, cut):
    right = wrong = missed = 0
    for c in data:
        gold, b = c["gold"][clause], best(c, clause)
        hit = False
        if b and b["score"] >= cut:
            hit = any(x["start"] < e and s < x["end"] for x in b["sentences"] for s, e in gold)
            right, wrong = right + hit, wrong + (not hit)
        missed += bool(gold) and not hit
    return right, wrong, missed


def f1(r, w, m):
    return 2 * r / max(1, 2 * r + w + m)


def tune(data):
    cuts = {}
    for c in CLAUSES:
        values = sorted({b["score"] for x in data if (b := best(x, c.id))}) or [0.0]
        middles = [(a + b) / 2 for a, b in zip(values, values[1:])] + values[:1]
        cuts[c.id] = max(middles, key=lambda v: f1(*count(data, c.id, v)))
    return cuts


def report(name, counts):
    total = [sum(x) for x in zip(*counts.values())]
    print(f"\n{name}")
    for c in CLAUSES:
        r, w, m = counts[c.id]
        print(f"{c.name:26} found {r:3} of {r + m:3}   false alarms {w:3}   F1 {f1(r, w, m):.2f}")
    r, w, m = total
    print(f"{'All':26} found {r:3} of {r + m:3}   false alarms {w:3}   F1 {f1(*total):.2f}   "
          f"recall {r / (r + m):.0%}   precision {r / max(1, r + w):.0%}")


def unseen(data, folds=5):
    """Scores each contract with cut-offs chosen on the others, so the result isn't flattered."""
    out = {c.id: (0, 0, 0) for c in CLAUSES}
    for k in range(folds):
        cuts = tune([x for i, x in enumerate(data) if i % folds != k])
        for c in CLAUSES:
            out[c.id] = tuple(a + b for a, b in zip(out[c.id], count(data[k::folds], c.id, cuts[c.id])))
    return out


if __name__ == "__main__":
    model, name = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "dev"
    data = json.load(open(f"evals/{name}-{model}.json", encoding="utf-8"))
    if name == "dev":
        plain = {c.id: count(data, c.id, 0.0) for c in CLAUSES}
        report("one cut-off for all (0)", plain)
        tuned = unseen(data)
        report("cut-offs chosen on the other contracts", tuned)
        # Tuned cut-offs are only kept if they help on contracts they weren't chosen on.
        overall = lambda counts: f1(*map(sum, zip(*counts.values())))
        cuts = tune(data) if overall(tuned) > overall(plain) else {c.id: 0.0 for c in CLAUSES}
        json.dump(cuts, open(f"evals/cuts-{model}.json", "w"), indent=1)
    else:
        cuts = json.load(open(f"evals/cuts-{model}.json"))
    report(f"{name}, saved cut-offs", {c.id: count(data, c.id, cuts[c.id]) for c in CLAUSES})
