"""Practice contracts where the renewal and its notice period are in different places.

Lawyers' markings have few of these, so eight dev contracts are rewritten: the notice period is
taken out of the renewal sentence and put in the next sentence, further down, or in the definitions.
"""
import re
from dataclasses import replace

from evals.cuad import load, split
from reader.contract import Sentence, sentences

# start of the title: (the renewal without its notice period, notice as a sentence, notice as a definition)
REWRITES = {
    "PaperexchangeCom": (
        'This Agreement will automatically renew at the end of the Initial Term or a subsequent renewal term on a year to year basis (each, a "Renewal Term"), unless either party elects not to renew this Agreement.',
        "A party electing not to renew must so notify the other at least 30 days prior to the end of the Initial Term or then current Renewal Term, as applicable.",
        '"Election Date" means the date that is 30 days prior to the end of the Initial Term or then current Renewal Term, being the last day on which a party may elect not to renew.'),
    "MANUFACTURERSSERVICES": (
        "This Agreement will automatically be renewed for periods of twelve (12) months unless terminated by either Party.",
        "Either Party wishing to prevent such renewal shall give six (6) months written notice of its intent.",
        '"Notice Period" means six (6) months before the end of the then current twelve month period.'),
    "TomOnline": (
        "This Agreement shall automatically continue following the Initial Term, for an additional period of three (3) years, unless a party provides a Non-Renewal Notice.",
        "To be effective, a Non-Renewal Notice must reach the other parties at least sixty (60) days prior to the expiration of the Initial Term.",
        '"Non-Renewal Notice" means a written notice of termination delivered to the other parties at least sixty (60) days prior to the expiration of the Initial Term.'),
    "SIBANNAC": (
        "7) Term The term of this Agreement is twelve (12) months from the date hereof, and will be automatically renewed for one (1) additional twelve month period unless either party shall notify the other in writing of its intention not to renew.",
        "Such notice must be given ninety (90) days prior to expiration of the original term.",
        '"Notice Window" shall mean the period ending ninety (90) days prior to expiration of the original term.'),
    "Vitalibis": (
        'This Agreement shall automatically renew beyond the Initial Term for successive one (I) year terms (each, a "Renewal Term").',
        "A Party may prevent renewal by written notice of termination given to the other no later than one hundred eighty (180) days prior to the expiration of the Initial Term or the then-current Renewal Term.",
        '"Opt-Out Deadline" means one hundred eighty (180) days prior to the expiration of the Initial Term or the then-current Renewal Term.'),
    "SmartRxSystems": (
        'This contract shall remain in effect initially for the five (5) year term ("Initial Term") from the date signed and shall be automatically extended for one (1) year periods after the Initial Term ("Renewal Term") unless otherwise terminated pursuant to the terms of this Section 12.',
        "Either party may decline an extension by providing written notice of its intention not to renew the Agreement within 180 days prior to any Renewal Term.",
        '"Non-Renewal Period" means the 180 days prior to any Renewal Term, during which either party may give notice that it does not intend to renew.'),
    "STWRESOURCES": (
        "Subject to the other provisions contained herein, this AGREEMENT shall be for a term of thirty (30) years from the Effective Date, which shall automatically renew from year-to-year thereafter unless terminated by a Party.",
        "Termination of a renewal year requires sixty (60) days’ written notice after the end of the term.",
        '"Required Notice" means sixty (60) days’ written notice from a Party that the year-to-year renewal is to stop.'),
    "Zounds": (
        "This Agreement will renew automatically thereafter for successive one-year terms unless and until one Party gives notification of termination.",
        "Notification of termination must be in writing and received sixty (60) days before the next one-year term begins.",
        '"Notification Period" means at least sixty (60) days before the start of the next one-year term.'),
}


def rewritten(pair):
    """The three versions of one contract, or none when it isn't one of the eight."""
    found = next((v for k, v in REWRITES.items() if pair[0]["title"].startswith(k)), None)
    if not found:
        return
    x, (renewal, sentence, definition) = load(pair), found
    mark = lambda s, c: any(s.start < e and a < s.end for a, e in x.gold[c])
    original = sentences(x.pages)
    first = next(i for i, s in enumerate(original) if mark(s, "renewal"))
    kept = [replace(s, text=renewal) if i == first else s for i, s in enumerate(original)
            if i == first or not (mark(s, "renewal") or mark(s, "notice"))]
    at = kept.index(next(s for s in kept if s.text == renewal))
    meanings = [i for i, s in enumerate(kept) if re.search(r"[\"”] (shall )?means?\b", s.text) and i != at]
    spots = dict(next=(at + 1, sentence), later=(min(at + 9, len(kept)), sentence),
                 definitions=(meanings[len(meanings) // 2] if meanings else min(3, at), definition))
    for kind, (place, text) in spots.items():
        new = Sentence(10**9, 10**9 + len(text), kept[min(place, len(kept) - 1)].page, text)
        yield kind, x.title, kept[:place] + [new] + kept[place:], [(new.start, new.end)]


def real(name):
    """Contracts the lawyers marked themselves, with the notice apart from the renewal, or with no notice."""
    for pair in split()[name]:
        marks = {q["id"].split("__")[-1]: q["answers"] for q in pair[0]["paragraphs"][0]["qas"]}
        if not marks["Renewal Term"]:
            continue
        x = load(pair)
        r, n = x.gold["renewal"], x.gold["notice"]
        if not n and r:
            yield "no notice", x.title, sentences(x.pages), []
        elif n and r and all(b <= c or d <= a for a, b in r for c, d in n):
            yield "real", x.title, sentences(x.pages), n
