"""Spots sentences that could say how much notice stops a renewal, wherever they are in the contract."""
import re

# How sure the model must be, chosen on practice contracts (evals/apart.py), never on the test ones.
# It can be lower when it already pointed at a renewal, because then a notice period is likely.
POINTED, NOTHING = -6.0, 0.0

NUMBER = (r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|"
          r"sixty|ninety|hundred|eighty|\*+|\[\*+\])")
TIME = NUMBER + r"\W+(?:\(?\w+\)?\W+){0,2}?(?:calendar |business )?(?:day|week|month|year)s?\b"
NEAR = r"\b(?:notice|prior|before|advance)"
HOW_LONG = re.compile(rf"\b{TIME}.{{0,60}}?{NEAR}|{NEAR}\b.{{0,60}}?\b{TIME}", re.I)
RENEWAL = re.compile(r"renew|exten[ds]|expir|(end|start|conclusion|beginning) of|term begins", re.I)


def says_how_long(text):
    """A length of time next to a word like notice or before: "sixty (60) days prior"."""
    return bool(HOW_LONG.search(text))


def could_be(text):
    """Leaves out plain "60 days' notice to terminate", which has nothing to do with renewing."""
    return says_how_long(text) and bool(RENEWAL.search(text))
