"""The clauses a small firm checks first. `cuad` is the lawyers' name for it in the test set."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Clause:
    id: str
    name: str
    cuad: str
    question: str


CLAUSES = [
    Clause("end", "End date", "Expiration Date",
           "state when the contract's initial term ends or how long the initial term lasts"),
    Clause("renewal", "Automatic renewal", "Renewal Term",
           "state that the term renews or can be extended after the initial term"),
    Clause("notice", "Notice to stop renewal", "Notice Period To Terminate Renewal",
           "state how much notice is needed to stop the contract from renewing"),
    Clause("leave", "Leaving without a reason", "Termination For Convenience",
           "let a party end the contract without cause, just by giving notice"),
    Clause("law", "Governing law", "Governing Law",
           "state which state's or country's law governs the contract"),
    Clause("cap", "Liability cap", "Cap On Liability",
           "limit a party's liability, by a maximum amount, by excluding certain damages, or by a time limit for claims"),
    Clause("penalty", "Penalties", "Liquidated Damages",
           "set liquidated damages, a penalty or a termination fee that must be paid for a breach or for ending the contract"),
    Clause("compete", "Non-compete", "Non-Compete",
           "restrict a party from competing with the other party, or from working in a certain area, market or business"),
    Clause("exclusive", "Exclusivity", "Exclusivity",
           "commit a party to deal exclusively with the other party, or give a party exclusive rights or territory"),
    Clause("assign", "Transfer needs consent", "Anti-Assignment",
           "require consent or notice before a party assigns or transfers the contract to someone else"),
]
