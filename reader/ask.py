"""Asks the model about every section, then which sentences hold the clause."""
import re

from tokenizers import Tokenizer

from engine.cache import Pool
from engine.engine import Engine
from engine.model import Qwen3

RULES = ("You check contracts for a lawyer. You get one section of a contract, "
         "with its sentences numbered. Use only what the section says.")


def yes_no(c):
    return f"Does this section {c.question}? Answer Yes or No."


def which(c):
    return (f"Which sentences {c.question}? Reply with only their numbers, "
            "separated by commas. If there are none, reply None.")


def opening(texts):
    body = "\n".join(f"[{i}] {t}" for i, t in enumerate(texts, 1))
    return f"<|im_start|>system\n{RULES}<|im_end|>\n<|im_start|>user\nSection:\n{body}\n"


def closing(question):
    return f"\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Model:
    def __init__(self, folder="models/qwen3-1.7b", blocks=460, **options):
        self.tokenizer = Tokenizer.from_file(f"{folder}/tokenizer.json")
        model = Qwen3.from_folder(folder)
        ends = [self.tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.engine = Engine(model, Pool(model.config, blocks), eos=ends, **options)
        self.yes, self.no = (self.encode(w)[0] for w in ("Yes", "No"))

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def count(self, text):
        return len(self.encode(text))

    def prompt(self, section, question):
        # The section is encoded on its own so every question shares exactly the same start.
        return self.encode(opening([s.text for s in section])) + self.encode(closing(question))

    def run(self, progress=None):
        total = len(self.engine.waiting)
        while self.engine.waiting or self.engine.running:
            self.engine.step()
            if progress:
                progress(1 - (len(self.engine.waiting) + len(self.engine.running)) / total)

    def scores(self, sections, clauses, progress=None):
        """How strongly the model thinks each section has each clause."""
        asked = [[self.engine.add(self.prompt(s, yes_no(c)),
                                  1, compare=(self.yes, self.no)) for c in clauses] for s in sections]
        self.run(progress)
        return [[r.score for r in row] for row in asked]

    def find(self, parts, clauses, top=2, progress=None):
        """For each clause, the likeliest sections and the sentences the model points to in them."""
        table, asked = self.scores(parts, clauses, progress), []
        for j, c in enumerate(clauses):
            for i in sorted(range(len(parts)), key=lambda i: -table[i][j])[:top]:
                asked.append((c, i, table[i][j], self.engine.add(self.prompt(parts[i], which(c)), 60)))
        self.run()
        return [dict(clause=c.id, part=i, score=score, sentences=[
            dict(start=s.start, end=s.end, page=s.page, text=s.text)
            for s in (parts[i][n - 1] for n in numbers(self.tokenizer.decode(r.output), len(parts[i])))])
            for c, i, score, r in asked]


def numbers(text, most):
    """The sentence numbers in an answer, without any that don't exist."""
    return sorted({int(n) for n in re.findall(r"\d+", text) if 1 <= int(n) <= most})
