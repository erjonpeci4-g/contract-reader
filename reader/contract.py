"""Turns a contract PDF into sections of numbered sentences that remember their page."""
import re
from dataclasses import dataclass

import pypdfium2 as pdfium

BREAK = re.compile(r"(?<=[.;:])\s+(?=[\"“(A-Z0-9])|\n\s*\n")


@dataclass
class Sentence:
    start: int   # place in the whole contract's text
    end: int
    page: int    # counted from 1
    text: str


def read_pages(path):
    doc = pdfium.PdfDocument(path)
    try:
        pages = []
        for page in doc:
            text = page.get_textpage()
            pages.append(text.get_text_range().replace("\r\n", "\n"))
            text.close()
            page.close()
        return pages
    finally:
        doc.close()


def sentences(pages, longest=900):
    found, offset = [], 0
    for number, page in enumerate(pages, 1):
        cuts = [0] + [m.end() for m in BREAK.finditer(page)] + [len(page)]
        for a, b in zip(cuts, cuts[1:]):
            for start in range(a, b, longest):
                end = min(b, start + longest)
                text = " ".join(page[start:end].split())
                if text:
                    found.append(Sentence(offset + start, offset + end, number, text))
        offset += len(page) + 1
    return found


def sections(found, count, size=500):
    """Groups sentences into sections of about `size` tokens. `count` gives a sentence's tokens."""
    out, current, used = [], [], 0
    for s in found:
        n = count(s.text)
        if current and used + n > size:
            out.append(current)
            current, used = [], 0
        current.append(s)
        used += n
    return out + [current] if current else out
