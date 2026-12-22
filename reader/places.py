"""Where things are on the page: pictures of pages, and boxes around sentences."""
import io
import threading

import pypdfium2 as pdfium

LOCK = threading.Lock()  # PDFium can only do one thing at a time


def picture(path, number, width=1400):
    with LOCK:
        doc = pdfium.PdfDocument(path)
        try:
            page = doc[number - 1]
            image = page.render(scale=width / page.get_width()).to_pil().convert("RGB")
        finally:
            doc.close()
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def shapes(path):
    """Height of each page, when its width is 1."""
    with LOCK:
        doc = pdfium.PdfDocument(path)
        try:
            return [round(h / w, 4) for w, h in (doc.get_page_size(i) for i in range(len(doc)))]
        finally:
            doc.close()


def boxes(path, pages, sentences):
    """Boxes around each sentence, as parts of the page's width and height."""
    out = []
    with LOCK:
        doc = pdfium.PdfDocument(path)
        try:
            for s in sentences:
                before = sum(len(p) + 1 for p in pages[:s["page"] - 1])
                page = doc[s["page"] - 1]
                w, h = page.get_size()
                left, bottom, *_ = page.get_bbox()
                text = page.get_textpage()
                # Line breaks are two characters in the PDF and one in our text.
                raw = text.get_text_range()
                place = [i for i in range(len(raw)) if raw[i:i + 2] != "\r\n"]
                a, b = place[s["start"] - before], place[s["end"] - before - 1] + 1
                for i in range(text.count_rects(a, b - a)):
                    x1, y1, x2, y2 = text.get_rect(i)
                    out.append([round(v, 4) for v in (
                        (x1 - left) / w, 1 - (y2 - bottom) / h, (x2 - x1) / w, (y2 - y1) / h)])
        finally:
            doc.close()
    return out
