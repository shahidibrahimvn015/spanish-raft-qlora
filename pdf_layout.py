"""Layout-aware PDF text extraction (PyMuPDF).

For each page:
  1. take the text blocks with their position on the page,
  2. drop blocks inside tables or images, rotated text, and page headers/footers,
  3. keep only blocks that read like prose (flowchart labels, captions and titles fail this),
     and drop footnotes (text clearly smaller than the document's body text),
  4. drop bibliography entries (optional),
  5. order two-column pages as: whole left column, then whole right column.
"""
import re
from collections import Counter

import pymupdf

SENTENCE_END = re.compile(r"[.!?:;…](\s|$|[\"”»)\d])")
YEAR = re.compile(r"\b(19|20)\d{2}[a-z]?\b")


def _inside(block, areas, threshold=0.5):
    """True if more than `threshold` of the block lies inside any of the areas."""
    r = pymupdf.Rect(block)
    if r.is_empty:
        return False
    return any((r & a).get_area() / r.get_area() > threshold for a in areas)


def _excluded_areas(page):
    """Rectangles occupied by real tables (>= 2x2) and by pictures (not full-page backgrounds)."""
    areas = []
    for t in page.find_tables().tables:
        if t.row_count >= 2 and t.col_count >= 2:
            areas.append(pymupdf.Rect(t.bbox))
    page_area = page.rect.get_area()
    for img in page.get_image_info():
        r = pymupdf.Rect(img["bbox"]) & page.rect
        if r.get_area() < 0.8 * page_area:
            areas.append(r)
    return areas


def _lines_spans(block):
    for line in block["lines"]:
        if abs(line["dir"][0] - 1) <= 0.01:  # skip rotated / vertical text
            # superscript digits are footnote markers
            yield [s for s in line["spans"] if not (s["flags"] & 1 and s["text"].strip().isdigit())]


def _font_sizes(block):
    sizes = Counter()
    for spans in _lines_spans(block):
        for s in spans:
            sizes[round(s["size"])] += len(s["text"].strip())
    return sizes


def _body_size(doc):
    """Most common font size (by number of characters) in the document."""
    total = Counter()
    for page in doc:
        for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
            if block["type"] == 0:
                total.update(_font_sizes(block))
    return total.most_common(1)[0][0] if total else 0


def _block_text(block):
    """Join the lines of a block, repairing words hyphenated at line ends."""
    out = ""
    for spans in _lines_spans(block):
        s = "".join(span["text"] for span in spans).strip()
        if not s:
            continue
        if out.endswith(("-", "­")) and s[0].islower():
            out = out[:-1] + s
        else:
            out = f"{out} {s}" if out else s
    return re.sub(r"\s+", " ", out.replace("­", "")).strip()


def is_prose(text, min_words=8):
    """Paragraph or sentence, as opposed to a label, title, table cell or number list."""
    words = re.sub(r"(https?://|www\.)\S+", "", text).split()  # URLs don't count as words
    if len(words) < min_words:
        return False
    if re.match(r"(Tabla|Figura|Gr[áa]fico|Ilustraci[óo]n|Imagen|Cuadro|Fuente)\s*\d*\s*[.:]", text):
        return False  # captions
    if len(words) < 15 and not text.rstrip().endswith((".", "!", "?", ";", ":")):
        return False  # headings, table-of-contents lines
    visible = text.replace(" ", "")
    if sum(c.isalpha() for c in visible) / len(visible) < 0.7:
        return False
    if re.search(r"(\.\s?){6,}", text):  # table of contents dot leaders
        return False
    real_words = [w for w in words if len(w) > 1]
    if sum(w.isupper() for w in real_words) > 0.6 * len(words):  # all-caps headings
        return False
    # long text is kept even without punctuation (e.g. a paragraph continuing in the next column)
    return bool(SENTENCE_END.search(text)) or len(words) >= 20


def is_reference(text):
    """Bibliography entry, e.g. 'Autor, A. 2023. Título. Disponible en: https://...'."""
    low = text.lower()
    if "consultado por última vez" in low or "doi.org/" in low:
        return True
    if ("disponible en:" in low or "http" in low) and YEAR.search(text):
        return True
    return bool(re.match(r"^([^\w\s¿¡\"“(]{1,6}\s*\.\s*(19|20)\d{2}|[A-ZÁÉÍÓÚÑ][\w'’\-]+, (?:[A-Z]\.\s?)+.{0,120}?\b(19|20)\d{2}[a-z]?\.)", text))


def _reading_order(blocks, page_width):
    """Sort (rect, text) blocks. Full-width blocks split the page into horizontal bands; inside
    each band the left half is read completely before the right half."""
    mid = page_width / 2
    tol = page_width * 0.02

    def side(r):
        if r.x1 <= mid + tol:
            return 0
        if r.x0 >= mid - tol:
            return 1
        return None  # spans both halves

    ordered, band = [], []

    def flush():
        band.sort(key=lambda b: (side(b[0]), b[0].y0, b[0].x0))
        ordered.extend(band)
        band.clear()

    for b in sorted(blocks, key=lambda b: (b[0].y0, b[0].x0)):
        if side(b[0]) is None:
            flush()
            ordered.append(b)
        else:
            band.append(b)
    flush()
    return ordered


def page_text(page, keep_references=False, margin=0.06, body_size=0):
    """Return (text, stats) with the page's prose in reading order."""
    areas = _excluded_areas(page)
    height = page.rect.height
    stats = {"table_or_image": 0, "header_footer": 0, "not_prose": 0, "footnote": 0, "reference": 0, "kept": 0}
    kept = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        if block["type"] != 0:
            continue
        rect = pymupdf.Rect(block["bbox"])
        text = _block_text(block)
        if not text:
            continue
        if _inside(rect, areas):
            stats["table_or_image"] += 1
        elif (rect.y1 < height * margin or rect.y0 > height * (1 - margin)):
            stats["header_footer"] += 1
        elif not is_prose(text):
            stats["not_prose"] += 1
        elif is_reference(text) and not keep_references:
            stats["reference"] += 1
        elif (not is_reference(text) and
              _font_sizes(block).most_common(1)[0][0] < 0.8 * body_size):
            stats["footnote"] += 1
        else:
            stats["kept"] += 1
            kept.append((rect, text))
    return "\n\n".join(t for _, t in _reading_order(kept, page.rect.width)), stats


def extract_pages(pdf_path, keep_references=False):
    """Yield (page_number, text, stats) for every page (1-indexed); text may be empty."""
    with pymupdf.open(pdf_path) as doc:
        body = _body_size(doc)
        for number, page in enumerate(doc, start=1):
            text, stats = page_text(page, keep_references, body_size=body)
            yield number, text, stats
