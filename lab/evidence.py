"""Show WHERE an answer came from: render the source page region as a PNG with the matched text highlighted.

- chart / table elements (iMac) have a bbox -> crop exactly that chart/table.
- text chunks -> highlight numbers from the answer that also appear in the chunk; if none,
  highlight the chunk's opening words. The image is cropped around the highlights.
- Multi-page sources (e.g. "160-161") -> search all pages for best highlight match.
"""
import re

import pymupdf as fitz  # PyMuPDF

from .config import PDFS

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?\s*%?")


def _terms(answer: str, chunk: str) -> list[str]:
    body = chunk.split("\n", 1)[-1] if chunk.startswith("[") else chunk  # drop contextual header
    nums = {n.strip() for n in NUM.findall(answer) if len(n.strip().rstrip("%")) >= 2}
    terms = sorted((n for n in nums if n in body), key=len, reverse=True)
    if any(not re.fullmatch(r"(19|20)\d\d", t) for t in terms):  # years light up everywhere - drop if we can
        terms = [t for t in terms if not re.fullmatch(r"(19|20)\d\d", t)]
    if not terms:
        words = re.sub(r"\s+", " ", body).strip().split(" ")
        terms = [" ".join(words[:7])] if len(words) >= 4 else []
    return terms[:6]


def _page_range(source: dict) -> list[int]:
    """Extract all page numbers from source metadata. Returns 1-indexed page numbers."""
    pages_str = str(source.get("pages", "") or "")
    if "-" in pages_str:
        try:
            start, end = pages_str.split("-", 1)
            return list(range(int(start), int(end) + 1))
        except ValueError:
            pass
    page = source.get("page")
    return [int(page)] if page else []


def render(uc: int, source: dict, answer: str = "", zoom: float = 2.0) -> bytes | None:
    """PNG bytes of the evidence region for one retrieved source, or None if the page is unavailable."""
    if not PDFS[uc].exists() or not source.get("page"):
        return None
    doc = fitz.open(PDFS[uc])  # fresh copy: highlights are drawn in memory only, never saved
    mat = fitz.Matrix(zoom, zoom)

    # Get all pages this source spans
    page_nums = _page_range(source)
    if not page_nums:
        return None

    # bbox crop (iMac chart/table elements)
    if source.get("bbox"):
        p = source["page"]
        if p > len(doc):
            return None
        page = doc[p - 1]
        x0, y0, x1, y1 = map(float, source["bbox"].split(","))
        clip = fitz.Rect(x0 - 8, y0 - 8, x1 + 8, y1 + 8) & page.rect
        return page.get_pixmap(matrix=mat, clip=clip).tobytes("png")

    terms = _terms(answer, source.get("text", ""))

    # Search all pages in range for best highlight match
    best_page = None
    best_hits = []
    for pno in page_nums:
        if pno < 1 or pno > len(doc):
            continue
        page = doc[pno - 1]
        hits = []
        for t in terms:
            for r in page.search_for(t):
                hits.append(r)
        if len(hits) > len(best_hits):
            best_hits = hits
            best_page = page

    # Fallback to first page if no hits found on any page
    if best_page is None:
        pno = page_nums[0]
        if pno < 1 or pno > len(doc):
            return None
        best_page = doc[pno - 1]

    # Add highlight annotations on the chosen page
    for t in terms:
        for r in best_page.search_for(t):
            best_page.add_highlight_annot(r)

    if not best_hits:
        return best_page.get_pixmap(matrix=fitz.Matrix(1.2, 1.2)).tobytes("png")

    area = fitz.Rect(best_hits[0])
    for r in best_hits[1:]:
        area |= r
    clip = fitz.Rect(best_page.rect.x0, area.y0 - 120, best_page.rect.x1, area.y1 + 120) & best_page.rect
    return best_page.get_pixmap(matrix=mat, clip=clip).tobytes("png")
