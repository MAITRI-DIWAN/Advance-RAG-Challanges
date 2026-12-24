"""Lightweight PDF element extraction using pdfminer.six.

Replaces unstructured's partition_pdf (which pulls in onnx/inference deps) with direct
pdfminer usage. Classifies text blocks as Title, NarrativeText, Header, Footer, etc.
based on font size relative to the document's body text size — the same heuristic
unstructured uses internally for strategy="fast".
"""
import re
from collections import Counter
from dataclasses import dataclass, field

from pdfminer.high_level import extract_pages
from pdfminer.layout import LAParams, LTChar, LTTextBox, LTTextLine


@dataclass
class ElementMetadata:
    page_number: int = 0
    category_depth: int | None = None


@dataclass
class Element:
    text: str = ""
    category: str = "NarrativeText"
    metadata: ElementMetadata = field(default_factory=ElementMetadata)


# Zone thresholds (fraction of page height)
_HEADER_ZONE = 0.075
_FOOTER_ZONE = 0.93


def _dominant_size(obj) -> float:
    """Most common font size in a text object, weighted by character count."""
    sizes: Counter[float] = Counter()
    for line in obj:
        if isinstance(line, LTTextLine):
            for char in line:
                if isinstance(char, LTChar) and char.get_text().strip():
                    sizes[round(char.size, 1)] += 1
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _body_font_size(pages_sample: list) -> float:
    """Body text = most common font size across sampled pages."""
    sizes: Counter[float] = Counter()
    for page in pages_sample:
        h = page.height
        for obj in page:
            if isinstance(obj, LTTextBox):
                y_mid = (obj.y0 + obj.y1) / 2
                if h * _HEADER_ZONE < (h - y_mid) < h * _FOOTER_ZONE:  # body zone
                    s = _dominant_size(obj)
                    sizes[s] += len(obj.get_text().strip())
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _classify(text: str, font_size: float, body_size: float, y_frac: float, page_height: float) -> tuple[str, int | None]:
    """Classify a text block into an element category.
    Returns (category, depth) where depth is for Title elements."""
    text_stripped = text.strip()

    # Zone-based classification
    if y_frac < _HEADER_ZONE:
        return "Header", None
    if y_frac > _FOOTER_ZONE:
        return "Footer", None

    # Page numbers
    if re.fullmatch(r"\d{1,4}", text_stripped):
        return "PageNumber", None

    # Title detection by font size (same heuristic as the removed heading_level)
    if len(text_stripped) <= 110 and text_stripped.count("\n") <= 2:
        if not (text_stripped.rstrip().endswith((".", ",", ";")) and len(text_stripped) > 40):
            if not (re.search(r"\d", text_stripped) and len(text_stripped) < 20):
                if font_size >= body_size + 5.0:
                    return "Title", 0  # major heading
                if font_size >= body_size + 1.5:
                    return "Title", 1  # sub heading

    # Table/figure captions
    if re.match(r"(TABLE|FIGURE|Table|Figure)\s+[A-Z]?\d", text_stripped):
        return "FigureCaption", None

    return "NarrativeText", None


def partition_pdf(filename: str, **kwargs) -> list[Element]:
    """Extract and classify PDF elements using pdfminer.six.

    Drop-in replacement for unstructured.partition.pdf.partition_pdf with strategy="fast".
    Returns Element objects with .text, .category, and .metadata (page_number, category_depth).
    """
    laparams = LAParams(line_margin=0.5, word_margin=0.1, boxes_flow=0.5)
    pages = list(extract_pages(filename, laparams=laparams))

    # Sample pages to determine body font size
    step = max(1, len(pages) // 60)
    sample = [pages[i] for i in range(0, len(pages), step)]
    body_size = _body_font_size(sample)

    elements = []
    for page_num, page in enumerate(pages, 1):
        h = page.height
        text_boxes = [obj for obj in page if isinstance(obj, LTTextBox)]
        # Sort top-to-bottom, left-to-right (pdfminer y-axis is bottom-up)
        text_boxes.sort(key=lambda b: (-b.y1, b.x0))

        for box in text_boxes:
            text = box.get_text().strip()
            if not text:
                continue
            font_size = _dominant_size(box)
            # y_frac: position from top of page (0=top, 1=bottom)
            y_frac = 1.0 - (box.y1 / h) if h > 0 else 0.5
            category, depth = _classify(text, font_size, body_size, y_frac, h)
            elements.append(Element(
                text=text,
                category=category,
                metadata=ElementMetadata(page_number=page_num, category_depth=depth),
            ))

    return elements
