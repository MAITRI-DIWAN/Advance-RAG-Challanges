"""Layout-aware PDF helpers built on PyMuPDF (font sizes, bold, positions, header/footer zones)."""
import re
from collections import Counter

import pymupdf as fitz  # PyMuPDF

HEADER_ZONE = 0.075  # top 7.5% of page
FOOTER_ZONE = 0.93   # bottom 7% of page


def fix_text(t: str) -> str:
    t = t.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl").replace("‑", "-")
    # Broken "Th" ligature seen in the World Bank PDF ("Ke global economy" -> "The global economy")
    for bad, good in [(r"\bKe\b", "The"), (r"\bKese\b", "These"), (r"\bKis\b", "This"), (r"\bKat\b", "That")]:
        t = re.sub(bad, good, t)
    t = re.sub(r"(?<=[a-z])-\s+(?=[a-z])", "", t)  # re-join words hyphenated at line end
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t)
    return t.strip()


def _is_superscript(span: dict, line_max: float) -> bool:
    txt = span["text"].strip()
    return bool(re.fullmatch(r"\d{1,2}(,\d{1,2})*", txt)) and (span["flags"] & 1 or span["size"] < 0.8 * line_max)


def page_blocks(page: fitz.Page, mark_superscripts: bool = False) -> list[dict]:
    """Return text blocks with dominant font size, bold flag, bbox and zone.

    mark_superscripts=True rewrites footnote markers as "[^18]" so they can be linked to endnotes.
    """
    out = []
    h = page.rect.height
    # Native content-stream order: for InDesign/Word exports this follows column reading order,
    # whereas sort=True would interleave the left and right columns of two-column pages.
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        lines, size_chars, bold_chars, total = [], Counter(), 0, 0
        for line in b["lines"]:
            line_max = max((s["size"] for s in line["spans"] if s["text"].strip()), default=0)
            parts = []
            for s in line["spans"]:
                txt = s["text"]
                if not txt.strip():
                    parts.append(txt)
                    continue
                if mark_superscripts and len(line["spans"]) > 1 and _is_superscript(s, line_max):
                    parts.append("".join(f"[^{n}]" for n in txt.strip().split(",")))
                    continue
                n = len(txt.strip())
                size_chars[round(s["size"], 1)] += n
                total += n
                if s["flags"] & 16 or "bold" in s["font"].lower() or "black" in s["font"].lower():
                    bold_chars += n
                parts.append(txt)
            lines.append("".join(parts))
        text = fix_text("\n".join(lines))
        if not text or total == 0:
            continue
        x0, y0, x1, y1 = b["bbox"]
        zone = "header" if y1 < h * HEADER_ZONE else "footer" if y0 > h * FOOTER_ZONE else "body"
        out.append({
            "text": text,
            "size": size_chars.most_common(1)[0][0],
            "bold": bold_chars / total > 0.6,
            "bbox": (x0, y0, x1, y1),
            "zone": zone,
            "page": page.number + 1,
        })
    return out


def row_view(page: fitz.Page, gap: float = 12.0) -> list[str]:
    """Rebuild visual rows: words with the same baseline joined left->right, big gaps become ' | '.

    Recovers table rows / chart label rows that block extraction splits apart, e.g.
    'Total product footprint | 346 kg CO2e' or 'Sleep | 0.56W | 0.57W | 0.59W'.
    """
    words = page.get_text("words")  # x0, y0, x1, y1, word, block, line, wno
    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows, cur, cur_y = [], [], None
    for w in words:
        yc = (w[1] + w[3]) / 2
        if cur_y is None or abs(yc - cur_y) <= 3:
            cur.append(w)
            cur_y = yc if cur_y is None else cur_y
        else:
            rows.append(cur)
            cur, cur_y = [w], yc
    if cur:
        rows.append(cur)
    lines = []
    for r in rows:
        r.sort(key=lambda w: w[0])
        s, prev_x1 = "", None
        for w in r:
            if prev_x1 is not None:
                s += " | " if w[0] - prev_x1 > gap else " "
            s += w[4]
            prev_x1 = w[2]
        lines.append(fix_text(s))
    return lines
