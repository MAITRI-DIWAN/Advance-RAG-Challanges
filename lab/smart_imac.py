"""Use Case 3 - Short visual document (Apple iMac Product Environmental Report, 11 pages).

Problem: the facts live in charts, small tables, icon call-outs and numbered endnotes - not in
paragraphs. Plain text extraction loses row/column relationships and the footnote caveats.

Each page is turned into several typed "elements", every one indexed separately:
  text      : paragraphs + stat call-outs. Vertically stacked blocks in the same column are merged
              so a card like "100%" + "of the packaging is fiber-based" becomes one fact.
  table     : PyMuPDF find_tables() / pdfplumber -> markdown + one sentence per row
              ("Sleep: 100V = 0.56W; 115V = 0.57W; 230V = 0.59W").
  row_view  : every visual line containing a number, rebuilt left->right with " | " between columns.
              Safety net for tables drawn without ruling lines ("Total product footprint | 346 kg CO2e").
  chart     : text labels inside the chart area grouped per bar/column
              ("Bar 1: 445 kg | Baseline emissions | Materials and process emissions ...").
  footnote  : endnotes parsed into {number: text}; superscript markers in the body are detected from
              font size and rewritten as [^18]; the note text is appended to every chunk citing it,
              so qualifiers ("tested with the 143W power adapter...") travel with the claim.
  vision    : (optional, --vision) free Groq Llama-4 vision model transcribes each rendered page.

Heading detection uses unstructured Title classification instead of font-size heuristics.
Retrieval: hybrid BM25 + dense; numeric questions boost table/row_view/chart/callout elements.
"""
import base64
import json
import os
import re
import time
from functools import lru_cache

import pymupdf as fitz  # PyMuPDF — still needed for charts, row_view, footnotes, tables (bbox)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .common import HybridRetriever, build_store, generate_answer
from .config import CACHE_DIR, SMART_COLLECTIONS, PDFS
from .pdf_utils import fix_text, page_blocks, row_view

COLL = SMART_COLLECTIONS[3]
DOC = "iMac Product Environmental Report"
VISION_CACHE = CACHE_DIR / "imac_vision.json"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- footnotes
def _endnote_pages(doc) -> list[int]:
    return [p.number for p in doc if "Endnotes" in p.get_text()]


def parse_endnotes(doc) -> dict[int, str]:
    text = ""
    for i in _endnote_pages(doc):
        for b in page_blocks(doc[i], mark_superscripts=True):
            if b["zone"] == "body" and b["text"].strip() != "Endnotes":
                text += b["text"] + "\n"
    text = text.split("©")[0]  # drop copyright footer

    def split(pattern):
        notes, expected, matches = {}, None, []
        for m in re.finditer(pattern, text, flags=re.M):
            if expected is None or int(m.group(1)) == expected:
                expected = int(m.group(1))
                matches.append(m)
                expected += 1
        for m, nxt in zip(matches, matches[1:] + [None]):
            body = text[m.end(): nxt.start() if nxt else len(text)]
            notes[int(m.group(1))] = fix_text(body.replace("\n", " "))
        return notes

    marked = split(r"\[\^(\d{1,2})\]\s*")
    plain = split("^(\\d{1,2})\\s*(?=[A-Z'\u2018\u2019])")  # superscripts not detected -> "18 Energy ..."
    return marked if len(marked) >= len(plain) else plain


def attach_footnotes(text: str, notes: dict[int, str], max_len: int = 450) -> str:
    refs = sorted({int(n) for n in re.findall(r"\[\^(\d{1,2})\]", text)})
    extra = [f"[^{n}] {notes[n][:max_len]}" for n in refs if n in notes]
    return text + ("\nFootnotes: " + " ".join(extra) if extra else "")


# ---------------------------------------------------------------- layout helpers
def _merge_stacked(blocks: list[dict], title_texts: set[str]) -> list[dict]:
    """Merge blocks stacked in the same column (stat cards / icon call-outs).
    Uses unstructured Title set instead of font-size heading detection."""
    out = []
    for b in blocks:
        if out:
            p = out[-1]
            px0, _, px1, py1 = p["bbox"]
            x0, y0, x1, y1 = b["bbox"]
            overlap = min(px1, x1) - max(px0, x0)
            same_col = overlap > 0.5 * min(px1 - px0, x1 - x0)
            b_is_title = _norm(b["text"]) in title_texts
            p_is_title = _norm(p["text"]) in title_texts
            if same_col and 0 <= y0 - py1 < 14 and not b_is_title and not p_is_title:
                p["text"] += " " + b["text"]
                p["bbox"] = (min(px0, x0), p["bbox"][1], max(px1, x1), y1)
                continue
        out.append(dict(b))
    return out


def _chart_text(page: fitz.Page) -> tuple[str, fitz.Rect | None]:
    """Group text spans inside the coloured-drawing area into columns (one column per bar).
    Returns (text, area) - area is used by the Lab UI to crop the chart as evidence."""
    rects = []
    for d in page.get_drawings():
        f = d.get("fill")
        if f and d.get("rect") and not all(c > 0.93 for c in f[:3]) and d["rect"].width < page.rect.width * 0.5:
            rects.append(d["rect"])
    if len(rects) < 6:
        return "", None
    area = fitz.Rect(rects[0])
    for r in rects[1:]:
        area |= r
    area = fitz.Rect(area.x0 - 10, area.y0 - 60, area.x1 + 10, area.y1 + 70)

    spans = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            txt = " ".join(s["text"].strip() for s in line["spans"] if s["text"].strip())
            r = fitz.Rect(line["bbox"])
            if txt and area.contains(r):
                spans.append(((r.x0 + r.x1) / 2, r.y0, txt))
    if len(spans) < 5:
        return "", None
    spans.sort()
    cols, cur = [], [spans[0]]
    for s in spans[1:]:
        if s[0] - cur[-1][0] > 45:
            cols.append(cur)
            cur = [s]
        else:
            cur.append(s)
    cols.append(cur)
    lines = []
    for i, col in enumerate(cols, 1):
        col.sort(key=lambda s: s[1])
        merged = []
        for _, _, t in col:
            if merged and not re.search(r"\d", t) and not re.search(r"\d", merged[-1]) and len(merged[-1]) < 30:
                merged[-1] += " " + t  # re-join wrapped labels "Materials" + "and process"
            else:
                merged.append(t)
        lines.append(f"Column {i}: " + " | ".join(merged))
    return fix_text("\n".join(lines)), area & page.rect


def _tables(page: fitz.Page, pdfplumber_page) -> list[tuple[list[list[str]], tuple | None]]:
    """Returns [(rows, bbox)] - bbox is None when the pdfplumber fallback found the table."""
    tables = []
    try:
        for t in page.find_tables().tables:
            tables.append((t.extract(), tuple(t.bbox)))
    except Exception:
        pass
    if not tables and pdfplumber_page is not None:
        try:
            tables = [(t, None) for t in pdfplumber_page.extract_tables()]
        except Exception:
            pass
    clean = []
    for t, bbox in tables:
        rows = [[fix_text(c or "").replace("\n", " ") for c in r] for r in t]
        rows = [r for r in rows if any(r)]
        if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
            clean.append((rows, bbox))
    return clean


def _table_text(rows: list[list[str]], title: str) -> str:
    header = rows[0]
    md = ["| " + " | ".join(r) + " |" for r in rows]
    md.insert(1, "|" + "---|" * len(header))
    sentences = []
    for r in rows[1:]:
        label = r[0] or "(row)"
        cells = [f"{h or 'value'} = {v}" for h, v in zip(header[1:], r[1:]) if v]
        sentences.append(f"{label}: " + "; ".join(cells))
    return f"Table: {title}\n" + "\n".join(md) + "\nRow by row:\n" + "\n".join(sentences)


# ---------------------------------------------------------------- vision (optional, Gemini Flash-Lite)
def vision_transcribe(doc) -> dict[str, str]:
    import google.generativeai as genai
    from PIL import Image
    import io

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing. Add it to .env (free at https://aistudio.google.com/apikey).")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(os.getenv("GEMINI_VISION_MODEL", "gemini-2.0-flash-lite"))

    cache = json.loads(VISION_CACHE.read_text(encoding="utf-8")) if VISION_CACHE.exists() else {}
    prompt = ("This is one page of Apple's iMac Product Environmental Report. Transcribe every fact on it as "
              "plain bullet points: all numbers with units and the label they belong to, every chart bar/segment "
              "with its value, every table row, every icon call-out, and footnote numbers. Do not interpret.")
    for page in doc:
        key = str(page.number + 1)
        if key in cache:
            continue
        img_bytes = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6)).tobytes("png")
        img = Image.open(io.BytesIO(img_bytes))
        resp = model.generate_content([prompt, img], generation_config={"temperature": 0})
        cache[key] = resp.text
        VISION_CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        time.sleep(2)  # stay inside free-tier rate limits
    return cache


# ---------------------------------------------------------------- build title sets from unstructured
def _build_title_sets(pdf_path) -> tuple[set[str], set[str]]:
    """Use unstructured to classify headings, replacing font-size heuristics."""
    from .parsing import partition_pdf
    elements = partition_pdf(str(pdf_path), strategy="fast")
    h1_titles, all_titles = set(), set()
    for el in elements:
        if el.category == "Title":
            nt = _norm(fix_text(el.text))
            depth = getattr(el.metadata, 'category_depth', None)
            if depth is None or depth <= 0:
                h1_titles.add(nt)
            all_titles.add(nt)
    return h1_titles, all_titles


# ---------------------------------------------------------------- build
def build_chunks(pdf_path=None, use_vision: bool = False) -> list[Document]:
    import pdfplumber

    path = pdf_path or PDFS[3]
    doc = fitz.open(path)
    notes = parse_endnotes(doc)
    endnote_pages = set(_endnote_pages(doc))
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100, separators=["\n", ". ", " "])
    plumber = pdfplumber.open(path)
    chunks: list[Document] = []

    # Unstructured for heading detection (replaces body_font_size + heading_level)
    h1_titles, all_titles = _build_title_sets(path)

    def add(text, page, kind, section, bbox=None):
        chunks.append(Document(page_content=text, metadata={
            "chunk_id": f"imac-{len(chunks)}", "page": page, "pages": str(page), "kind": kind, "section": section,
            "bbox": ",".join(f"{v:.1f}" for v in bbox) if bbox else ""}))

    for page in doc:
        pno = page.number + 1
        blocks = [b for b in page_blocks(page, mark_superscripts=True) if b["zone"] == "body"]
        blocks = _merge_stacked(blocks, all_titles)

        # Detect h1 using unstructured Title classification
        h1 = ""
        for b in blocks:
            if _norm(b["text"]) in h1_titles:
                h1 = b["text"]
                break
        title = h1.replace("\n", " ") or f"Page {pno}"

        # 1) text sections (by sub-heading using unstructured Title detection)
        if page.number not in endnote_pages:
            sections, h2, buf = [], "", []
            for b in blocks:
                text_n = _norm(b["text"])
                is_title = text_n in all_titles
                if is_title:
                    if buf:
                        sections.append((h2, buf))
                    is_h1 = text_n in h1_titles
                    h2, buf = ("" if is_h1 else b["text"].replace("\n", " ")), []
                else:
                    buf.append(b["text"].replace("\n", " "))
            if buf:
                sections.append((h2, buf))
            for h2, paras in sections:
                sec = f"{title} > {h2}" if h2 else title
                kind = "callout" if all(len(p) < 160 for p in paras) else "text"
                for piece in splitter.split_text("\n".join(paras)):
                    add(attach_footnotes(f"[{DOC} | p.{pno} | {sec}]\n{piece}", notes), pno, kind, sec)

        # 2) tables
        for rows, bbox in _tables(page, plumber.pages[page.number]):
            add(attach_footnotes(f"[{DOC} | p.{pno} | {title}]\n" + _table_text(rows, title), notes),
                pno, "table", title, bbox)

        # 3) row view of every numeric line (recovers table rows / chart labels)
        num_lines = [l for l in row_view(page) if re.search(r"\d", l) and not l.startswith(("iMac |", "©"))]
        if page.number in endnote_pages:  # endnote numbers handled separately; keep only the power table rows
            num_lines = [l for l in num_lines if re.search(r"\d\s*W\b|%|\bV\b", l)]
        for i in range(0, len(num_lines), 20):
            add(f"[{DOC} | p.{pno} | {title} | visual rows, ' | ' separates columns]\n" + "\n".join(num_lines[i:i + 20]),
                pno, "row_view", title)

        # 4) charts
        chart, area = _chart_text(page)
        if chart:
            add(attach_footnotes(f"[{DOC} | p.{pno} | {title} | CHART: labels grouped per bar/column, top to bottom]\n{chart}",
                                 notes), pno, "chart", title, tuple(area))

    # 5) footnotes as their own searchable elements
    for n, t in notes.items():
        for piece in splitter.split_text(t):
            add(f"[{DOC} | Endnote {n}]\n{piece}", min(endnote_pages) + 1 if endnote_pages else 0, "footnote", f"Endnote {n}")

    # 6) optional vision transcription
    if use_vision:
        for p, t in vision_transcribe(doc).items():
            for piece in splitter.split_text(t):
                add(f"[{DOC} | p.{p} | vision transcription of page image]\n{piece}", int(p), "vision", f"Page {p} image")
    return chunks


def ingest(use_vision: bool = False):
    chunks = build_chunks(use_vision=use_vision)
    build_store(COLL, chunks)
    return len(chunks)


# ---------------------------------------------------------------- query
NUMERIC = re.compile(r"how much|how many|what percent|percentage|total|\bkg\b|energy|footprint|watts?|\d", re.I)
VISUAL_KINDS = {"table": 1.35, "row_view": 1.25, "chart": 1.3, "callout": 1.2, "vision": 1.15}

EXTRA_RULES = """- Facts may come from tables (markdown or 'label: column = value'), visual rows ('A | B | C' = cells of
  one row), chart labels grouped per bar, call-outs, or footnotes. Read them carefully and keep units.
- When a number belongs to a specific configuration (e.g. "iMac (two ports) 256GB"), say so.
- If a footnote qualifies the claim, mention the qualifier in one short clause.
"""


@lru_cache(maxsize=1)
def _retriever():
    return HybridRetriever(COLL)


def retrieve(question: str, k: int = 8) -> list[Document]:
    boost = (lambda m: VISUAL_KINDS.get(m["kind"], 1.0)) if NUMERIC.search(question) else None
    # rerank=False: cross-encoder trained on prose under-rates table/chart chunks on this document
    return _retriever().search(question, k=k, boost=boost, rerank=False)


def ask(question: str, k: int = 8):
    docs = retrieve(question, k)
    contexts = [(f"page {d.metadata['page']} | {d.metadata['kind']} | {d.metadata['section']}", d.page_content) for d in docs]
    return generate_answer(question, contexts, EXTRA_RULES), docs
