"""Use Case 2 - Long structured report (World Bank Global Economic Prospects, June 2026, 200 pages).

Problem: many sections talk about the same thing ("growth is projected to slow...") for different
regions/chapters. Plain fixed-size chunking returns a random region's paragraph.

Pipeline
  1. Structure parsing (document tree)
       chapter  <- running page header "CHAPTER 2" / chapter cover pages
       h1 / h2  <- unstructured Title element classification (replaces font-size heuristics)
       region   <- h1 that is a region name (Chapter 2) or a region named in a table/figure title
       box      <- "BOX 1.1 ..." titles; box content isolated using the shaded box rectangle
  2. Hierarchical (parent-child / small-to-big) chunking
       parent = one section (<= 3000 chars window), child = 700-char chunk used for search.
       Every child carries the full path "[Chapter 2: Regional Outlooks > South Asia > Outlook]".
       Forecast tables are rebuilt row-by-row and stored as extra children of their section.
       Figure/chart text labels are extracted spatially and stored as "chart" kind chunks.
  3. Section-aware retrieval
       Query router -> metadata filter (chapter N / region / executive summary / box) in Chroma + BM25.
       Soft topic boost when no explicit section is named. Hybrid search on children,
       then expand to their parent sections (top 3) so the LLM sees the whole section, not fragments.
  4. Answer with section labels in context + rule "never mix regions/chapters".
"""
import json
import os
import re
import time
from functools import lru_cache

import pymupdf as fitz  # PyMuPDF — still needed for box rectangle detection and forecast table row view
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .common import HybridRetriever, build_store, generate_answer, load_docs, save_docs
from .config import SMART_COLLECTIONS, PDFS, CACHE_DIR
from .pdf_utils import fix_text, page_blocks, row_view

VISION_CACHE = CACHE_DIR / "gep_vision.json"

COLL = SMART_COLLECTIONS[2]
PARENTS = COLL + "_parents"

CHAPTERS = {
    0: "Front matter",
    1: "Global Outlook",
    2: "Regional Outlooks",
    3: "A Rising Challenge: Sovereign Debt Levels and Interest Rates in EMDEs",
    4: "Navigating Volatility: Fiscal Policy and Commodity Price Swings",
    5: "Statistical Appendix",
    6: "Selected Topics",
}

# Order matters: more specific names first.
REGIONS = {
    "Middle East, North Africa, Afghanistan, and Pakistan": ["middle east, north africa", "middle east", "north africa", "mna"],
    "Sub-Saharan Africa": ["sub-saharan africa", "sub-saharan", "ssa"],
    "East Asia and Pacific": ["east asia and pacific", "east asia", "eap"],
    "Europe and Central Asia": ["europe and central asia", "central asia", "eca"],
    "Latin America and the Caribbean": ["latin america and the caribbean", "latin america", "caribbean", "lac"],
    "South Asia": ["south asia", "sar"],
}

# Soft routing when the user names a topic but not a chapter.
TOPIC_BOOST = {
    3: ["sovereign debt", "interest rate", "spread", "bond yield", "hidden debt", "borrowing cost"],
    4: ["commodity exporter", "fiscal rule", "sovereign wealth fund", "procyclical", "commodity price cycle"],
    2: ["region", "regional"],
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _regions_in(text: str) -> list[str]:
    """All regions named in the text, in order of first mention."""
    t = text.lower()
    found = []
    for name, aliases in REGIONS.items():
        pos = [m.start() for a in aliases for m in re.finditer(rf"(?<![a-z]){re.escape(a)}(?![a-z])", t)]
        if pos:
            found.append((min(pos), name))
    return [n for _, n in sorted(found)]


def _region_in(text: str) -> str:
    r = _regions_in(text)
    return r[0] if r else ""


def _chapter_from_page(blocks: list[dict]) -> int | None:
    header = "".join(b["text"] for b in blocks if b["zone"] == "header")
    body = " ".join(b["text"] for b in blocks if b["zone"] == "body")
    candidates = [re.sub(r"\s", "", header).upper()]
    if len(body) < 150:  # chapter cover page: "CHAPTER 2 REGIONAL OUTLOOKS"
        candidates.append(re.sub(r"\s", "", body).upper())
    for c in candidates:
        if m := re.search(r"CHAPTER(\d)", c):
            return int(m.group(1))
        if "STATISTICALAPPENDIX" in c:
            return 5
        if "SELECTEDTOPICS" in c:
            return 6
    return None


def _box_rect(page: fitz.Page, title_bbox) -> fitz.Rect:
    """Boxes sit on a shaded rectangle: find the largest filled rect containing the BOX title."""
    t = fitz.Rect(title_bbox)
    best = None
    for d in page.get_drawings():
        r = d.get("rect")
        if d.get("fill") and r and r.contains(t) and r.width > page.rect.width * 0.5:
            if best is None or r.get_area() > best.get_area():
                best = r
    return best or page.rect


def _build_title_sets(pdf_path) -> tuple[set[str], set[str], set[str]]:
    """Use unstructured to classify Title elements, replacing font-size heading heuristics."""
    from .parsing import partition_pdf
    elements = partition_pdf(str(pdf_path), strategy="fast")
    h1_titles, h2_titles, meaningful = set(), set(), set()
    for el in elements:
        nt = _norm(fix_text(el.text))
        if el.category == "Title":
            depth = getattr(el.metadata, 'category_depth', None)
            if depth is not None and depth >= 2:
                h2_titles.add(nt)
            else:
                h1_titles.add(nt)
        if el.category in ("Title", "NarrativeText", "ListItem", "Table", "FigureCaption"):
            meaningful.add(nt)
    return h1_titles, h2_titles, meaningful


def _figure_pages(doc) -> set[int]:
    """Return set of 0-indexed page numbers that contain FIGURE captions."""
    pages = set()
    for i in range(len(doc)):
        text = doc[i].get_text()
        if re.search(r"FIGURE\s+[A-Z]?\d", text):
            pages.add(i)
    return pages


def vision_transcribe(doc, figure_pages: set[int] | None = None) -> dict[str, str]:
    """Use Gemini vision to transcribe figure pages that contain chart images.

    Only processes pages with FIGURE captions and embedded images (raster charts).
    Returns {page_number_str: transcription_text}.
    """
    import google.generativeai as genai
    from PIL import Image
    import io

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing. Add it to .env (free at https://aistudio.google.com/apikey).")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(os.getenv("GEMINI_VISION_MODEL", "gemini-2.0-flash-lite"))

    cache = json.loads(VISION_CACHE.read_text(encoding="utf-8")) if VISION_CACHE.exists() else {}
    if figure_pages is None:
        figure_pages = _figure_pages(doc)

    prompt = (
        "This is one page from the World Bank Global Economic Prospects report (June 2026). "
        "It contains charts/figures with bar graphs, line graphs, or data panels. "
        "Transcribe every data point visible in the charts: "
        "- For bar charts: each bar's label and approximate value (read from the axis) "
        "- For line charts: key data points, trends, and years "
        "- For grouped/stacked bars: each segment with its label and value "
        "- Include axis labels, legend entries, panel titles (A, B, C, etc.) "
        "- Include any diamond/dot markers and their values "
        "Format as structured bullet points. Be precise with numbers."
    )

    for page_idx in sorted(figure_pages):
        page = doc[page_idx]
        key = str(page_idx + 1)
        if key in cache:
            continue
        # Only process pages with embedded images (raster charts)
        if len(page.get_images(full=True)) < 1:
            continue
        img_bytes = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8)).tobytes("png")
        img = Image.open(io.BytesIO(img_bytes))
        try:
            resp = model.generate_content([prompt, img], generation_config={"temperature": 0})
            cache[key] = resp.text
            VISION_CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            time.sleep(2)  # stay inside free-tier rate limits
        except Exception as e:
            print(f"Vision failed on page {key}: {e}")
    return cache


def _chart_text(page: fitz.Page) -> list[tuple[str, fitz.Rect]]:
    """Extract text labels from chart drawing areas on a page.

    GEP pages can have multiple side-by-side chart panels (e.g. FIGURE B1.2.2 A-F).
    Returns a list of (text, area) tuples — one per detected chart panel.
    """
    # Collect coloured filled rectangles (bars, segments) — skip near-white backgrounds
    rects = []
    for d in page.get_drawings():
        f = d.get("fill")
        if f and d.get("rect") and not all(c > 0.93 for c in f[:3]):
            r = d["rect"]
            if r.width < page.rect.width * 0.6 and r.height < page.rect.height * 0.5:
                rects.append(r)
    if len(rects) < 4:
        return []

    # Cluster rects into chart panels by horizontal proximity
    rects.sort(key=lambda r: r.x0)
    panels = [[rects[0]]]
    for r in rects[1:]:
        if r.x0 - panels[-1][-1].x1 > 80:
            panels.append([r])
        else:
            panels[-1].append(r)

    results = []
    for panel_rects in panels:
        if len(panel_rects) < 3:
            continue
        area = fitz.Rect(panel_rects[0])
        for r in panel_rects[1:]:
            area |= r
        # Expand to capture axis labels and title above/below
        area = fitz.Rect(area.x0 - 15, area.y0 - 70, area.x1 + 15, area.y1 + 80)
        area &= page.rect  # clamp to page

        spans = []
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                txt = " ".join(s["text"].strip() for s in line["spans"] if s["text"].strip())
                r = fitz.Rect(line["bbox"])
                if txt and area.contains(r):
                    spans.append(((r.x0 + r.x1) / 2, r.y0, txt))
        if len(spans) < 3:
            continue

        # Group spans into columns by x-center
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
                    merged[-1] += " " + t
                else:
                    merged.append(t)
            lines.append(f"Column {i}: " + " | ".join(merged))

        if lines:
            results.append((fix_text("\n".join(lines)), area))
    return results


def _extract_tables(page: fitz.Page) -> list[tuple[str, str]]:
    """Extract tables from page using PyMuPDF find_tables. Returns [(markdown_text, title)]."""
    results = []
    try:
        for t in page.find_tables().tables:
            rows = t.extract()
            rows = [[fix_text(c or "").replace("\n", " ") for c in r] for r in rows]
            rows = [r for r in rows if any(r)]
            if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                header = rows[0]
                md = ["| " + " | ".join(r) + " |" for r in rows]
                md.insert(1, "|" + "---|" * len(header))
                # Row-by-row natural language for better search matching
                sentences = []
                for r in rows[1:]:
                    label = r[0] or "(row)"
                    cells = [f"{h or 'value'} = {v}" for h, v in zip(header[1:], r[1:]) if v]
                    if cells:
                        sentences.append(f"{label}: " + "; ".join(cells))
                text = "\n".join(md) + "\nRow by row:\n" + "\n".join(sentences)
                results.append((text, ""))
    except Exception:
        pass
    return results


def parse_structure(pdf_path=None) -> list[dict]:
    """Walk the PDF and return content units: {text, page, chapter, h1, h2, box, region, kind}."""
    path = pdf_path or PDFS[2]
    doc = fitz.open(path)

    # Unstructured for element type classification (replaces body_font_size + heading_level)
    h1_titles, h2_titles, meaningful = _build_title_sets(path)
    all_titles = h1_titles | h2_titles

    units = []
    chapter, h1, h2 = 0, "", ""
    box_title = ""

    for page in doc:
        blocks = page_blocks(page)
        ch = _chapter_from_page(blocks)
        if ch is not None and ch != chapter:
            chapter, h1, h2 = ch, "", ""

        # Box on this page?
        box_rect, page_box = None, ""
        for b in blocks:
            if m := re.match(r"BOX\s+(\d+\.\d+)\s*(.*)", b["text"].replace("\n", " ")):
                title = re.sub(r"\s*\(continued\)\s*$", "", m.group(2)).strip()
                page_box = f"Box {m.group(1)}: {title}" if title else f"Box {m.group(1)}"
                if not title and box_title.startswith(f"Box {m.group(1)}"):
                    page_box = box_title
                box_title = page_box
                box_rect = _box_rect(page, b["bbox"])
                break
        box_h = ""

        table_title = ""
        for b in blocks:
            if b["zone"] != "body":
                continue
            text = _norm(b["text"])
            in_box = box_rect is not None and fitz.Rect(b["bbox"]).intersects(box_rect) and \
                fitz.Rect(b["bbox"]).y0 >= box_rect.y0 - 2 and fitz.Rect(b["bbox"]).y1 <= box_rect.y1 + 2
            if text.startswith("BOX "):
                # title line may share a block with the box body text - keep the body
                rest = b["text"].split("\n", 1)
                if len(rest) < 2 or len(rest[1]) < 40:
                    continue
                text = _norm(rest[1])
            # Drop axis labels / tick numbers (short text, mostly digits, not classified as meaningful)
            text_n = _norm(text)
            if text_n not in meaningful and (len(text) < 40 or sum(c.isdigit() for c in text) > 0.3 * len(text)):
                continue
            if re.match(r"(TABLE|FIGURE)\s+[A-Z]?\d", text):
                table_title = text if text.startswith("TABLE") else table_title

            # Heading detection using unstructured Title classification
            is_h1 = text_n in h1_titles
            is_h2 = text_n in h2_titles
            is_title = is_h1 or is_h2
            is_region_heading = chapter == 2 and text in REGIONS
            if (is_title or is_region_heading) and not text.startswith(("TABLE", "FIGURE")):
                if in_box:
                    box_h = text
                elif is_h1 or is_region_heading:
                    h1, h2 = text, ""
                else:
                    h2 = text
                continue
            region = ""
            if chapter == 2:
                region = h1 if h1 in REGIONS else _region_in(text) if text.startswith(("TABLE", "FIGURE")) else ""
            units.append({
                "text": text, "page": page.number + 1, "chapter": chapter,
                "h1": "" if in_box else h1, "h2": box_h if in_box else h2,
                "box": page_box if in_box else "", "region": region, "kind": "text",
            })

        # Forecast tables: rebuild rows visually so "EMDE SAR, GDP | 6.6 | 6.8 | 7.0 | 6.3" stays on one line
        if table_title:
            rows = [r for r in row_view(page) if sum(c.isdigit() for c in r) >= 3 or r.startswith("TABLE")]
            if rows:
                region = _region_in(table_title) if chapter == 2 else ""
                units.append({
                    "text": f"{table_title}\nColumns: 2023 | 2024 | 2025e | 2026f | 2027f | 2028f | revision 2026f | revision 2027f\n"
                            + "\n".join(rows),
                    "page": page.number + 1, "chapter": chapter, "h1": region or h1, "h2": table_title,
                    "box": "", "region": region or (h1 if h1 in REGIONS else ""), "kind": "table",
                })

        # Chart label extraction: group text spans inside coloured drawing areas
        figure_title = ""
        for b in blocks:
            if b["zone"] == "body" and re.match(r"FIGURE\s+[A-Z]?\d", _norm(b["text"])):
                figure_title = _norm(b["text"])
                break
        for chart_text, chart_area in _chart_text(page):
            if chart_text:
                region = _region_in(figure_title) if chapter == 2 and figure_title else ""
                title = figure_title or f"Chart on page {page.number + 1}"
                units.append({
                    "text": f"{title}\n[CHART: labels grouped per column, top to bottom]\n{chart_text}",
                    "page": page.number + 1, "chapter": chapter, "h1": region or h1, "h2": title,
                    "box": page_box if page_box else "", "region": region or (h1 if h1 in REGIONS else ""),
                    "kind": "chart",
                })

        # Structured table extraction (non-forecast tables: e.g. classification tables, data tables)
        for tbl_text, _ in _extract_tables(page):
            if tbl_text and not table_title:  # skip if already handled as forecast table
                region = _region_in(h1) if chapter == 2 else ""
                units.append({
                    "text": tbl_text, "page": page.number + 1, "chapter": chapter,
                    "h1": h1, "h2": h2, "box": page_box if page_box else "",
                    "region": region or (h1 if h1 in REGIONS else ""), "kind": "table",
                })

    return units


def section_path(u: dict) -> str:
    parts = [f"Chapter {u['chapter']}: {CHAPTERS[u['chapter']]}" if 0 < u["chapter"] < 5 else CHAPTERS[u["chapter"]]]
    if u["box"]:
        parts.append(u["box"])
    parts += [p for p in (u["h1"], u["h2"]) if p]
    return " > ".join(parts)


def build_chunks(pdf_path=None, use_vision: bool = False):
    path = pdf_path or PDFS[2]
    units = parse_structure(path)

    # Group consecutive units with the same path into sections (parents)
    sections = []
    for u in units:
        key = (section_path(u), u["region"], u["kind"])
        if sections and sections[-1]["key"] == key and u["kind"] == "text":
            sections[-1]["text"] += "\n" + u["text"]
            sections[-1]["page_end"] = u["page"]
        else:
            sections.append({"key": key, "unit": u, "text": u["text"], "page_start": u["page"], "page_end": u["page"]})

    parent_split = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200, separators=["\n", ". ", " "])
    child_split = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120, separators=["\n", ". ", "; ", " "])

    parents, children = [], []
    for s in sections:
        u, path_s = s["unit"], s["key"][0]
        if len(s["text"]) < 80 and u["kind"] == "text":
            continue  # captions / stray labels
        pages = f"{s['page_start']}" if s["page_start"] == s["page_end"] else f"{s['page_start']}-{s['page_end']}"
        meta = {
            "chapter": u["chapter"], "chapter_title": CHAPTERS[u["chapter"]], "h1": u["h1"], "h1_key": u["h1"].lower(),
            "h2": u["h2"], "box": u["box"], "box_id": (re.findall(r"\d+\.\d+", u["box"]) or [""])[0],
            "region": u["region"], "kind": u["kind"], "section_path": path_s, "page": s["page_start"], "pages": pages,
        }
        for ptext in parent_split.split_text(s["text"]):
            pid = f"gep-p{len(parents)}"
            parents.append(Document(page_content=ptext, metadata={**meta, "chunk_id": pid}))
            for ctext in (child_split.split_text(ptext) if u["kind"] == "text" else [ptext[:1500]]):
                children.append(Document(
                    page_content=f"[{path_s}]\n{ctext}",
                    metadata={**meta, "chunk_id": f"gep-c{len(children)}", "parent_id": pid},
                ))

    # Vision transcription of figure pages (optional, needs GEMINI_API_KEY)
    if use_vision:
        doc = fitz.open(path)
        fig_pages = _figure_pages(doc)
        for p_str, text in vision_transcribe(doc, fig_pages).items():
            pno = int(p_str)
            # Determine chapter from page context
            ch = 0
            for u in units:
                if u["page"] == pno:
                    ch = u["chapter"]
                    break
            for piece in parent_split.split_text(text):
                pid = f"gep-p{len(parents)}"
                vpath = f"Chapter {ch}: {CHAPTERS.get(ch, '')} > Figure on page {pno} (vision)"
                vmeta = {
                    "chapter": ch, "chapter_title": CHAPTERS.get(ch, ""), "h1": "", "h1_key": "",
                    "h2": f"Figure page {pno}", "box": "", "box_id": "",
                    "region": "", "kind": "vision", "section_path": vpath, "page": pno, "pages": str(pno),
                }
                parents.append(Document(page_content=piece, metadata={**vmeta, "chunk_id": pid}))
                for ctext in child_split.split_text(piece):
                    children.append(Document(
                        page_content=f"[{vpath}]\n{ctext}",
                        metadata={**vmeta, "chunk_id": f"gep-c{len(children)}", "parent_id": pid},
                    ))

    return parents, children


def ingest(use_vision: bool = False):
    parents, children = build_chunks(use_vision=use_vision)
    save_docs(PARENTS, parents)
    build_store(COLL, children)
    return len(children)


# ---------------------------------------------------------------- retrieval
def route(question: str) -> tuple[dict, int | None]:
    """Explicit section mentions -> hard metadata filter. Topic words -> soft chapter boost.
    Set GEP_LLM_ROUTING=1 in .env to use LLM-based routing (better country-to-region mapping)."""
    if os.environ.get("GEP_LLM_ROUTING") == "1":
        return _route_llm(question)
    return _route_rules(question)


def _route_rules(question: str) -> tuple[dict, int | None]:
    """Regex-based routing: fast, no LLM call, handles explicit mentions."""
    q = question.lower()
    where = {}
    if m := re.search(r"chapter\s*(\d)", q):
        where["chapter"] = int(m.group(1))
    if "executive summary" in q:
        where["h1_key"] = "executive summary"
    elif "foreword" in q:
        where["h1_key"] = "foreword"
    if m := re.search(r"\bbox\s*(\d+\.\d+)", q):
        where["box_id"] = m.group(1)
    if region := _region_in(q):
        where["region"] = region
        where.setdefault("chapter", 2)
    soft = None
    if "chapter" not in where:
        for ch, kws in TOPIC_BOOST.items():
            if any(k in q for k in kws):
                soft = ch
                break
    return where, soft


def _route_llm(question: str) -> tuple[dict, int | None]:
    """LLM-based routing: handles country-to-region mapping (e.g. Pakistan -> MENA, not South Asia).
    Only sets chapter filter when the question explicitly names one."""
    import json as _json
    from .common import get_llm

    region_list = list(REGIONS.keys())
    prompt = f"""Extract routing metadata from this question about the World Bank Global Economic Prospects report.

Regions (use EXACTLY one of these): {region_list}
Chapters: {_json.dumps(CHAPTERS)}

Rules:
- Only set "chapter" if the question EXPLICITLY says "chapter N"
- Set "region" if a region or a country in that region is mentioned
- Important: Pakistan is in "Middle East, North Africa, Afghanistan, and Pakistan" (NOT South Asia)
- Set "box_id" (e.g. "1.1") if a box number is mentioned
- Set "h1_key" to "executive summary" or "foreword" if mentioned

Question: {question}

Return ONLY a JSON object with applicable fields. Empty {{}} if no filters apply."""

    try:
        resp = get_llm().invoke([("human", prompt)]).content.strip()
        # Extract JSON from response (handle markdown code blocks)
        resp = re.sub(r"^```json\s*", "", resp)
        resp = re.sub(r"\s*```$", "", resp)
        where = _json.loads(resp)
        # Validate region
        if "region" in where and where["region"] not in REGIONS:
            del where["region"]
        if "region" in where:
            where.setdefault("chapter", 2)
    except Exception:
        return _route_rules(question)  # fall back to regex on any error

    soft = None
    if "chapter" not in where:
        q = question.lower()
        for ch, kws in TOPIC_BOOST.items():
            if any(k in q for k in kws):
                soft = ch
                break
    return where, soft


@lru_cache(maxsize=1)
def _retriever():
    return HybridRetriever(COLL)


@lru_cache(maxsize=1)
def _parents():
    return {d.metadata["chunk_id"]: d for d in load_docs(PARENTS)}


def _expand(children: list[Document], k_parents: int) -> list[Document]:
    """Small-to-big: map hit children to their parent sections (deduplicated, rank order kept)."""
    parents, seen = [], set()
    for c in children:
        pid = c.metadata["parent_id"]
        if pid not in seen:
            seen.add(pid)
            parents.append(_parents()[pid])
        if len(parents) == k_parents:
            break
    return parents


OVERVIEW = re.compile(r"what does .* say|summar|overview|main (finding|point|message|argument)|key (finding|message)", re.I)
SUMMARY_H1 = ("introduction", "summary", "main findings", "conclusion", "executive summary")


def _section_weight(m: dict, overview: bool) -> float:
    """Broad 'what does chapter X say' questions should be answered from the chapter's summary/introduction,
    not from whichever box, annex or reference list shares the most words with the question."""
    h1 = m["h1_key"]
    if h1.startswith("references"):
        return 0.3
    if not overview:
        return 1.0
    if h1.startswith("annex"):
        return 0.6
    is_abstract = h1 and h1 in CHAPTERS.get(m["chapter"], "").lower()  # chapter opening summary (title as heading)
    return 1.6 if is_abstract or h1 in SUMMARY_H1 else 1.0


def retrieve(question: str, k_children: int = 10, k_parents: int = 3):
    """Returns (parents, children, where). For 2+ regions, where = {"compare": [regions]}."""
    where, soft = route(question)
    overview = bool(OVERVIEW.search(question))
    numeric = any(w in question.lower() for w in ("growth", "forecast", "percent", "outlook", "projected"))
    visual = any(w in question.lower() for w in ("figure", "chart", "bar", "graph", "panel", "diagram",
                                                   "constraint", "obstacle", "adoption", "swf", "fiscal rule",
                                                   "fiscal council", "country risk", "geopolitical risk",
                                                   "financial development", "access to"))

    def boost(m):
        w = _section_weight(m, overview)
        if soft and m["chapter"] == soft:
            w *= 1.3
        if numeric and m["kind"] == "table":  # forecast questions: let the forecast table compete with prose
            w *= 1.15
        if visual and m["kind"] in ("chart", "vision"):  # chart/figure questions: boost chart/vision chunks
            w *= 1.4
        if visual and m["kind"] == "table":  # tables often accompany figures
            w *= 1.2
        return w

    regions = _regions_in(question)
    if len(regions) >= 2:
        # Region comparison: one filtered search per region so each region gets its own sections
        # instead of the stronger-matching region crowding the other out.
        parents, children = [], []
        for r in regions:
            hits = _retriever().search(question, k=k_children, where={"region": r, "chapter": 2}, boost=boost)
            children += hits
            parents += _expand(hits, 2)
        return parents, children, {"compare": regions}

    children = _retriever().search(question, k=k_children, where=where or None, boost=boost)
    if len(children) < 2 and where:  # router too strict -> fall back to whole document
        children = _retriever().search(question, k=k_children, boost=boost)
        where = {}
    return _expand(children, k_parents), children, where


EXTRA_RULES = """- Each source is labelled with its chapter/section path. The report covers many regions and chapters
  with similar wording: use ONLY sources whose section matches what the question asks about
  (e.g. a South Asia question -> South Asia sections only). Never mix numbers from different regions.
- For forecasts give the year with each number (e.g. "6.3 percent in 2026").
- If the question compares regions, answer region by region, each from its own sources only.
- Sources marked [CHART: ...] contain bar/column labels extracted from figures. Read them carefully —
  column labels map to bars left-to-right; values may include axis labels and category names.
- Sources containing table markdown (| ... |) have row-by-row summaries below. Use both for accuracy.
"""


def ask(question: str):
    parents, children, where = retrieve(question)
    contexts = [(f"{p.metadata['section_path']} | pages {p.metadata['pages']}", p.page_content) for p in parents]
    return generate_answer(question, contexts, EXTRA_RULES), parents, where


def inspect():
    """Print the detected document tree - use this to verify/tune heading detection."""
    last = None
    for u in parse_structure():
        path = (section_path(u), u["region"], u["kind"])
        if path != last:
            print(f"p.{u['page']:>3} | region={u['region'] or '-':<25} | {u['kind']:<5} | {path[0]}")
            last = path
