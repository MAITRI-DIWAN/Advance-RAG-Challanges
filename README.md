# Document-Aware RAG Lab

The app takes three documents with three different shapes and runs each question through two pipelines side by side:

- **Simple RAG** — one generic pipeline for every document.
- **Smart RAG** — a pipeline built around how that document is laid out.

Both use the same LLM, the same prompt and the same questions. The only difference is how the document is parsed, chunked and retrieved. That makes it easy to see why document handling matters.

| Tab | Document | Shape | Skill shown |
|---|---|---|---|
| 1 | GPO 2018 Annual Report | Plain narrative text | Clean baseline RAG: exact facts, nothing invented |
| 2 | World Bank Global Economic Prospects, June 2026 | ~200 pages: chapters > sections > boxes, statistical appendix | Hierarchical chunking and section-aware retrieval |
| 3 | Apple iMac Product Environmental Report | Facts in charts, tables, call-outs and footnotes | Pulling numbers out of visual elements |

Every answer shows:

- a ✅/❌ against the expected facts;
- the sources it used;
- the **evidence on the PDF page**: the highlighted sentence, or the cropped chart or table;
- for GEP, the section the router searched (e.g. `Chapter 2: Regional Outlooks > South Asia`).

## Free stack

| Part | Tool | Cost |
|---|---|---|
| LLM | Groq `openai/gpt-oss-20b` | free API key |
| Vision (optional) | Groq `meta-llama/llama-4-scout-17b-16e-instruct` | free API key |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | runs locally |
| Vector DB | ChromaDB | runs locally |
| Keyword search | rank-bm25 | runs locally |
| PDF parsing | PyMuPDF and pdfplumber | runs locally |
| Orchestration and UI | LangChain and Streamlit | open source |

## Run it

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # then paste your free key from https://console.groq.com/keys
```

Put the three PDFs in `data\` with these exact names:

```
data\GPO-Anual-report.pdf
data\GEP-Jun-2026.pdf
data\iMac_PER_Oct2024.pdf
```

Then:

```powershell
python cli.py ingest            # build smart + naive indexes (add --vision to also read iMac page images)
streamlit run app.py            # open the Lab
```

Other commands:

```powershell
python cli.py eval              # score Simple vs Smart on the 9 questions (cached for the app's scoreboard)
python cli.py ask 2 "What is the growth outlook for South Asia?"          # smart pipeline
python cli.py ask 2 "What is the growth outlook for South Asia?" --naive  # simple pipeline
python cli.py inspect           # print the detected GEP chapter/section/box tree
```

## Simple RAG (the baseline)

This is a deliberately ordinary pipeline, and it is the same for all three documents ([lab/naive.py](lab/naive.py)):

1. Read the plain text of each page with `page.get_text()`. Running headers, page numbers and chart labels all stay in.
2. Split it into fixed 500-character chunks, ignoring sentences, sections, tables and charts.
3. Search with embeddings only and take the top 4 chunks. No keyword search and no metadata.

## Smart RAG: design reasoning per document

### 1. GPO Annual Report: baseline narrative ([lab/smart_gpo.py](lab/smart_gpo.py))

The problem is the noise that plain-text extraction adds:

- running headers and page numbers end up inside chunks;
- words hyphenated across lines get split (`pro-\ncurement`);
- ligatures come out wrong (`ﬁ`);
- fixed windows cut a fact in half.

What the smart pipeline does:

- **Layout-aware parsing.** It drops header and footer zones, rejoins hyphenated words and fixes ligatures.
- **Section detection by font size.** Every chunk gets a header such as `[GPO 2018 Annual Report | Section: ...]`.
- **Chunking by section.** Text is chunked per section across page breaks (900 characters, 150 overlap, split on paragraph or sentence boundaries), so a sentence that spans two pages stays whole.
- **Hybrid search.** BM25 finds exact tokens such as `166`, `FDsys` and `govinfo`. Embeddings find paraphrases. The two rankings are merged with Reciprocal Rank Fusion.
- **Strict prompt.** The model must answer only from the context, copy numbers exactly and cite `[p. X]`. Otherwise it must reply "I could not find this in the document."

### 2. World Bank GEP: long and structured ([lab/smart_gep.py](lab/smart_gep.py))

The problem is that every region and chapter uses the same wording, for example "growth is projected to slow to X percent". A plain similarity search returns whichever region's paragraph happens to be closest, so answers mix up regions.

What the smart pipeline does:

- **Builds a document tree.**
  - The chapter comes from the running page header (`CHAPTER 2`) or the chapter cover page.
  - h1 and h2 headings come from font size relative to the body text.
  - The region comes from a region heading in Chapter 2, or from a region named in a TABLE or FIGURE title.
  - Boxes come from `BOX 2.1` titles. Their content is isolated using the shaded rectangle drawn behind each box.
  - Forecast tables are rebuilt row by row, so a line like `EMDE SAR, GDP | 6.6 | 6.8 | ...` stays intact.
- **Parent/child (small-to-big) chunks.**
  - The search runs over 700-character children. Each child carries its full path, such as `[Chapter 2: Regional Outlooks > South Asia > Outlook]`.
  - The LLM reads the 3000-character parent section of each hit.
- **Query router.** Words in the question become metadata filters that apply to both Chroma and BM25:

  | In the question | Filter |
  |---|---|
  | "South Asia" | `region = South Asia` |
  | "Chapter 3" | `chapter = 3` |
  | "executive summary" | the executive-summary section |
  | "Box 1.1" | `box_id = 1.1` |

  Topic words with no explicit section (e.g. "sovereign debt") only boost the likely chapter softly. If a filter leaves fewer than 2 hits, the search falls back to the whole document.
- **Region comparison.** When a question names 2 or more regions, each region is searched separately, so one region can't crowd out the other. The answer is then written region by region.

### 3. Apple iMac Environmental Report: tables, charts and footnotes ([lab/smart_imac.py](lab/smart_imac.py))

The problem is that the numbers live in visual elements. Plain text extraction scrambles chart labels, so a number ends up next to the wrong label, or the answer comes from a nearby sentence instead of the chart.

What the smart pipeline does: every visual element becomes its own typed chunk.

| Kind | What it captures |
|---|---|
| `table` | `find_tables` (pdfplumber as fallback), stored as markdown plus one sentence per row (`Product use: share = 45%`) |
| `row_view` | words on the same baseline joined with ` \| `, which recovers rows in tables and charts that aren't real tables |
| `chart` | text inside the coloured-bar area, grouped into one column per bar |
| `callout` | short icon call-out blocks |
| `footnote` | endnotes parsed and **attached to the claims that cite them** (superscript markers are detected by font size) |
| `vision` (optional) | the free Groq vision model transcribes each page image once (cached) |

For numeric questions ("how much", "total", "%", "kg"), table, chart and row chunks get a higher ranking. Chart and table chunks also store their bounding box, so the Lab can crop the exact chart as evidence.

## Evaluation

The 9 use-case questions are in [lab/questions.json](lab/questions.json). Each question lists the facts the answer **must** contain; each group is any-of.

| Doc | Extra check |
|---|---|
| GEP | The South Asia answer must not mention other regions (no mixing). The smart pipeline's top sources must carry the expected chapter, region or executive-summary metadata. |
| iMac | At least one source must be a table, chart or row element, not just prose. |

`python cli.py eval`, or the sidebar button, runs both pipelines and saves `data/cache/eval_results.json`. The app shows the scoreboard from that file, e.g. "Smart 3/3 vs Simple 1/3".

## Project layout

```
app.py              Streamlit Lab (3 tabs, side-by-side, evidence, scoreboard)
cli.py              ingest / eval / ask / inspect
lab/config.py       paths, PDF names, collection names
lab/common.py       Groq LLM, MiniLM embeddings, Chroma, hybrid BM25+dense retriever, strict answer prompt
lab/pdf_utils.py    layout-aware block parsing, heading levels, row view, text clean-up
lab/smart_gpo.py    smart pipeline - narrative report
lab/smart_gep.py    smart pipeline - long structured report
lab/smart_imac.py   smart pipeline - visual elements
lab/naive.py        simple pipeline (same for all docs)
lab/pipelines.py    one interface over all six pipelines
lab/evidence.py     renders highlighted / cropped evidence from the PDF page
lab/evaluate.py     scoring
data/               put the PDFs here; data/cache holds chunks, vision cache, eval results
chroma_db/          vector indexes (created by ingest)
```

## Tuning tips

- **GEP sections look wrong.** Run `python cli.py inspect`. Heading detection uses font size relative to body text: the `big`/`small` thresholds in `heading_level` in [lab/pdf_utils.py](lab/pdf_utils.py).
- **Groq rate limits (free tier).** Evaluation pauses 2 seconds between calls, and the client retries automatically on 429.
- **The 20B model misses a detail.** Set `GROQ_MODEL=openai/gpt-oss-120b` in `.env`. It is also free, with lower rate limits.
