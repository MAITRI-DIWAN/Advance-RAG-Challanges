"""Document-Aware RAG Lab - Streamlit UI.

    streamlit run app.py

One tab per document. Each question runs through Simple RAG and Smart (document-aware) RAG
side by side, with a pass/fail mark, the section the smart router searched, and the evidence
cropped from the PDF page.
"""
import streamlit as st

from lab.config import CACHE_DIR, DOC_NAMES, DOC_SHAPES, NAIVE_COLLECTIONS, PDFS, SMART_COLLECTIONS

st.set_page_config(page_title="Document-Aware RAG Lab", layout="wide")

WHY = {
    1: {
        "hard": "Nothing exotic - but running headers, page numbers and hyphenation still pollute a naive index, "
                "and a fixed 500-char window can cut a fact in half.",
        "smart": "Layout-aware parsing (drop headers/footers, re-join hyphens) - sections detected by font size - "
                 "900/150 chunks on sentence boundaries - every chunk prefixed with its section title - "
                 "hybrid BM25 + vector search (exact numbers like '166' are found by BM25).",
    },
    2: {
        "hard": "200 pages where every region and chapter uses the same wording ('growth is projected to...'). "
                "A naive search returns whichever region's paragraph is closest - often the wrong one.",
        "smart": "Document tree (chapter > section > sub-section, boxes, forecast tables) - parent/child chunks "
                 "(search 700-char children, read 3000-char parents) - a query router turns 'South Asia', "
                 "'Chapter 3', 'executive summary' into metadata filters - region comparisons search each region "
                 "separately.",
    },
    3: {
        "hard": "Short, but the facts live in charts, tables, icon call-outs and footnotes. Plain text extraction "
                "scrambles chart labels and the numbers end up next to the wrong labels.",
        "smart": "Each visual element becomes its own chunk: tables (markdown + one sentence per row), "
                 "row view (words on one baseline joined with ' | '), chart labels grouped per bar, call-outs, "
                 "footnotes attached to the claims they qualify - numeric questions boost these element types.",
    },
}

EXTRA_EXAMPLES = {2: ["Compare the growth outlook for South Asia and Sub-Saharan Africa."]}


# ---------------------------------------------------------------- status helpers
def indexed(uc: int) -> bool:
    return all((CACHE_DIR / f"{c}.json").exists() for c in (SMART_COLLECTIONS[uc], NAIVE_COLLECTIONS[uc]))


def ready() -> list[str]:
    problems = [f"Missing PDF: data/{p.name}" for p in PDFS.values() if not p.exists()]
    if not all(indexed(uc) for uc in (1, 2, 3)):
        problems.append("Indexes not built yet - click 'Build indexes' in the sidebar.")
    return problems


@st.cache_resource(show_spinner="Loading embedding model and indexes...")
def lab():
    from lab import evaluate, evidence, pipelines
    return pipelines, evaluate, evidence


# ---------------------------------------------------------------- sidebar
problems = ready()
with st.sidebar:
    st.header("RAG Lab")
    st.caption("Free stack: Groq gpt-oss-120b - bge-small + MiniLM reranker (local) - Qdrant - LangChain - unstructured + PyMuPDF")
    for p in problems:
        st.warning(p)

    vision = st.checkbox("Also use Gemini vision on iMac + GEP figure pages", value=False,
                         help="Optional. Transcribes chart/figure page images once (cached). Requires GEMINI_API_KEY.")
    if st.button("Build indexes", use_container_width=True, disabled=any(p.startswith("Missing PDF") for p in problems)):
        pipelines, _, _ = lab()
        with st.status("Building indexes...", expanded=True) as s:
            pipelines.ingest_all(vision, log=st.write)
            s.update(label="Indexes built", state="complete")
        st.rerun()

    if st.button("Run full evaluation (9 questions x 2)", use_container_width=True, disabled=bool(problems)):
        _, evaluate, _ = lab()
        with st.status("Running both pipelines...", expanded=True) as s:
            try:
                evaluate.run(log=st.write)
                s.update(label="Evaluation done", state="complete")
            except RuntimeError as e:  # e.g. missing Groq key
                s.update(label=str(e), state="error")

    st.subheader("Scoreboard")
    if not problems or (CACHE_DIR / "eval_results.json").exists():
        from lab import evaluate as _ev
        for uc, sc in _ev.scoreboard().items():
            if sc["run"]:
                st.metric(DOC_NAMES[uc].split(" (")[0], f"Smart {sc['smart']}/{sc['total']}",
                          f"Simple {sc['naive']}/{sc['total']}", delta_color="off")
            else:
                st.caption(f"{DOC_NAMES[uc]}: not evaluated yet")


# ---------------------------------------------------------------- per-document tab
def route_badge(route: dict) -> str:
    if not route:
        return "searched in: whole document"
    if "compare" in route:
        return "compared separately: " + " vs ".join(route["compare"])
    parts = []
    if "chapter" in route:
        from lab.smart_gep import CHAPTERS
        parts.append(f"Chapter {route['chapter']}: {CHAPTERS.get(route['chapter'], '')}")
    for k in ("region", "h1_key", "box_id"):
        if k in route:
            parts.append({"h1_key": "", "box_id": "Box "}.get(k, "") + str(route[k]).title())
    return "searched in: " + " > ".join(parts)


def show_column(uc: int, title: str, res: dict, q: dict | None, smart: bool, evaluate, evidence):
    st.markdown(f"#### {title}")
    if q:
        ok, notes = evaluate.check_answer(q, res["answer"])
        st.markdown(("✅ **Correct**" if ok else "❌ **Wrong / incomplete**") + (f" - {'; '.join(notes)}" if notes else ""))
    st.info(res["answer"])
    if smart and uc == 2:
        st.caption(f"🧭 {route_badge(res['route'])}")
    if smart and q:
        r_ok, r_note = evaluate.check_retrieval(q, res["sources"])
        if r_ok is not None:
            st.caption(("✅ " if r_ok else "⚠️ ") + "retrieval: " + r_note)
    st.caption(f"{res['seconds']} s - {len(res['sources'])} sources")

    for i, s in enumerate(res["sources"]):
        with st.expander(f"Source {i + 1}: {s['label']}", expanded=i == 0):
            if i < 2:
                img = evidence.render(uc, s, res["answer"])
                if img:
                    st.image(img, caption=f"page {s['page']}" + (f" - {s['kind']} region" if s.get("bbox") else ""))
            st.text(s["text"][:1500])


def doc_tab(uc: int):
    st.subheader(DOC_NAMES[uc])
    st.caption(DOC_SHAPES[uc])
    c1, c2 = st.columns(2)
    c1.markdown(f"**Why simple RAG struggles**  \n{WHY[uc]['hard']}")
    c2.markdown(f"**What smart RAG does**  \n{WHY[uc]['smart']}")
    st.divider()

    from lab import evaluate as ev
    examples = [q["question"] for q in ev.questions(uc)] + EXTRA_EXAMPLES.get(uc, [])
    pick = st.selectbox("Example question", examples, key=f"pick{uc}")
    with st.form(f"form{uc}", border=False):  # form -> pressing Enter in the box also submits
        question = st.text_input("...or type your own", value=pick, key=f"q{uc}-{pick}")
        run = st.form_submit_button("Ask both pipelines", type="primary", disabled=bool(problems))
    if problems:
        st.caption("Disabled until the indexes are built - click 'Build indexes' in the sidebar.")

    state_key = f"res{uc}"
    if run and question.strip():
        pipelines, _, _ = lab()
        try:
            with st.spinner("Simple RAG..."):
                naive = pipelines.ask_naive(uc, question)
            with st.spinner("Smart RAG..."):
                smart = pipelines.ask_smart(uc, question)
            st.session_state[state_key] = (question, naive, smart)
        except RuntimeError as e:  # e.g. missing Groq key
            st.error(str(e))

    if state_key in st.session_state:
        question, naive, smart = st.session_state[state_key]
        _, evaluate, evidence = lab()
        q = evaluate.find(question)
        left, right = st.columns(2, gap="large")
        with left:
            show_column(uc, "Simple RAG", naive, q, False, evaluate, evidence)
        with right:
            show_column(uc, "Smart RAG", smart, q, True, evaluate, evidence)

    results = ev.load()
    rows = [(q, results[q["id"]]) for q in ev.questions(uc) if q["id"] in results]
    if rows:
        st.divider()
        st.markdown("**Last full evaluation**")
        st.dataframe([{
            "Question": q["question"],
            "Simple": "✅" if r["naive"]["pass"] else "❌",
            "Smart": "✅" if r["smart"]["pass"] else "❌",
            "Smart retrieval": r["smart"].get("retrieval_note", ""),
        } for q, r in rows], use_container_width=True, hide_index=True)


st.title("Document-Aware RAG Lab")
st.caption("Same LLM, same prompt, same questions - only the document handling differs.")
tabs = st.tabs([f"{i}. {DOC_NAMES[i].split(' (')[0]}" for i in (1, 2, 3)])
for uc, tab in zip((1, 2, 3), tabs):
    with tab:
        doc_tab(uc)
