"""Use Case 1 - Plain-text business report (GPO 2018 Annual Report). The baseline RAG.

Pipeline
  1. Parse   : unstructured partition_pdf classifies elements (Title, NarrativeText, Header, Footer).
  2. Structure: Title elements -> section boundaries; headers/footers dropped automatically.
  3. Chunk   : sections concatenated across page breaks, then RecursiveCharacterTextSplitter 900/150
               on paragraph > sentence boundaries.
  4. Context : each chunk prefixed "[GPO 2018 Annual Report | Section: ...]" (contextual chunk header).
  5. Retrieve: hybrid dense (MiniLM) + BM25, RRF fusion, top-6.
  6. Answer  : Groq Llama with strict "only from context + cite page" prompt.
"""
from bisect import bisect_right
from functools import lru_cache

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .common import HybridRetriever, build_store, generate_answer
from .config import SMART_COLLECTIONS, PDFS
from .pdf_utils import fix_text

COLL = SMART_COLLECTIONS[1]
DOC_NAME = "GPO 2018 Annual Report"


def _sections(pdf_path=None):
    from .parsing import partition_pdf
    elements = partition_pdf(str(pdf_path or PDFS[1]), strategy="fast")
    sections, cur = [], {"title": "Front matter", "text": "", "offsets": [], "pages": []}

    def flush():
        if cur["text"].strip():
            sections.append(dict(cur))

    for el in elements:
        pno = el.metadata.page_number or 1
        # Skip running headers, footers, and page numbers
        if el.category in ("Header", "Footer", "PageNumber"):
            continue
        text = fix_text(el.text)
        if not text or text.isdigit():
            continue
        # Title elements mark section boundaries
        if el.category == "Title":
            flush()
            cur = {"title": text, "text": "", "offsets": [], "pages": []}
            continue
        cur["offsets"].append(len(cur["text"]))
        cur["pages"].append(pno)
        cur["text"] += text + "\n\n"

    flush()
    return sections


def build_chunks(pdf_path=None) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900, chunk_overlap=150, separators=["\n\n", "\n", ". ", "; ", " "], add_start_index=True
    )
    chunks = []
    for sec in _sections(pdf_path):
        for d in splitter.create_documents([sec["text"]]):
            start = d.metadata["start_index"]
            i0 = max(0, bisect_right(sec["offsets"], start) - 1)
            i1 = max(0, bisect_right(sec["offsets"], start + len(d.page_content)) - 1)
            p0 = sec["pages"][i0] if sec["pages"] else 1
            p1 = sec["pages"][i1] if sec["pages"] else 1
            chunks.append(Document(
                page_content=f"[{DOC_NAME} | Section: {sec['title']}]\n{d.page_content}",
                metadata={
                    "chunk_id": f"gpo-{len(chunks)}",
                    "section": sec["title"],
                    "page": p0,
                    "pages": f"{p0}" if p0 == p1 else f"{p0}-{p1}",
                },
            ))
    return chunks


def ingest():
    chunks = build_chunks()
    build_store(COLL, chunks)
    return len(chunks)


@lru_cache(maxsize=1)
def _retriever():
    return HybridRetriever(COLL)


def retrieve(question: str, k: int = 6) -> list[Document]:
    return _retriever().search(question, k=k)


def ask(question: str, k: int = 6):
    docs = retrieve(question, k)
    contexts = [(f"page {d.metadata['pages']} | {d.metadata['section']}", d.page_content) for d in docs]
    return generate_answer(question, contexts), docs
