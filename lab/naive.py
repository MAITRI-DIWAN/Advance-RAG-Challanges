"""Simple / naive RAG - the "before" column of the Lab.

Same pipeline for all three documents, on purpose:
  - unstructured partition_pdf with fast strategy (basic extraction, no layout intelligence)
  - fixed 500-character chunks with no regard for sentences, sections, tables or charts
  - vector-only search (MiniLM), top-4, no metadata, no filters
  - same LLM + same strict system prompt as the smart pipelines, so the only difference is retrieval
"""
from functools import lru_cache

from langchain_core.documents import Document

from .common import build_store, generate_answer, load_store
from .config import NAIVE_COLLECTIONS, PDFS

CHUNK, OVERLAP, TOP_K = 500, 50, 4


def build_chunks(uc: int) -> list[Document]:
    from .parsing import partition_pdf
    elements = partition_pdf(str(PDFS[uc]), strategy="fast")
    # Group text by page, preserving page-level boundaries
    pages: dict[int, str] = {}
    for el in elements:
        pno = el.metadata.page_number or 1
        pages.setdefault(pno, "")
        pages[pno] += el.text + "\n"

    chunks = []
    for pno, text in sorted(pages.items()):
        for start in range(0, max(len(text), 1), CHUNK - OVERLAP):
            piece = text[start:start + CHUNK].strip()
            if piece:
                chunks.append(Document(page_content=piece, metadata={
                    "chunk_id": f"naive{uc}-{len(chunks)}", "page": pno, "pages": str(pno)}))
    return chunks


def ingest(uc: int) -> int:
    chunks = build_chunks(uc)
    build_store(NAIVE_COLLECTIONS[uc], chunks)
    return len(chunks)


@lru_cache(maxsize=3)
def _store(uc: int):
    return load_store(NAIVE_COLLECTIONS[uc])


def retrieve(uc: int, question: str, k: int = TOP_K) -> list[Document]:
    return _store(uc).similarity_search(question, k=k)


def ask(uc: int, question: str):
    docs = retrieve(uc, question)
    contexts = [(f"page {d.metadata['page']}", d.page_content) for d in docs]
    return generate_answer(question, contexts), docs
