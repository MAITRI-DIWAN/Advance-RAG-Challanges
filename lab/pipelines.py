"""One interface over the six pipelines (smart/naive x 3 documents) for the CLI, evaluator and app."""
import time

from . import naive, smart_gep, smart_gpo, smart_imac


def _src(d, label: str) -> dict:
    m = d.metadata
    return {"page": int(m.get("page", 0) or 0), "pages": str(m.get("pages", "")), "label": label,
            "kind": m.get("kind", "text"), "bbox": m.get("bbox", ""), "text": d.page_content, "meta": m}


def ask_smart(uc: int, question: str) -> dict:
    t0 = time.time()
    route = {}
    if uc == 1:
        answer, docs = smart_gpo.ask(question)
        sources = [_src(d, f"p.{d.metadata['pages']} | {d.metadata['section']}") for d in docs]
    elif uc == 2:
        answer, docs, route = smart_gep.ask(question)
        sources = [_src(d, f"{d.metadata['section_path']} | pp.{d.metadata['pages']}") for d in docs]
    else:
        answer, docs = smart_imac.ask(question)
        sources = [_src(d, f"p.{d.metadata['page']} | {d.metadata['kind']} | {d.metadata['section']}") for d in docs]
    return {"answer": answer, "sources": sources, "route": route, "seconds": round(time.time() - t0, 1)}


def ask_naive(uc: int, question: str) -> dict:
    t0 = time.time()
    answer, docs = naive.ask(uc, question)
    sources = [_src(d, f"p.{d.metadata['page']} | fixed 500-char chunk") for d in docs]
    return {"answer": answer, "sources": sources, "route": {}, "seconds": round(time.time() - t0, 1)}


def ingest_all(use_vision: bool = False, log=print) -> None:
    log(f"GPO   smart: {smart_gpo.ingest()} chunks | naive: {naive.ingest(1)} chunks")
    log(f"GEP   smart: {smart_gep.ingest(use_vision)} child chunks | naive: {naive.ingest(2)} chunks")
    log(f"iMac  smart: {smart_imac.ingest(use_vision)} elements | naive: {naive.ingest(3)} chunks")
    reset_caches()


def reset_caches() -> None:
    """Retrievers are cached per process; drop them after a re-ingest."""
    for f in (smart_gpo._retriever, smart_gep._retriever, smart_gep._parents, smart_imac._retriever, naive._store):
        f.cache_clear()
