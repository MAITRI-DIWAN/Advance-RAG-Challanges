"""Shared pieces: free LLM (Groq), local embeddings (bge-small), Qdrant store, hybrid retrieval with cross-encoder reranking, answering."""
import json
import os
import re
from functools import lru_cache

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from dotenv import load_dotenv
from langchain_core.documents import Document

from .config import CACHE_DIR, DB_DIR, EMBED_MODEL, RERANK_MODEL, ROOT

load_dotenv(ROOT / ".env")  # explicit path: works no matter which folder the app is started from


# ---------------------------------------------------------------- models
@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    # BAAI bge-small: runs locally on CPU, no API key, better than MiniLM on retrieval benchmarks.
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_reranker():
    """MiniLM cross-encoder: rereads (query, passage) pairs and scores relevance."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL)


@lru_cache(maxsize=1)
def get_llm():
    from langchain_groq import ChatGroq

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY missing. Copy .env.example to .env and add your free Groq key.")
    return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0, max_retries=3)


# ---------------------------------------------------------------- storage
@lru_cache(maxsize=1)
def get_client():
    """One Qdrant client for the whole process, persisted to disk."""
    from qdrant_client import QdrantClient

    DB_DIR.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(DB_DIR))


def build_store(collection: str, docs: list[Document]):
    """(Re)create a Qdrant collection and persist the chunks as JSON for BM25."""
    from langchain_qdrant import QdrantVectorStore
    from qdrant_client.models import Distance, VectorParams

    emb = get_embeddings()
    client = get_client()

    # Delete and recreate collection
    if client.collection_exists(collection):
        client.delete_collection(collection)

    # Determine embedding dimension
    sample_vec = emb.embed_query("test")
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=len(sample_vec), distance=Distance.COSINE),
    )

    store = QdrantVectorStore(
        client=client,
        collection_name=collection,
        embedding=emb,
        validate_collection_config=False,
    )
    store.add_documents(docs)
    save_docs(collection, docs)


def load_store(collection: str):
    from langchain_qdrant import QdrantVectorStore

    return QdrantVectorStore(
        client=get_client(),
        collection_name=collection,
        embedding=get_embeddings(),
    )


def save_docs(name: str, docs: list[Document]):
    data = [{"text": d.page_content, "meta": d.metadata} for d in docs]
    (CACHE_DIR / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_docs(name: str) -> list[Document]:
    path = CACHE_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python cli.py ingest` first.")
    return [Document(page_content=d["text"], metadata=d["meta"]) for d in json.loads(path.read_text(encoding="utf-8"))]


# ---------------------------------------------------------------- hybrid retrieval
_STOP = set(
    "a an the of to in on for and or is are was were be by with as at from that this what which how much many "
    "does do did it its into about according report document".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", text.lower()) if t not in _STOP]


def _matches(meta: dict, where: dict | None) -> bool:
    return not where or all(meta.get(k) == v for k, v in where.items())


def _qdrant_filter(where: dict | None):
    """Convert a simple {key: value} filter dict to Qdrant filter format."""
    if not where:
        return None
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    conditions = [FieldCondition(key=f"metadata.{k}", match=MatchValue(value=v)) for k, v in where.items()]
    return Filter(must=conditions)


class HybridRetriever:
    """Dense (bge-small + Qdrant) + sparse (BM25) fused with Reciprocal Rank Fusion,
    then optionally reranked with a MiniLM cross-encoder.

    BM25 catches exact tokens dense models miss ("802,834", "FDsys", "ENERGY STAR"),
    dense catches paraphrases ("how many libraries were visited").
    Cross-encoder rereads top candidates with the question for precise relevance scoring.
    """

    def __init__(self, collection: str):
        from rank_bm25 import BM25Okapi

        self.store = load_store(collection)
        self.docs = load_docs(collection)
        self.by_id = {d.metadata["chunk_id"]: d for d in self.docs}
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    def search(self, query: str, k: int = 6, where: dict | None = None, fetch: int = 25,
               boost=None, rerank: bool = True) -> list[Document]:
        scores: dict[str, float] = {}

        dense = self.store.similarity_search(query, k=fetch, filter=_qdrant_filter(where))
        for rank, d in enumerate(dense):
            cid = d.metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0) + 1 / (60 + rank)

        bm = self.bm25.get_scores(tokenize(query))
        allowed = [i for i, d in enumerate(self.docs) if _matches(d.metadata, where)]
        for rank, i in enumerate(sorted(allowed, key=lambda i: -bm[i])[:fetch]):
            if bm[i] <= 0:
                break
            cid = self.docs[i].metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0) + 1 / (60 + rank)

        if boost:
            scores = {cid: s * boost(self.by_id[cid].metadata) for cid, s in scores.items()}

        # Cross-encoder reranking: rereads top 20 (query, passage) pairs for precise scoring
        candidates = sorted(scores, key=lambda c: -scores[c])[:20]
        if rerank and candidates:
            pairs = [(query, self.by_id[c].page_content) for c in candidates]
            rerank_scores = get_reranker().predict(pairs)
            reranked = sorted(zip(candidates, rerank_scores), key=lambda x: -x[1])
            return [self.by_id[c] for c, _ in reranked[:k]]

        ranked = sorted(scores, key=lambda c: -scores[c])[:k]
        return [self.by_id[c] for c in ranked]


# ---------------------------------------------------------------- generation
SYSTEM_PROMPT = """You are a precise question-answering assistant for ONE document.
Rules:
- Answer ONLY from the provided context. Never use outside knowledge.
- Copy numbers, units, years and names exactly as written in the context.
- Cite the page for every fact like [p. 12].
- If the context does not contain the answer, reply exactly: "I could not find this in the document."
- Be concise: 1-5 sentences unless the question asks for a list.
"""


def generate_answer(question: str, contexts: list[tuple[str, str]], extra_rules: str = "") -> str:
    """contexts: list of (source_label, text)."""
    ctx = "\n\n".join(f"### Source {i + 1} | {label}\n{text}" for i, (label, text) in enumerate(contexts))
    messages = [
        ("system", SYSTEM_PROMPT + extra_rules),
        ("human", f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"),
    ]
    return get_llm().invoke(messages).content.strip()
