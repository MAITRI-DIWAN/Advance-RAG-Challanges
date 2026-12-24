from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
DB_DIR = ROOT / "qdrant_db"

# Put the three PDFs in ./data with these names
PDFS = {
    1: DATA_DIR / "GPO-Anual-report.pdf",
    2: DATA_DIR / "GEP-Jun-2026.pdf",
    3: DATA_DIR / "iMac_PER_Oct2024.pdf",
}

DOC_NAMES = {
    1: "GPO 2018 Annual Report",
    2: "World Bank Global Economic Prospects (June 2026)",
    3: "Apple iMac Product Environmental Report",
}

DOC_SHAPES = {
    1: "Plain narrative text - the baseline case",
    2: "Long (200 pages), chapters > sections > sub-sections, boxes, stats appendix",
    3: "Short, but facts sit in charts, tables, icon call-outs and footnotes",
}

SMART_COLLECTIONS = {1: "smart_gpo", 2: "smart_gep", 3: "smart_imac"}
NAIVE_COLLECTIONS = {1: "naive_gpo", 2: "naive_gep", 3: "naive_imac"}

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
