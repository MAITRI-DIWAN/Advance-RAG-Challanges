"""Score Simple vs Smart RAG on the 9 use-case questions.

An answer passes when every "must" group (any-of) appears in it and no "must_not" term does
(UC2: no mixing in other regions). Smart pipelines also get a retrieval check:
  - expect_meta     : the retrieved sections carry that metadata (right chapter / region / summary)
  - expect_any_kind : at least one source is a table/chart/row element, not just prose (UC3)
Results are cached in data/cache/eval_results.json so the app loads them instantly.
"""
import json
import time
from pathlib import Path

from .config import CACHE_DIR
from .pipelines import ask_naive, ask_smart

QUESTIONS = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
RESULTS = CACHE_DIR / "eval_results.json"


def questions(uc: int | None = None) -> list[dict]:
    return [q for q in QUESTIONS if uc is None or q["uc"] == uc]


def find(question: str) -> dict | None:
    return next((q for q in QUESTIONS if q["question"].strip().lower() == question.strip().lower()), None)


def check_answer(q: dict, answer: str) -> tuple[bool, list[str]]:
    a = answer.lower()
    missing = [" / ".join(g) for g in q.get("must", []) if not any(t.lower() in a for t in g)]
    mixed = [t for t in q.get("must_not", []) if t.lower() in a]
    notes = [f"missing: {m}" for m in missing] + [f"mixed in: {m}" for m in mixed]
    return not notes, notes


def check_retrieval(q: dict, sources: list[dict]) -> tuple[bool | None, str]:
    if exp := q.get("expect_meta"):
        top = sources[:2] or [{"meta": {}}]
        ok = all(all(s["meta"].get(k) == v for k, v in exp.items()) for s in top)
        return ok, f"top sources {'match' if ok else 'do not match'} {exp}"
    if kinds := q.get("expect_any_kind"):
        got = sorted({s["kind"] for s in sources})
        ok = any(k in kinds for k in got)
        return ok, f"source kinds: {', '.join(got)}"
    return None, ""


def grade(q: dict, result: dict, smart: bool) -> dict:
    ok, notes = check_answer(q, result["answer"])
    r_ok, r_note = check_retrieval(q, result["sources"]) if smart else (None, "")
    return {**result, "pass": ok, "notes": notes, "retrieval_ok": r_ok, "retrieval_note": r_note}


def run(uc: int | None = None, log=print, pause: float = 2.0) -> dict:
    """Run both pipelines on the questions; merge into the cached results file."""
    results = load()
    for q in questions(uc):
        row = {"question": q["question"], "uc": q["uc"]}
        for name, fn, smart in (("naive", ask_naive, False), ("smart", ask_smart, True)):
            res = grade(q, fn(q["uc"], q["question"]), smart)
            res["sources"] = [{k: v for k, v in s.items() if k != "meta"} | {"meta": _jsonable(s["meta"])}
                              for s in res["sources"]]
            row[name] = res
            time.sleep(pause)  # Groq free tier: stay under the tokens-per-minute limit
        results[q["id"]] = row
        log(f"{q['id']:<7} simple {'PASS' if row['naive']['pass'] else 'FAIL'} | "
            f"smart {'PASS' if row['smart']['pass'] else 'FAIL'}  {'; '.join(row['smart']['notes'])}")
    RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def load() -> dict:
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}


def scoreboard(results: dict | None = None) -> dict[int, dict[str, int]]:
    results = load() if results is None else results
    board = {}
    for uc in (1, 2, 3):
        rows = [results[q["id"]] for q in questions(uc) if q["id"] in results]
        board[uc] = {"total": len(questions(uc)), "run": len(rows),
                     "naive": sum(r["naive"]["pass"] for r in rows), "smart": sum(r["smart"]["pass"] for r in rows)}
    return board


def _jsonable(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool)) or v is None}
