"""Command line for the Document-Aware RAG Lab.

  python cli.py ingest [--vision]        build smart + naive indexes for all 3 PDFs
  python cli.py eval [--uc 2]            score Simple vs Smart on the 9 questions
  python cli.py ask 2 "What is the growth outlook for South Asia?" [--naive]
  python cli.py inspect                  print the detected GEP document tree
"""
import argparse
import sys

from lab.config import DOC_NAMES, PDFS


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow non-ASCII in answers
    p =argparse.ArgumentParser(description="Document-Aware RAG Lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("--vision", action="store_true", help="also transcribe iMac pages with the free Groq vision model")
    e = sub.add_parser("eval")
    e.add_argument("--uc", type=int, choices=[1, 2, 3])
    a = sub.add_parser("ask")
    a.add_argument("uc", type=int, choices=[1, 2, 3])
    a.add_argument("question")
    a.add_argument("--naive", action="store_true")
    sub.add_parser("inspect")
    args = p.parse_args()

    missing = [str(path) for path in PDFS.values() if not path.exists()]
    if missing and args.cmd in ("ingest", "inspect"):
        sys.exit("Missing PDFs - put them in data/:\n  " + "\n  ".join(missing))

    if args.cmd == "ingest":
        from lab.pipelines import ingest_all
        ingest_all(args.vision)
    elif args.cmd == "eval":
        from lab.evaluate import run, scoreboard
        run(args.uc)
        for uc, s in scoreboard().items():
            print(f"{DOC_NAMES[uc]:<50} Simple {s['naive']}/{s['total']}  Smart {s['smart']}/{s['total']}")
    elif args.cmd == "ask":
        from lab.pipelines import ask_naive, ask_smart
        res = (ask_naive if args.naive else ask_smart)(args.uc, args.question)
        print(res["answer"])
        if res["route"]:
            print(f"\nrouted to: {res['route']}")
        print("\nsources:")
        for s in res["sources"]:
            print(f"  - {s['label']}")
    elif args.cmd == "inspect":
        from lab.smart_gep import inspect
        inspect()


if __name__ == "__main__":
    main()
