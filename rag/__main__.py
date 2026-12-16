"""Command line:  python -m rag "your question"   (or  python -m rag --reindex)"""
import argparse

from .generate import answer_question
from .prompts import DEFAULT_PROMPT, PROMPTS
from .retrieve import Retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, choices=list(PROMPTS))
    ap.add_argument("--reindex", action="store_true", help="rebuild the index from the corpus folder")
    ap.add_argument("--search-only", action="store_true", help="show retrieved passages, no LLM call")
    args = ap.parse_args()
    retriever = Retriever.build(rebuild=args.reindex)
    print(f"Index ready: {len(retriever.chunks)} chunks.")
    if not args.question:
        return
    chunks = retriever.search(args.question)
    if args.search_only:
        for i, c in enumerate(chunks, 1):
            print(f"\n[{i}] {c.title} — {c.section}\n{c.text[:400]}")
        return
    a = answer_question(args.question, chunks, prompt=args.prompt)
    print("\n" + a.answer + "\n")
    for n in a.citations:
        if 1 <= n <= len(chunks):
            print(f"[{n}] {chunks[n - 1].title} — {chunks[n - 1].section}")


if __name__ == "__main__":
    main()
