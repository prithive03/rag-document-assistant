"""Retrieval evaluation (no API key needed).

For each answerable question, checks whether a chunk containing the evidence sentence
(and, more loosely, any chunk from the right document) is in the top-k results.
Compares BM25, dense and hybrid retrieval.

    python -m eval.retrieval_eval
"""
from __future__ import annotations

import json

from rag.retrieve import Retriever

from .common import RESULTS_DIR, load_questions

KS = (1, 3, 6, 10)
MODES = ("bm25", "dense", "hybrid")


def _norm(s: str) -> str:
    return " ".join(s.split()).lower()


def evaluate(retriever: Retriever, questions: list[dict]) -> dict:
    qs = [q for q in questions if q["type"] == "answerable"]
    report: dict = {"n_questions": len(qs), "modes": {}}
    for mode in MODES:
        chunk_hits = {k: 0 for k in KS}
        doc_hits = {k: 0 for k in KS}
        rr = 0.0
        misses = []
        for q in qs:
            results = retriever.search(q["question"], k=max(KS), mode=mode)
            ev = _norm(q["evidence"])
            first_chunk = next((i for i, c in enumerate(results, 1)
                                if c.doc == q["doc"] and ev in _norm(c.text)), None)
            first_doc = next((i for i, c in enumerate(results, 1) if c.doc == q["doc"]), None)
            for k in KS:
                chunk_hits[k] += bool(first_chunk and first_chunk <= k)
                doc_hits[k] += bool(first_doc and first_doc <= k)
            rr += 1 / first_chunk if first_chunk else 0.0
            if not first_chunk or first_chunk > 6:
                misses.append(q["id"])
        n = len(qs)
        report["modes"][mode] = {
            "evidence_hit@k": {k: round(chunk_hits[k] / n, 3) for k in KS},
            "doc_hit@k": {k: round(doc_hits[k] / n, 3) for k in KS},
            "mrr@10": round(rr / n, 3),
            "missed_at_6": misses,
        }
    return report


def to_markdown(report: dict) -> str:
    lines = [
        f"Answerable questions: {report['n_questions']}. "
        "Evidence hit@k = a chunk containing the exact evidence sentence is in the top k.",
        "",
        "| Retriever | Evidence hit@1 | hit@3 | hit@6 | hit@10 | MRR@10 | Right doc in top 6 |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode, r in report["modes"].items():
        e = r["evidence_hit@k"]
        lines.append(f"| {mode} | {e[1]:.0%} | {e[3]:.0%} | {e[6]:.0%} | {e[10]:.0%} | "
                     f"{r['mrr@10']:.2f} | {r['doc_hit@k'][6]:.0%} |")
    return "\n".join(lines)


def main() -> None:
    report = evaluate(Retriever.build(), load_questions())
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "retrieval.json").write_text(json.dumps(report, indent=2))
    md = to_markdown(report)
    (RESULTS_DIR / "retrieval.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
