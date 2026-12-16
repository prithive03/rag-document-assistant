"""Answer evaluation: compare prompt versions end to end. Needs Claude API access.

For each prompt version and each question:
  * retrieve the top-k chunks (hybrid),
  * answer with the generator model (default claude-sonnet-5-5),
  * grade answerable questions with the judge model (default claude-opus-5-5) against the reference,
  * check that unanswerable questions get the refusal, and that citations point at real sources.

    python -m eval.answer_eval --limit 5                 # quick smoke test
    python -m eval.answer_eval                           # all prompts, all 50 questions
    python -m eval.answer_eval --prompts v3_grounded_abstain v4_quote_first

Cost: roughly 50 questions x 4 prompts x ~5k input tokens on the generator, plus one judge
call per answerable answer. Run --limit 5 first and look at the printed token totals.
"""
from __future__ import annotations

import argparse
import json
import time

from rag import config
from rag.generate import answer_question, verify_quotes
from rag.judge import grade
from rag.prompts import PROMPTS
from rag.retrieve import Retriever

from .common import RESULTS_DIR, load_questions

SCORE = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


def run(prompts: list[str], limit: int | None, k: int) -> dict:
    retriever = Retriever.build()
    questions = load_questions()
    if limit:
        answerable = [q for q in questions if q["type"] == "answerable"][:limit]
        unanswerable = [q for q in questions if q["type"] == "unanswerable"][: max(1, limit // 4)]
        questions = answerable + unanswerable
    retrieved = {q["id"]: retriever.search(q["question"], k=k) for q in questions}

    summary: dict = {"generator": config.GENERATOR_MODEL, "judge": config.JUDGE_MODEL,
                     "top_k": k, "n_questions": len(questions), "prompts": {}}
    rows = []
    for name in prompts:
        stats = {"score": 0.0, "n_ans": 0, "false_abstain": 0, "n_unans": 0, "correct_abstain": 0,
                 "cited_answers": 0, "invalid_citations": 0, "quote_accuracy": [],
                 "gen_in": 0, "gen_out": 0, "judge_in": 0, "judge_out": 0, "seconds": 0.0}
        for q in questions:
            t0 = time.time()
            a = answer_question(q["question"], retrieved[q["id"]], prompt=name)
            stats["seconds"] += time.time() - t0
            stats["gen_in"] += a.input_tokens
            stats["gen_out"] += a.output_tokens
            stats["invalid_citations"] += len(a.invalid_citations)
            if a.quotes is not None:
                stats["quote_accuracy"].append(verify_quotes(a.quotes, a.sources))
            row = {"prompt": name, "id": q["id"], "type": q["type"], "question": q["question"],
                   "answer": a.answer, "citations": a.citations, "abstained": a.abstained,
                   "sources": [c.id for c in a.sources]}
            if q["type"] == "answerable":
                stats["n_ans"] += 1
                stats["cited_answers"] += bool(a.citations)
                if a.abstained:
                    stats["false_abstain"] += 1
                    verdict, why = "incorrect", "abstained"
                else:
                    verdict, why, ji, jo = grade(q["question"], q["answer"], a.answer)
                    stats["judge_in"] += ji
                    stats["judge_out"] += jo
                stats["score"] += SCORE[verdict]
                row.update(verdict=verdict, judge_reasoning=why, reference=q["answer"])
            else:
                stats["n_unans"] += 1
                stats["correct_abstain"] += a.abstained
            rows.append(row)
            print(f"{name:22s} {q['id']}  {row.get('verdict', 'abstained' if a.abstained else 'ANSWERED')}")
        qa = stats.pop("quote_accuracy")
        summary["prompts"][name] = {
            "answer_accuracy": round(stats["score"] / max(stats["n_ans"], 1), 3),
            "false_abstention_rate": round(stats["false_abstain"] / max(stats["n_ans"], 1), 3),
            "correct_abstention_rate": round(stats["correct_abstain"] / max(stats["n_unans"], 1), 3),
            "answers_with_citations": round(stats["cited_answers"] / max(stats["n_ans"], 1), 3),
            "invalid_citations": stats["invalid_citations"],
            "quote_accuracy": round(sum(qa) / len(qa), 3) if qa else None,
            "generator_tokens": {"in": stats["gen_in"], "out": stats["gen_out"]},
            "judge_tokens": {"in": stats["judge_in"], "out": stats["judge_out"]},
            "avg_seconds_per_answer": round(stats["seconds"] / max(len(questions), 1), 2),
        }
    return {"summary": summary, "rows": rows}


def to_markdown(summary: dict) -> str:
    lines = [
        f"Generator: `{summary['generator']}` | Judge: `{summary['judge']}` | "
        f"top-k: {summary['top_k']} | questions: {summary['n_questions']}",
        "",
        "| Prompt | Answer accuracy | Refuses unanswerable | Wrongly refuses | Cites sources | Bad citations | Quotes verified |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, p in summary["prompts"].items():
        qa = "n/a" if p["quote_accuracy"] is None else f"{p['quote_accuracy']:.0%}"
        lines.append(
            f"| {name} | {p['answer_accuracy']:.0%} | {p['correct_abstention_rate']:.0%} | "
            f"{p['false_abstention_rate']:.0%} | {p['answers_with_citations']:.0%} | "
            f"{p['invalid_citations']} | {qa} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), choices=list(PROMPTS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N answerable questions")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    args = ap.parse_args()
    out = run(args.prompts, args.limit, args.k)
    RESULTS_DIR.mkdir(exist_ok=True)
    tag = f"_limit{args.limit}" if args.limit else ""
    (RESULTS_DIR / f"answers{tag}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out["rows"]) + "\n", encoding="utf-8")
    (RESULTS_DIR / f"answer_summary{tag}.json").write_text(json.dumps(out["summary"], indent=2))
    md = to_markdown(out["summary"])
    (RESULTS_DIR / f"answer_summary{tag}.md").write_text(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
