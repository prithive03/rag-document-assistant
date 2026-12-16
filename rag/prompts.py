"""Prompt versions compared in the evaluation. Each builds (system, user) from a question and chunks."""
from __future__ import annotations

from .ingest import Chunk

ABSTAIN = "I can't find that in the documents."


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        f'<source id="{i}" doc="{c.doc}" title="{c.title}" section="{c.section}">\n{c.text}\n</source>'
        for i, c in enumerate(chunks, start=1)
    )


def v1_baseline(question: str, chunks: list[Chunk]) -> tuple[str, str]:
    system = "You are a helpful assistant."
    user = f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"
    return system, user


def v2_grounded(question: str, chunks: list[Chunk]) -> tuple[str, str]:
    system = (
        "You answer questions about a document collection. Use only the sources provided "
        "in the message, not outside knowledge. After each sentence that states a fact, cite the "
        "source it came from as [n], using the source id. Keep answers short: one to four sentences."
    )
    user = f"<sources>\n{format_context(chunks)}\n</sources>\n\nQuestion: {question}"
    return system, user


def v3_grounded_abstain(question: str, chunks: list[Chunk]) -> tuple[str, str]:
    system, user = v2_grounded(question, chunks)
    system += (
        " The sources are search results, so they may not contain the answer. If they don't, "
        f'reply exactly "{ABSTAIN}" and nothing else; a wrong answer is worse than no answer. '
        "If they answer only part of the question, answer that part and say what is missing."
    )
    return system, user


def v4_quote_first(question: str, chunks: list[Chunk]) -> tuple[str, str]:
    """Same rules as v3, but the model first pulls exact quotes, then answers from them.
    Used with structured output (see generate.py) so the quotes can be checked."""
    system, user = v3_grounded_abstain(question, chunks)
    system += (
        " First copy the exact sentences from the sources that answer the question into `quotes`, "
        "each with its source id. Then write `answer` using only those quotes, with [n] citations. "
        "Set `answerable` to false, `quotes` to an empty list and `answer` to the refusal text "
        "if nothing in the sources answers the question."
    )
    return system, user


PROMPTS = {
    "v1_baseline": v1_baseline,
    "v2_grounded": v2_grounded,
    "v3_grounded_abstain": v3_grounded_abstain,
    "v4_quote_first": v4_quote_first,
}
DEFAULT_PROMPT = "v3_grounded_abstain"

QUOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "quotes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"source": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["source", "text"],
                "additionalProperties": False,
            },
        },
        "answer": {"type": "string"},
    },
    "required": ["answerable", "quotes", "answer"],
    "additionalProperties": False,
}
