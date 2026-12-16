"""Retrieve, prompt, answer, and check citations."""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import config
from .ingest import Chunk
from .llm import complete
from .prompts import ABSTAIN, PROMPTS, QUOTE_SCHEMA

_CITE = re.compile(r"\[(\d+)\]")


def parse_citations(answer: str) -> list[int]:
    seen: list[int] = []
    for m in _CITE.finditer(answer):
        n = int(m.group(1))
        if n not in seen:
            seen.append(n)
    return seen


def is_abstention(answer: str) -> bool:
    return ABSTAIN.lower().rstrip(".") in answer.lower()


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[int]          # source numbers the answer cites
    invalid_citations: list[int]  # cited numbers that weren't among the sources
    sources: list[Chunk]
    abstained: bool
    prompt: str
    model: str
    input_tokens: int
    output_tokens: int
    quotes: list[dict] | None = None


def answer_question(question: str, chunks: list[Chunk], prompt: str = "v3_grounded_abstain",
                    model: str = config.GENERATOR_MODEL) -> Answer:
    system, user = PROMPTS[prompt](question, chunks)
    structured = prompt == "v4_quote_first"
    res = complete(model, system, user, schema=QUOTE_SCHEMA if structured else None)
    text = res.text
    quotes = None
    if structured and res.data is not None:
        text = res.data["answer"]
        quotes = res.data["quotes"]
    if res.refused:
        text = "(the model declined to answer)"
    cites = parse_citations(text)
    return Answer(
        question=question,
        answer=text,
        citations=cites,
        invalid_citations=[n for n in cites if not 1 <= n <= len(chunks)],
        sources=chunks,
        abstained=is_abstention(text),
        prompt=prompt,
        model=res.model,
        input_tokens=res.input_tokens,
        output_tokens=res.output_tokens,
        quotes=quotes,
    )


def verify_quotes(quotes: list[dict], chunks: list[Chunk]) -> float:
    """Share of extracted quotes that really appear (whitespace-insensitive) in the cited source."""
    if not quotes:
        return 1.0
    norm = lambda s: " ".join(s.split()).lower()  # noqa: E731
    ok = 0
    for q in quotes:
        n = q.get("source", 0)
        if 1 <= n <= len(chunks) and norm(q.get("text", "")) in norm(chunks[n - 1].text):
            ok += 1
    return ok / len(quotes)
