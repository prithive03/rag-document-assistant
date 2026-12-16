"""LLM-as-judge: the strongest model grades each answer against a reference answer."""
from __future__ import annotations

from . import config
from .llm import complete

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "verdict": {"type": "string", "enum": ["correct", "partially_correct", "incorrect"]},
    },
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}

JUDGE_SYSTEM = (
    "You grade answers from a document Q&A system against a reference answer written by a person. "
    "Judge only whether the candidate states the facts in the reference correctly. Wording, length "
    "and citation markers like [2] don't matter. Extra correct detail is fine; any claim that "
    "contradicts the reference makes the answer incorrect. 'partially_correct' means it gets the "
    "main point but misses or garbles a required detail. Give one or two sentences of reasoning, "
    "then the verdict."
)


def grade(question: str, reference: str, candidate: str,
          model: str = config.JUDGE_MODEL) -> tuple[str, str, int, int]:
    user = (
        f"<question>{question}</question>\n<reference>{reference}</reference>\n"
        f"<candidate>{candidate}</candidate>"
    )
    res = complete(model, JUDGE_SYSTEM, user, effort="medium", schema=JUDGE_SCHEMA)
    if res.data is None:
        return "incorrect", "judge declined or returned nothing", res.input_tokens, res.output_tokens
    return res.data["verdict"], res.data["reasoning"], res.input_tokens, res.output_tokens
