"""Thin wrapper around the Anthropic SDK.

Credentials: `ant auth login`, or set ANTHROPIC_API_KEY. The zero-argument client finds either.
Server-side refusal fallbacks are switched on, so a rare policy refusal is retried on a fallback model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import anthropic

FALLBACK_BETA = "server-side-fallback-2026-07-01"

_client: anthropic.Anthropic | None = None


class MissingCredentials(RuntimeError):
    """No Claude credentials were found."""


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    refused: bool = False
    data: dict | None = field(default=None)


def complete(model: str, system: str, user: str, *, effort: str = "low",
             schema: dict | None = None, max_tokens: int = 4000) -> LLMResult:
    output_config: dict = {"effort": effort}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    try:
        resp = _create(model, system, user, output_config, max_tokens)
    except TypeError as e:  # the SDK raises this when no credential source resolves
        if "authentication" not in str(e):
            raise
        raise MissingCredentials(
            "No Claude credentials: run `ant auth login` or set ANTHROPIC_API_KEY.") from e
    text = "".join(b.text for b in resp.content if b.type == "text")
    result = LLMResult(
        text=text,
        model=resp.model,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        refused=resp.stop_reason == "refusal",
    )
    if schema is not None and text and not result.refused:
        result.data = json.loads(text)
    return result


def _create(model: str, system: str, user: str, output_config: dict, max_tokens: int):
    return client().beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config=output_config,
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )
