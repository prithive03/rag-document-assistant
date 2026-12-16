"""Thin wrapper around the Anthropic SDK.

Credentials: `ant auth login`, or set ANTHROPIC_API_KEY. The zero-argument client finds either.
Server-side refusal fallbacks are switched on, so a rare policy refusal is retried on a fallback model.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field

import anthropic

from . import config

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
    if config.PROVIDER == "ollama":
        return _complete_ollama(system, user, schema, max_tokens)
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


def _complete_ollama(system: str, user: str, schema: dict | None, max_tokens: int) -> LLMResult:
    """Free local model through Ollama's HTTP API. The `model` argument is ignored;
    RAG_OLLAMA_MODEL picks the local model. Meant for demos, not for the evaluation."""
    body: dict = {
        "model": config.OLLAMA_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0},
    }
    if schema is not None:
        body["format"] = schema
    req = urllib.request.Request(
        f"{config.OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read())
    except OSError as e:
        raise RuntimeError(f"Can't reach Ollama at {config.OLLAMA_URL}; is it running?") from e
    text = data.get("message", {}).get("content", "")
    result = LLMResult(text=text, model=f"ollama/{config.OLLAMA_MODEL}",
                       input_tokens=data.get("prompt_eval_count", 0),
                       output_tokens=data.get("eval_count", 0))
    if schema is not None and text:
        try:
            result.data = json.loads(text)
        except json.JSONDecodeError:
            result.data = None
    return result
