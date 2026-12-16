from rag.generate import is_abstention, parse_citations, verify_quotes
from rag.ingest import chunk_document
from rag.prompts import ABSTAIN, PROMPTS
from rag.retrieve import rrf, tokenize

DOC = """PEP: 999
Title: Example Proposal

Abstract
========

First paragraph about walrus operators.

Second paragraph.

Rationale
=========

""" + ("Long text. " * 200)


def test_chunking_keeps_title_and_sections():
    chunks = chunk_document("pep-0999.rst", DOC, size=500, overlap=50)
    assert chunks[0].title == "PEP 999: Example Proposal"
    sections = {c.section for c in chunks}
    assert {"Abstract", "Rationale"} <= sections
    assert all(len(c.text) <= 500 + 60 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert set(fused[:2]) == {"a", "b"}
    assert fused.index("d") > fused.index("a")


def test_tokenize():
    assert tokenize("Use `zip(strict=True)`!") == ["use", "zip", "strict", "true"]


def test_citations_and_abstention():
    assert parse_citations("A [2]. B [1][2]. C [7]") == [2, 1, 7]
    assert is_abstention(ABSTAIN)
    assert not is_abstention("The answer is 79 characters [1].")


def test_quote_verification():
    chunks = chunk_document("d.rst", "Title: T\n\nLimit all lines to a maximum of 79 characters.", 500, 0)
    good = [{"source": 1, "text": "Limit all lines to a maximum   of 79 characters."}]
    bad = [{"source": 1, "text": "Limit lines to 100 characters."}]
    assert verify_quotes(good, chunks) == 1.0
    assert verify_quotes(bad, chunks) == 0.0


def test_prompts_build():
    chunks = chunk_document("d.rst", "Title: T\n\nSome text.", 500, 0)
    for build in PROMPTS.values():
        system, user = build("What?", chunks)
        assert "What?" in user and '<source id="1"' in user and system


def test_ollama_mode_parses_response(monkeypatch):
    import io
    import json

    import rag.llm as llm

    monkeypatch.setattr(llm.config, "PROVIDER", "ollama")
    payload = {"message": {"content": "79 characters [1]."}, "prompt_eval_count": 10, "eval_count": 5}
    monkeypatch.setattr(llm.urllib.request, "urlopen",
                        lambda req, timeout: io.BytesIO(json.dumps(payload).encode()))
    res = llm.complete("ignored", "sys", "user")
    assert res.text == "79 characters [1]." and res.model.startswith("ollama/")
