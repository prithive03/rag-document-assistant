"""API wiring test with the LLM call stubbed out (no API key or network needed)."""
from fastapi.testclient import TestClient

import api.main as main
import rag.generate as generate
from rag.ingest import chunk_document
from rag.llm import LLMResult
from rag.retrieve import Retriever


def test_ask_endpoint(monkeypatch):
    chunks = chunk_document("d.rst", "Title: Style\n\nLimit all lines to a maximum of 79 characters.", 500, 0)
    monkeypatch.setattr(Retriever, "build", classmethod(lambda cls, rebuild=False: cls(chunks)))
    monkeypatch.setattr(generate, "complete",
                        lambda *a, **k: LLMResult(text="Lines max out at 79 characters [1].", model="stub"))
    with TestClient(main.app) as client:
        assert client.get("/health").json()["chunks"] == 1
        r = client.post("/ask", json={"question": "How long can a line be?"})
        assert r.status_code == 200
        body = r.json()
        assert body["citations"] == [1] and not body["abstained"]
        assert "Limit all lines" in body["sources"][0]["text"]
