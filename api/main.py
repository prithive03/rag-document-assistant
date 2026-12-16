"""FastAPI backend.   uvicorn api.main:app --reload   then open http://localhost:8000"""
from __future__ import annotations

import pathlib
from contextlib import asynccontextmanager

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag import config
from rag.generate import answer_question
from rag.llm import MissingCredentials
from rag.prompts import DEFAULT_PROMPT, PROMPTS
from rag.retrieve import Retriever

WEB = pathlib.Path(__file__).resolve().parent.parent / "web" / "index.html"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retriever"] = Retriever.build()
    yield


app = FastAPI(title="RAG Document Assistant", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    prompt: str = DEFAULT_PROMPT
    top_k: int = Field(default=config.TOP_K, ge=1, le=12)


class Source(BaseModel):
    n: int
    id: str
    title: str
    section: str
    text: str


class AskResponse(BaseModel):
    answer: str
    citations: list[int]
    abstained: bool
    sources: list[Source]
    model: str
    prompt: str


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB)


@app.get("/health")
def health() -> dict:
    r = state.get("retriever")
    return {"ok": r is not None, "chunks": len(r.chunks) if r else 0,
            "generator": config.OLLAMA_MODEL if config.PROVIDER == "ollama" else config.GENERATOR_MODEL, "prompts": list(PROMPTS)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if req.prompt not in PROMPTS:
        raise HTTPException(400, f"unknown prompt; choose from {list(PROMPTS)}")
    chunks = state["retriever"].search(req.question, k=req.top_k)
    try:
        a = answer_question(req.question, chunks, prompt=req.prompt)
    except (MissingCredentials, anthropic.AuthenticationError):
        raise HTTPException(503, "No Claude credentials: run `ant auth login` or set ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        raise HTTPException(429, "Rate limited by the Claude API; try again shortly.")
    except anthropic.APIError as e:
        raise HTTPException(502, f"Claude API error: {e.__class__.__name__}")
    except RuntimeError as e:  # local model not reachable
        raise HTTPException(503, str(e))
    return AskResponse(
        answer=a.answer, citations=a.citations, abstained=a.abstained, model=a.model, prompt=a.prompt,
        sources=[Source(n=i, id=c.id, title=c.title, section=c.section, text=c.text)
                 for i, c in enumerate(chunks, start=1)],
    )
