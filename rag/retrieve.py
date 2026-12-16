"""Hybrid retrieval: BM25 (keywords) + dense vectors (Chroma), merged with Reciprocal Rank Fusion."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from . import config
from .ingest import Chunk, load_chunks, load_corpus, save_chunks

_TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self, chunks: list[Chunk], collection=None):
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.bm25 = BM25Okapi([tokenize(f"{c.title} {c.section} {c.text}") for c in chunks])
        self.collection = collection

    # ---- construction -------------------------------------------------
    @classmethod
    def build(cls, rebuild: bool = False) -> "Retriever":
        """Load the index from disk, building it first if missing (or if rebuild=True)."""
        import chromadb

        index_dir = config.INDEX_DIR
        fresh = rebuild or not (index_dir / "chunks.jsonl").exists()
        chunks = load_corpus() if fresh else load_chunks()
        if fresh:
            save_chunks(chunks)
        client = chromadb.PersistentClient(path=str(index_dir / "chroma"))
        if fresh:
            try:
                client.delete_collection("docs")
            except Exception:
                pass
        col = client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
        if col.count() != len(chunks):
            for i in range(0, len(chunks), 256):
                batch = chunks[i:i + 256]
                col.upsert(
                    ids=[c.id for c in batch],
                    documents=[f"{c.title} | {c.section}\n{c.text}" for c in batch],
                )
        return cls(chunks, col)

    # ---- search -------------------------------------------------------
    def bm25_search(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i].id for i in order[:k]]

    def dense_search(self, query: str, k: int) -> list[str]:
        if self.collection is None:
            return []
        res = self.collection.query(query_texts=[query], n_results=k)
        return res["ids"][0]

    def search(self, query: str, k: int = config.TOP_K, mode: str = "hybrid") -> list[Chunk]:
        pool = max(k * 4, 20)
        if mode == "bm25":
            ids = self.bm25_search(query, k)
        elif mode == "dense":
            ids = self.dense_search(query, k)
        else:
            ids = rrf([self.bm25_search(query, pool), self.dense_search(query, pool)])[:k]
        return [self.by_id[i] for i in ids]
