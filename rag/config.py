"""Settings, read from environment variables with sensible defaults."""
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Tiered models: a cheaper model answers, the strongest model grades.
GENERATOR_MODEL = os.getenv("RAG_GENERATOR_MODEL", "claude-sonnet-5-5")
JUDGE_MODEL = os.getenv("RAG_JUDGE_MODEL", "claude-opus-5-5")

# "anthropic" (default) or "ollama" for a free local model (https://ollama.com)
PROVIDER = os.getenv("RAG_PROVIDER", "anthropic")
OLLAMA_MODEL = os.getenv("RAG_OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_URL = os.getenv("RAG_OLLAMA_URL", "http://localhost:11434")

CORPUS_DIR = ROOT / os.getenv("RAG_CORPUS_DIR", "data/corpus")
INDEX_DIR = ROOT / os.getenv("RAG_INDEX_DIR", ".index")

CHUNK_CHARS = int(os.getenv("RAG_CHUNK_CHARS", "1200"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
TOP_K = int(os.getenv("RAG_TOP_K", "6"))
