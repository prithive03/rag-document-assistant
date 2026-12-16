# RAG Document Assistant

A question-answering assistant over a document collection, with an evaluation harness to measure how well it works. It retrieves the relevant passages, asks Claude to answer from those passages only, cites each claim, and says so when the documents don't contain the answer.

The demo corpus is 42 Python Enhancement Proposals (PEPs), which are public domain. Any folder of `.pdf`, `.md`, `.rst` or `.txt` files works the same way, for example company policies or a set of regulations.

## How it works

```
question ──► hybrid retrieval ──► top-6 passages ──► Claude (generator) ──► answer with [n] citations
             BM25 + dense vectors,                     prompt version v1–v4        │
             merged with Reciprocal Rank Fusion                                     ▼
                                                            evaluation: Claude (judge) grades vs. reference
```

1. **Ingest** (`rag/ingest.py`): documents are split along their section headings, then into ~1,200-character chunks with 200 characters of overlap. Each chunk keeps its document title and section name. Result: 1,973 chunks.
2. **Retrieve** (`rag/retrieve.py`): two searches run side by side. BM25 matches keywords, and a dense search (Chroma with the all-MiniLM-L6-v2 ONNX embedding model) matches meaning. Their rankings are merged with Reciprocal Rank Fusion.
3. **Answer** (`rag/generate.py`, `rag/prompts.py`): the passages go to the generator model with one of four prompt versions. Citations are parsed and checked against the passages that were actually supplied.
4. **Evaluate** (`eval/`): a 50-question test set measures retrieval and answer quality, and compares the prompt versions.

### Two model tiers

The answering model and the grading model are separate. A cheaper, faster model answers (`claude-sonnet-5-5` by default), and the strongest model grades (`claude-opus-5-5`). Both are set with environment variables (`RAG_GENERATOR_MODEL`, `RAG_JUDGE_MODEL`).

## Evaluation

The test set (`eval/questions.jsonl`) has 50 questions: 42 answerable (one per document, each with a reference answer and an exact evidence sentence from the source) and 8 unanswerable questions on nearby topics that the documents don't cover. The questions paraphrase the documents rather than copying their wording, so keyword matching alone isn't enough. They were drafted with AI assistance, then every evidence sentence was checked programmatically against the source and the answers were reviewed by hand.

### Retrieval (measured; no API key needed)

`python -m eval.retrieval_eval`

| Retriever | Evidence hit@1 | hit@3 | hit@6 | hit@10 | MRR@10 | Right doc in top 6 |
|---|---|---|---|---|---|---|
| bm25 | 48% | 62% | 67% | 76% | 0.56 | 95% |
| dense | 17% | 36% | 60% | 69% | 0.30 | 93% |
| hybrid | 43% | 64% | 76% | 79% | 0.55 | 98% |

"Evidence hit@k" means a chunk containing the exact evidence sentence is among the top k results. The system passes the top 6 to the model. Hybrid retrieval finds the evidence for 76% of questions in the top 6, compared with 67% for keywords alone and 60% for vectors alone.

### Answers and prompt versions (needs Claude API access)

`python -m eval.answer_eval` compares four prompt versions on the same retrieved passages:

| Version | What changes |
|---|---|
| `v1_baseline` | "Answer using the context." No other rules. |
| `v2_grounded` | Use only the sources, cite each claim as [n], keep it short. |
| `v3_grounded_abstain` | v2, plus a fixed refusal when the sources don't contain the answer. |
| `v4_quote_first` | v3, plus structured output: the model first copies exact quotes, then answers from them. The quotes are checked against the source text. |

It reports, per version: answer accuracy (judge verdicts against the reference answers), how often it correctly refuses unanswerable questions, how often it wrongly refuses answerable ones, citation coverage, invalid citations, and for v4 the share of quotes that really appear in the source. Results are written to `results/`.

Answer results aren't included yet, because this run needs an API key. A full run costs roughly a few US dollars. Run `--limit 5` first to check the token counts.

## Running it

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m rag --reindex            # build the index (first run downloads the ~80 MB embedding model)
python -m rag "How do I make every key of a TypedDict optional?" --search-only   # retrieval only, no key needed
python -m eval.retrieval_eval      # retrieval metrics, no key needed
python -m pytest                   # tests, no key needed
```

### Claude credentials

The code never reads a key from a file in this folder. It uses the Anthropic SDK's standard lookup, in this order: the `ANTHROPIC_API_KEY` environment variable, or a browser sign-in made with `ant auth login` (stored in your user profile, outside the repo).

```bash
ant auth login                     # or set the variable in your terminal session only:
# macOS/Linux:  export ANTHROPIC_API_KEY=...
# Windows PowerShell:  $env:ANTHROPIC_API_KEY = Read-Host "Paste key"
# Windows cmd:         set ANTHROPIC_API_KEY=...
```

Then:

```bash
python -m rag "What does the walrus operator allow?"
python -m eval.answer_eval --limit 5
uvicorn api.main:app --reload      # web page at http://localhost:8000
```

### Free local mode (no API key)

For a quick demo without any API account, answers can come from a small model running on your own machine through [Ollama](https://ollama.com). Answers are slower and less reliable than Claude's, so the evaluation results above are meant for the Claude setup.

```bash
ollama pull qwen2.5:3b
# macOS/Linux:  export RAG_PROVIDER=ollama
# PowerShell:   $env:RAG_PROVIDER = "ollama"
python -m rag "What does the walrus operator allow?"
```

`RAG_OLLAMA_MODEL` picks a different local model.

### Using your own documents

Put files in a folder and point `RAG_CORPUS_DIR` at it (relative to the repo root), then rebuild the index with `python -m rag --reindex`. To evaluate on them, write a `questions.jsonl` in the same format as `eval/questions.jsonl`.

## Project layout

```
rag/            ingest, retrieval, prompts, generation, LLM wrapper, judge
eval/           test set, retrieval eval, answer eval
api/main.py     FastAPI backend (/ask, /health)
web/index.html  single-page UI: question box, answer with clickable citations, source passages
tests/          unit tests and an API test with the LLM stubbed out
data/corpus/    the 42 PEPs (scripts/fetch_corpus.py re-downloads them)
results/        evaluation output
```

## Limitations and next steps

- About a quarter of questions don't have their evidence in the top 6 passages, which caps answer accuracy. The next things to try are a cross-encoder reranker over the top 30, and smaller chunks.
- The test set is small (50 questions), so differences of a few percentage points between prompt versions aren't meaningful.
- LLM-as-judge grading can be wrong. The judge's reasoning is saved next to each verdict in `results/answers.jsonl` so it can be checked.

## Licence

Code: MIT. The PEP texts in `data/corpus/` are public domain (or CC0-1.0 where stated in each file).
