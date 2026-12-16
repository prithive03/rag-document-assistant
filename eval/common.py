import json
import pathlib

EVAL_DIR = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR.parent / "results"


def load_questions(path: pathlib.Path = EVAL_DIR / "questions.jsonl") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
