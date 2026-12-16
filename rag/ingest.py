"""Load documents (.rst, .md, .txt, .pdf) and split them into section-aware chunks."""
from __future__ import annotations

import json
import pathlib
import re
from dataclasses import asdict, dataclass

from . import config

# reStructuredText / Markdown section headings
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
_MD_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


@dataclass
class Chunk:
    id: str          # e.g. "pep-0572.rst#3"
    doc: str         # file name
    title: str       # document title
    section: str     # heading the chunk sits under
    text: str


def _doc_title(name: str, text: str) -> str:
    m = re.search(r"^Title:\s*(.+)$", text, re.MULTILINE)  # PEP header
    if m:
        pep = re.search(r"^PEP:\s*(\d+)", text, re.MULTILINE)
        return f"PEP {pep.group(1)}: {m.group(1).strip()}" if pep else m.group(1).strip()
    for line in text.splitlines():
        if line.strip():
            return line.strip().lstrip("# ")[:120]
    return name


def _sections(text: str) -> list[tuple[str, str]]:
    """Split text into (heading, body) pairs."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = [("Header", [])]
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        md = _MD_HEADING.match(line)
        if line.strip() and _RST_UNDERLINE.match(nxt) and len(nxt.strip()) >= len(line.strip()) - 2:
            sections.append((line.strip(), []))
            i += 2
            continue
        if md:
            sections.append((md.group(1).strip(), []))
            i += 1
            continue
        sections[-1][1].append(line)
        i += 1
    return [(h, "\n".join(b).strip()) for h, b in sections if "\n".join(b).strip()]


def _split(body: str, size: int, overlap: int) -> list[str]:
    """Pack paragraphs into windows of about `size` characters with overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    out: list[str] = []
    cur = ""
    for p in paras:
        while len(p) > size:  # a single huge paragraph
            if cur:
                out.append(cur)
                cur = ""
            out.append(p[:size])
            p = p[size - overlap:]
        if len(cur) + len(p) + 2 <= size:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            if cur:
                out.append(cur)
            tail = cur[-overlap:] if cur and overlap else ""
            cur = f"{tail}\n\n{p}".strip() if tail else p
    if cur:
        out.append(cur)
    return out


def read_document(path: pathlib.Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_document(name: str, text: str, size: int = config.CHUNK_CHARS,
                   overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    title = _doc_title(name, text)
    chunks: list[Chunk] = []
    for heading, body in _sections(text):
        for piece in _split(body, size, overlap):
            chunks.append(Chunk(f"{name}#{len(chunks)}", name, title, heading, piece))
    return chunks


def load_corpus(corpus_dir: pathlib.Path = config.CORPUS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.iterdir()):
        if path.suffix.lower() in {".rst", ".md", ".txt", ".pdf"}:
            chunks.extend(chunk_document(path.name, read_document(path)))
    return chunks


def save_chunks(chunks: list[Chunk], index_dir: pathlib.Path = config.INDEX_DIR) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(index_dir: pathlib.Path = config.INDEX_DIR) -> list[Chunk]:
    with open(index_dir / "chunks.jsonl", encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]
