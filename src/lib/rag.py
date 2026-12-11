"""Lightweight zero-infrastructure BM25 RAG over the local ``papers/`` catalog.

Supports ``.md``, ``.txt``, and ``.pdf`` (via optional ``pypdf``) files.
Produces compact, citation-tagged excerpts tailored to small-model context budgets.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from lib.paths import RAG_INDEX_ROOT

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_SUPPORTED_EXTS = {".md", ".txt", ".pdf"}


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 1]


def _read_document(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]

            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages)
        except ImportError:
            return ""
    return ""


def _split_into_chunks(text: str, chunk_words: int = 180, overlap_words: int = 35) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    step = max(1, chunk_words - overlap_words)
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_words]).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_words >= len(words):
            break
    return chunks


@dataclass(frozen=True)
class RagHit:
    """One ranked excerpt returned by the local paper RAG."""

    source: str
    chunk_id: int
    score: float
    excerpt: str


def build_index(papers_dir: Path, index_path: Path | None = None) -> dict[str, object]:
    """Scan ``papers_dir`` and write a compact JSON BM25 index."""
    idx_file = index_path or (RAG_INDEX_ROOT / "papers_bm25.json")
    idx_file.parent.mkdir(parents=True, exist_ok=True)

    docs: list[dict[str, object]] = []
    if papers_dir.exists():
        for file_path in sorted(papers_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in _SUPPORTED_EXTS:
                continue
            if file_path.name.lower() == "readme.md":
                continue
            raw_text = _read_document(file_path)
            if not raw_text.strip():
                continue
            rel = str(file_path.relative_to(papers_dir)).replace("\\", "/")
            for cid, piece in enumerate(_split_into_chunks(raw_text)):
                tokens = _tokenize(piece)
                if not tokens:
                    continue
                docs.append(
                    {
                        "source": rel,
                        "chunk_id": cid,
                        "text": piece,
                        "length": len(tokens),
                        "tf": dict(Counter(tokens)),
                    }
                )

    df: Counter[str] = Counter()
    total_len = 0
    for d in docs:
        total_len += int(d["length"])  # type: ignore[arg-type]
        for term in d["tf"]:  # type: ignore[union-attr]
            df[term] += 1

    payload: dict[str, object] = {
        "papers_dir": str(papers_dir),
        "num_docs": len(docs),
        "avg_dl": (total_len / len(docs)) if docs else 0.0,
        "df": dict(df),
        "docs": docs,
    }
    idx_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def query_papers(
    query: str,
    papers_dir: Path,
    *,
    top_k: int = 5,
    max_chars: int = 2400,
    index_path: Path | None = None,
    rebuild: bool = False,
) -> list[RagHit]:
    """Query the local BM25 paper index (auto-building if missing or requested)."""
    idx_file = index_path or (RAG_INDEX_ROOT / "papers_bm25.json")
    if rebuild or not idx_file.exists():
        index_data = build_index(papers_dir, idx_file)
    else:
        index_data = json.loads(idx_file.read_text(encoding="utf-8"))
        if str(index_data.get("papers_dir")) != str(papers_dir):
            index_data = build_index(papers_dir, idx_file)

    docs = index_data.get("docs", [])
    if not docs:
        return []

    n_docs = len(docs)
    avg_dl = float(index_data.get("avg_dl", 1.0)) or 1.0
    df: dict[str, int] = index_data.get("df", {})  # type: ignore[assignment]
    q_terms = _tokenize(query)
    if not q_terms:
        return []

    k1 = 1.5
    b = 0.75
    scored: list[RagHit] = []
    for d in docs:
        tf: dict[str, int] = d["tf"]
        dl = int(d["length"])
        score = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq <= 0:
                continue
            doc_freq = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
            score += idf * (freq * (k1 + 1.0)) / denom
        if score > 0.0:
            scored.append(
                RagHit(
                    source=str(d["source"]),
                    chunk_id=int(d["chunk_id"]),
                    score=round(score, 4),
                    excerpt=str(d["text"]),
                )
            )

    scored.sort(key=lambda h: (-h.score, h.source, h.chunk_id))
    selected: list[RagHit] = []
    used_chars = 0
    for hit in scored[:top_k]:
        if used_chars + len(hit.excerpt) > max_chars and selected:
            break
        selected.append(hit)
        used_chars += len(hit.excerpt)
    return selected


def format_hits_markdown(hits: list[RagHit]) -> str:
    """Format RAG hits into a compact markdown block for Node 7."""
    if not hits:
        return "_No matching excerpts found in local `papers/` catalog._"
    lines: list[str] = []
    for i, hit in enumerate(hits, start=1):
        lines.append(f"### [{i}] `{hit.source}` (chunk #{hit.chunk_id}, BM25={hit.score:.2f})")
        lines.append(hit.excerpt.strip())
        lines.append("")
    return "\n".join(lines).strip()


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Local BM25 Paper RAG for ascend-op-opt-flow")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Build or refresh the BM25 index")
    p_idx.add_argument("--papers-dir", default="papers")

    p_q = sub.add_parser("query", help="Query the BM25 index")
    p_q.add_argument("text", help="Search query")
    p_q.add_argument("--papers-dir", default="papers")
    p_q.add_argument("--top-k", type=int, default=5)
    p_q.add_argument("--rebuild", action="store_true")

    args = parser.parse_args()
    papers_path = Path(args.papers_dir).resolve()
    if args.cmd == "index":
        data = build_index(papers_path)
        print(f"Indexed {data['num_docs']} chunks from {papers_path}")
    elif args.cmd == "query":
        hits = query_papers(args.text, papers_path, top_k=args.top_k, rebuild=args.rebuild)
        print(format_hits_markdown(hits))


if __name__ == "__main__":
    _cli()
