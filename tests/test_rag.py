"""Unit tests for the zero-infrastructure local BM25 paper RAG."""

from __future__ import annotations

from pathlib import Path

from lib.rag import build_index, format_hits_markdown, query_papers


def test_bm25_rag_indexes_and_ranks_papers(tmp_path: Path) -> None:
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "ascend_ub_tiling.md").write_text(
        "Ascend AI Core Unified Buffer double buffering overlaps MTE2 HBM page loads "
        "with Vector SIMD compute using ping-pong TQue slots.",
        encoding="utf-8",
    )
    (papers / "unrelated_note.txt").write_text(
        "General notes about distributed checkpoint storage over object buckets.",
        encoding="utf-8",
    )

    idx_path = tmp_path / "idx.json"
    info = build_index(papers, index_path=idx_path)
    assert info["num_docs"] == 2

    hits = query_papers(
        "Unified Buffer double buffering MTE2",
        papers,
        top_k=3,
        index_path=idx_path,
    )
    assert len(hits) >= 1
    assert hits[0].source == "ascend_ub_tiling.md"

    md = format_hits_markdown(hits)
    assert "ascend_ub_tiling.md" in md
    assert "BM25=" in md
