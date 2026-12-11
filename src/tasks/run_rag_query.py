"""Node 7a local RAG branch: queries local BM25 papers/ index for one chunk."""

from __future__ import annotations

from pathlib import Path

from lib.models import ChunkResearchMeta, RagContext
from lib.rag import format_hits_markdown, query_papers
from wfpy import Port, action, task


@task
class RunRagQuery:
    """Retrieves compact local BM25 excerpts from papers/ in parallel with WebResearchAgent."""

    class Ports:
        ChunkMeta = Port[ChunkResearchMeta](direction="in")
        RagOut = Port[RagContext](direction="out")

    @action(consumes={"ChunkMeta": 1}, produces={"RagOut": 1})
    def query_rag(self, meta: ChunkResearchMeta) -> RagContext:
        profile = meta.profile
        chunk = meta.chunk
        query_text = (
            f"Ascend {profile.run_spec.soc_version} {profile.run_spec.operator_name} "
            f"{chunk.chunk_name} {chunk.dominant_pipe} {chunk.rationale} Unified Buffer"
        )
        hits = query_papers(
            query_text,
            Path(profile.run_spec.papers_dir),
            top_k=5,
            max_chars=2400,
        )
        excerpts_md = format_hits_markdown(hits)
        return RagContext(
            profile=profile,
            chunk=chunk,
            query=query_text,
            excerpts_markdown=excerpts_md,
            chunk_report_dir=meta.chunk_report_dir,
        )
