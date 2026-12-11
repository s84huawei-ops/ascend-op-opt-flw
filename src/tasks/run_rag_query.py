"""Node 7 pre-step: loads chunk payload, creates chunk report dir, queries local paper RAG."""

from __future__ import annotations

import json
from pathlib import Path

from lib.models import ChunkSpec, ProfileSummary, RagContext
from lib.paths import chunk_report_dir
from lib.rag import format_hits_markdown, query_papers
from wfpy import Port, action, task


@task
class RunRagQuery:
    """Retrieves compact local BM25 excerpts from papers/ and formats the Node 7 brief."""

    class Ports:
        ChunkPayloadPath = Port[str](direction="in")
        RagOut = Port[RagContext](direction="out")
        ResearchRequest = Port[str](direction="out")

    @action(
        consumes={"ChunkPayloadPath": 1},
        produces={"RagOut": 1, "ResearchRequest": 1},
    )
    def query_rag(self, payload_path: str) -> dict[str, object]:
        raw = json.loads(Path(str(payload_path)).read_text(encoding="utf-8"))
        profile = ProfileSummary.from_dict(raw["profile"])
        chunk = ChunkSpec.from_dict(raw["chunk"])

        cdir = chunk_report_dir(
            Path(profile.run_spec.report_dir),
            chunk.chunk_index,
            chunk.chunk_name,
        )
        cdir.mkdir(parents=True, exist_ok=True)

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

        rag_ctx = RagContext(
            profile=profile,
            chunk=chunk,
            query=query_text,
            excerpts_markdown=excerpts_md,
            chunk_report_dir=str(cdir),
        )
        request_payload = {
            "operator_name": profile.run_spec.operator_name,
            "soc_version": profile.run_spec.soc_version,
            "chunk_id": f"{chunk.chunk_index:02d}-{chunk.chunk_name}",
            "dominant_pipe": chunk.dominant_pipe,
            "rationale": chunk.rationale,
            "profile_metrics": {
                "baseline_us": profile.baseline_us,
                "ub_used_bytes": profile.ub_used_bytes,
                "ub_capacity_bytes": profile.ub_capacity_bytes,
                "mte2_ratio": profile.mte2_ratio,
                "vector_ratio": profile.vector_ratio,
                "cube_ratio": profile.cube_ratio,
                "stall_summary": profile.stall_summary,
            },
            "code_snippet": chunk.code_snippet,
            "local_paper_rag_excerpts": excerpts_md,
        }
        return {
            "RagOut": rag_ctx,
            "ResearchRequest": json.dumps(request_payload, indent=2),
        }
