"""Node 7 join task: combines local paper RAG excerpts and WebResearchAgent W3 output."""

from __future__ import annotations

import json

from lib.models import RagContext
from lib.parsers import extract_json_object, truncate_for_small_model
from wfpy import Port, action, task


@task
class MergeResearchInputs:
    """AND-joins RunRagQuery (papers/) and WebResearchAgent (W3) into ResearchChunkAgent."""

    class Ports:
        RagIn = Port[RagContext](direction="in")
        WebReply = Port[str](direction="in")
        RagOut = Port[RagContext](direction="out")
        ResearchRequest = Port[str](direction="out")

    @action(
        consumes={"RagIn": 1, "WebReply": 1},
        produces={"RagOut": 1, "ResearchRequest": 1},
    )
    def merge(self, rag: RagContext, web_reply: str) -> dict[str, object]:
        web_data = extract_json_object(
            web_reply,
            default={
                "web_findings": [],
                "citations": [],
                "web_summary": truncate_for_small_model(web_reply, 800),
            },
        )
        profile = rag.profile
        chunk = rag.chunk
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
            "local_paper_rag_excerpts": rag.excerpts_markdown,
            "web_research": {
                "web_findings": list(web_data.get("web_findings", ())),
                "citations": list(web_data.get("citations", ())),
                "web_summary": str(web_data.get("web_summary", "")),
            },
        }
        return {
            "RagOut": rag,
            "ResearchRequest": json.dumps(request_payload, indent=2),
        }
