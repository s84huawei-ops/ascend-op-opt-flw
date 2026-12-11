"""Node 7 post-step: writes 00-research.md and prepares compact Node 8 hypothesis brief."""

from __future__ import annotations

import json
from pathlib import Path

from lib.models import RagContext, ResearchBrief
from lib.parsers import extract_json_object
from lib.reporting import write_chunk_research_md
from wfpy import Port, action, task


@task
class FinalizeResearch:
    """Parses ResearchChunkAgent output, writes 00-research.md, and feeds Node 8."""

    class Ports:
        RagIn = Port[RagContext](direction="in")
        AgentReply = Port[str](direction="in")
        ResearchOut = Port[ResearchBrief](direction="out")
        HypRequest = Port[str](direction="out")

    @action(
        consumes={"RagIn": 1, "AgentReply": 1},
        produces={"ResearchOut": 1, "HypRequest": 1},
    )
    def finalize(self, rag: RagContext, reply: str) -> dict[str, object]:
        data = extract_json_object(
            reply,
            default={
                "key_findings": ["Inspect pipe overlap and UB reuse opportunities."],
                "citations": [],
                "summary_markdown": reply[:600],
            },
        )
        findings = tuple(str(x) for x in data.get("key_findings", ()) if str(x).strip())
        citations = tuple(str(x) for x in data.get("citations", ()) if str(x).strip())
        summary_md = str(data.get("summary_markdown", "")).strip() or "No summary."

        research_md = str(Path(rag.chunk_report_dir) / "00-research.md")
        brief = ResearchBrief(
            profile=rag.profile,
            chunk=rag.chunk,
            chunk_report_dir=rag.chunk_report_dir,
            research_md_path=research_md,
            key_findings=findings,
            citations=citations,
            summary_markdown=summary_md,
        )
        write_chunk_research_md(brief)

        hyp_payload = {
            "chunk_id": f"{rag.chunk.chunk_index:02d}-{rag.chunk.chunk_name}",
            "dominant_pipe": rag.chunk.dominant_pipe,
            "code_snippet": rag.chunk.code_snippet,
            "baseline_us": rag.profile.baseline_us,
            "ub_used_bytes": rag.profile.ub_used_bytes,
            "ub_capacity_bytes": rag.profile.ub_capacity_bytes,
            "stall_summary": rag.profile.stall_summary,
            "research_summary": brief.summary_markdown,
            "key_findings": list(brief.key_findings),
        }
        return {
            "ResearchOut": brief,
            "HypRequest": json.dumps(hyp_payload, indent=2),
        }
