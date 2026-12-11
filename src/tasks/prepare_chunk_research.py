"""Node 7 fan-out head: loads chunk payload and feeds local RAG and WebResearchAgent in parallel."""

from __future__ import annotations

import json
from pathlib import Path

from lib.models import ChunkResearchMeta, ChunkSpec, ProfileSummary
from lib.paths import chunk_report_dir
from wfpy import Port, action, task


@task
class PrepareChunkResearch:
    """Loads one chunk payload and emits parallel inputs for RunRagQuery and WebResearchAgent."""

    class Ports:
        ChunkPayloadPath = Port[str](direction="in")
        ChunkMeta = Port[ChunkResearchMeta](direction="out")
        WebRequest = Port[str](direction="out")

    @action(
        consumes={"ChunkPayloadPath": 1},
        produces={"ChunkMeta": 1, "WebRequest": 1},
    )
    def prepare(self, payload_path: str) -> dict[str, object]:
        raw = json.loads(Path(str(payload_path)).read_text(encoding="utf-8"))
        profile = ProfileSummary.from_dict(raw["profile"])
        chunk = ChunkSpec.from_dict(raw["chunk"])

        cdir = chunk_report_dir(
            Path(profile.run_spec.report_dir),
            chunk.chunk_index,
            chunk.chunk_name,
        )
        cdir.mkdir(parents=True, exist_ok=True)

        meta = ChunkResearchMeta(
            profile=profile,
            chunk=chunk,
            chunk_report_dir=str(cdir),
        )
        web_payload = {
            "operator_name": profile.run_spec.operator_name,
            "reference_api": profile.run_spec.reference_api,
            "soc_version": profile.run_spec.soc_version,
            "chunk_id": f"{chunk.chunk_index:02d}-{chunk.chunk_name}",
            "dominant_pipe": chunk.dominant_pipe,
            "rationale": chunk.rationale,
            "stall_summary": profile.stall_summary,
            "code_snippet": chunk.code_snippet,
        }
        return {
            "ChunkMeta": meta,
            "WebRequest": json.dumps(web_payload, indent=2),
        }
