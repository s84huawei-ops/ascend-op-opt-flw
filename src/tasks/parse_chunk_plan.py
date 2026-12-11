"""Node 6 parser: validates logical chunks and assigns deterministic 01, 02... indices."""

from __future__ import annotations

from lib.models import ChunkPlan, ChunkSpec, ProfileSummary
from lib.parsers import extract_json_list
from lib.paths import slugify
from wfpy import Port, action, task


@task
class ParseChunkPlan:
    """Converts SplitChunksAgent JSON output into a deterministically indexed ChunkPlan."""

    class Ports:
        ProfileIn = Port[ProfileSummary](direction="in")
        AgentReply = Port[str](direction="in")
        ChunkPlanOut = Port[ChunkPlan](direction="out")

    @action(consumes={"ProfileIn": 1, "AgentReply": 1}, produces={"ChunkPlanOut": 1})
    def parse_chunks(self, profile: ProfileSummary, reply: str) -> ChunkPlan:
        raw_items = extract_json_list(reply, default=[])
        chunks: list[ChunkSpec] = []
        for idx, item in enumerate(raw_items, start=1):
            if not isinstance(item, dict):
                continue
            name = slugify(str(item.get("chunk_name", f"chunk-{idx}")), 40)
            chunks.append(
                ChunkSpec(
                    chunk_index=idx,
                    chunk_name=name,
                    file_path=str(item.get("file_path", profile.kernel_file)),
                    start_line=int(item.get("start_line", 1)),
                    end_line=int(item.get("end_line", 1)),
                    code_snippet=str(item.get("code_snippet", "")),
                    dominant_pipe=str(item.get("dominant_pipe", "unknown")),
                    rationale=str(item.get("rationale", "")),
                )
            )
        if not chunks:
            chunks.append(
                ChunkSpec(
                    chunk_index=1,
                    chunk_name="full-kernel",
                    file_path=profile.kernel_file,
                    start_line=1,
                    end_line=1,
                    code_snippet="// Full kernel fallback chunk",
                    dominant_pipe="unknown",
                    rationale="Fallback single chunk when splitter returned an empty list.",
                )
            )
        return ChunkPlan(profile=profile, chunks=tuple(chunks))
