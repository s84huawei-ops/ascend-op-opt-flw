"""Node 8 post-step: deterministically numbers hypotheses 01, 02... per chunk."""

from __future__ import annotations

from pathlib import Path

from lib.models import HypothesisPlan, HypothesisSpec, ResearchBrief
from lib.parsers import extract_json_list
from lib.paths import hypothesis_report_path, slugify
from wfpy import Port, action, task


@task
class AssignHypothesisIds:
    """Assigns collision-free 01-..., 02-... IDs and report paths to chunk hypotheses."""

    class Ports:
        ResearchIn = Port[ResearchBrief](direction="in")
        AgentReply = Port[str](direction="in")
        HypPlanOut = Port[HypothesisPlan](direction="out")

    @action(consumes={"ResearchIn": 1, "AgentReply": 1}, produces={"HypPlanOut": 1})
    def assign_ids(self, research: ResearchBrief, reply: str) -> HypothesisPlan:
        raw_items = extract_json_list(reply, default=[])
        chunk_dir = Path(research.chunk_report_dir)
        chunk_dir.mkdir(parents=True, exist_ok=True)

        hyps: list[HypothesisSpec] = []
        for idx, item in enumerate(raw_items, start=1):
            if not isinstance(item, dict):
                continue
            name = slugify(str(item.get("hyp_name", f"hypothesis-{idx}")), 48)
            kind = str(item.get("kind", "speedup")).strip().lower()
            if kind not in {"speedup", "ub_relief"}:
                kind = "speedup"
            rep_path = hypothesis_report_path(chunk_dir, idx, name)
            hyps.append(
                HypothesisSpec(
                    chunk_index=research.chunk.chunk_index,
                    chunk_name=research.chunk.chunk_name,
                    hyp_index=idx,
                    hyp_name=name,
                    kind=kind,
                    title=str(item.get("title", name)),
                    mechanism=str(item.get("mechanism", "")),
                    expected_effect=str(item.get("expected_effect", "")),
                    dummy_strategy=str(item.get("dummy_strategy", "")),
                    report_path=str(rep_path),
                )
            )
        return HypothesisPlan(research=research, hypotheses=tuple(hyps))
