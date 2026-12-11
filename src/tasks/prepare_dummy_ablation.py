"""Node 9 pre-step: creates an isolated dummy-ablation worktree and builds agent request."""

from __future__ import annotations

import json
from pathlib import Path

from lib.models import DummyWorktreeMeta, HypothesisSpec, ResearchBrief
from lib.paths import create_isolated_workspace
from wfpy import Port, action, task


@task
class PrepareDummyAblation:
    """Loads one hypothesis payload and creates an isolated worktree for Node 9."""

    class Ports:
        HypPayloadPath = Port[str](direction="in")
        DummyMeta = Port[DummyWorktreeMeta](direction="out")
        DummyRequest = Port[str](direction="out")

    @action(
        consumes={"HypPayloadPath": 1},
        produces={"DummyMeta": 1, "DummyRequest": 1},
    )
    def prepare(self, payload_path: str) -> dict[str, object]:
        raw = json.loads(Path(str(payload_path)).read_text(encoding="utf-8"))
        research = ResearchBrief.from_dict(raw["research"])
        hyp = HypothesisSpec.from_dict(raw["hypothesis"])

        source_dir = Path(research.profile.owned_dir)
        dest_dir = (
            Path(research.profile.run_spec.workspace_dir)
            / f"chunk_{hyp.chunk_index:02d}_{hyp.chunk_name}"
            / f"hyp_{hyp.hyp_index:02d}_{hyp.hyp_name}"
            / "dummy_worktree"
        )
        wt = create_isolated_workspace(source_dir, dest_dir)

        meta = DummyWorktreeMeta(
            research=research,
            hypothesis=hyp,
            worktree_dir=str(wt),
        )
        req = {
            "worktree_dir": str(wt),
            "kernel_file": str(wt / Path(research.profile.kernel_file).name),
            "chunk_id": f"{hyp.chunk_index:02d}-{hyp.chunk_name}",
            "hyp_id": f"{hyp.hyp_index:02d}-{hyp.hyp_name}",
            "title": hyp.title,
            "kind": hyp.kind,
            "code_snippet": research.chunk.code_snippet,
            "dummy_strategy": hyp.dummy_strategy,
        }
        return {
            "DummyMeta": meta,
            "DummyRequest": json.dumps(req, indent=2),
        }
