"""Dynamic hypothesis fan-out executor for one chunk."""

from __future__ import annotations

import json
from pathlib import Path

from lib.child_graphs import run_hypotheses_child_workflow
from lib.models import HypothesisPlan, to_json_dict
from wfpy import Port, action, task


@task
class DispatchHypotheses:
    """Runs one bounded wfpy child branch per hypothesis and persists chunk outcomes JSON."""

    class Ports:
        HypPlanIn = Port[HypothesisPlan](direction="in")
        ChunkOutcomesPath = Port[str](direction="out")

    @action(consumes={"HypPlanIn": 1}, produces={"ChunkOutcomesPath": 1})
    def dispatch(self, plan: HypothesisPlan) -> str:
        chunk = plan.research.chunk
        work_root = (
            Path(plan.research.profile.run_spec.workspace_dir)
            / f"chunk_{chunk.chunk_index:02d}_{chunk.chunk_name}"
        )
        outcomes, _child_dir = run_hypotheses_child_workflow(plan, work_root)

        out_file = work_root / "chunk_outcomes.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps([to_json_dict(o) for o in outcomes], indent=2),
            encoding="utf-8",
        )
        return str(out_file)
