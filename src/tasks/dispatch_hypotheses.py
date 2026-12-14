"""Dynamic hypothesis fan-out executor for one chunk."""

from __future__ import annotations

import json

from lib.child_graphs import run_hypotheses_child_workflow
from lib.config import load_runtime_config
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
        cfg = load_runtime_config()
        chunk = plan.research.chunk
        # Short local directory under out_dir (safe on Windows MAX_PATH and remote ssh_docker).
        work_root = cfg.out_dir / "ch" / f"c{chunk.chunk_index:02d}"
        outcomes, _child_dir = run_hypotheses_child_workflow(plan, work_root)

        out_file = work_root / "outcomes.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps([to_json_dict(o) for o in outcomes], indent=2),
            encoding="utf-8",
        )
        return str(out_file)
