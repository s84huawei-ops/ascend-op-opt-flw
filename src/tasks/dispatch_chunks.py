"""Dynamic chunk fan-out executor: runs a bounded wfpy child graph per chunk."""

from __future__ import annotations

from pathlib import Path

from lib.child_graphs import run_chunks_child_workflow
from lib.models import AllHypothesesSummary, ChunkPlan
from wfpy import Port, action, task


@task
class DispatchChunks:
    """Executes one parallel wfpy child branch per logical kernel chunk."""

    class Ports:
        ChunkPlanIn = Port[ChunkPlan](direction="in")
        AllOutcomesOut = Port[AllHypothesesSummary](direction="out")

    @action(consumes={"ChunkPlanIn": 1}, produces={"AllOutcomesOut": 1})
    def dispatch(self, plan: ChunkPlan) -> AllHypothesesSummary:
        work_root = Path(plan.profile.run_spec.workspace_dir) / "chunks_fanout"
        outcomes, child_dir = run_chunks_child_workflow(plan, work_root)
        return AllHypothesesSummary(
            profile=plan.profile,
            outcomes=tuple(outcomes),
            child_run_dirs=(child_dir,),
        )
