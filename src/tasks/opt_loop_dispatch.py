"""Node 10 loop head: prepares clean isolated worktree on initial pass and merges Retry."""

from __future__ import annotations

import json
from pathlib import PurePosixPath

from lib.config import load_runtime_config
from lib.models import DummyAblationResult, OptAttemptRequest
from lib.npu_runner import format_execution_context
from lib.paths import create_isolated_workspace, join_target_path
from wfpy import Port, action, task


@task
class OptLoopDispatch:
    """Merges Initial (DummyAblationResult) and Retry (OptAttemptRequest) via Schedule."""

    class Ports:
        Initial = Port[DummyAblationResult](direction="in")
        Retry = Port[OptAttemptRequest](direction="in")
        AgentRequest = Port[str](direction="out")
        AttemptMeta = Port[OptAttemptRequest](direction="out")

    class Schedule:
        initial = "fresh"
        transitions = [
            ("fresh", "from_initial", "looping"),
            ("looping", "from_retry", "looping"),
        ]

    @staticmethod
    def _build(req: OptAttemptRequest) -> dict[str, object]:
        ab = req.ablation
        hyp = ab.hypothesis
        exec_target = ab.research.profile.run_spec.execution
        kernel_name = PurePosixPath(ab.research.profile.kernel_file.replace("\\", "/")).name
        kernel_in_wt = join_target_path(req.worktree_dir, kernel_name, execution=exec_target)
        payload = {
            "attempt": req.attempt,
            "worktree_dir": req.worktree_dir,
            "kernel_file": kernel_in_wt,
            "chunk_id": f"{hyp.chunk_index:02d}-{hyp.chunk_name}",
            "hyp_id": f"{hyp.hyp_index:02d}-{hyp.hyp_name}",
            "kind": hyp.kind,
            "title": hyp.title,
            "mechanism": hyp.mechanism,
            "expected_effect": hyp.expected_effect,
            "code_snippet": ab.research.chunk.code_snippet,
            "baseline_us": ab.baseline_us,
            "ceiling_speedup": ab.ceiling_speedup,
            "ub_used_bytes": ab.research.profile.ub_used_bytes,
            "ub_capacity_bytes": ab.research.profile.ub_capacity_bytes,
            "execution": format_execution_context(exec_target, req.worktree_dir),
            "previous_error": req.previous_error,
        }
        return {
            "AgentRequest": json.dumps(payload, indent=2),
            "AttemptMeta": req,
        }

    @action(consumes={"Initial": 1}, produces={"AgentRequest": 1, "AttemptMeta": 1})
    def from_initial(self, ab: DummyAblationResult) -> dict[str, object]:
        cfg = load_runtime_config()
        hyp = ab.hypothesis
        exec_target = ab.research.profile.run_spec.execution
        opt_dir = join_target_path(
            ab.research.profile.run_spec.workspace_dir,
            f"chunk_{hyp.chunk_index:02d}_{hyp.chunk_name}",
            f"hyp_{hyp.hyp_index:02d}_{hyp.hyp_name}",
            "opt_worktree",
            execution=exec_target,
        )
        wt = create_isolated_workspace(
            ab.research.profile.owned_dir,
            opt_dir,
            execution=exec_target,
            dry_run=cfg.dry_run_npu,
        )
        wt_str = (
            str(wt).replace("\\", "/")
            if (exec_target.is_remote and not cfg.dry_run_npu)
            else str(wt)
        )
        req = OptAttemptRequest(
            ablation=ab,
            worktree_dir=wt_str,
            attempt=1,
            previous_error="",
        )
        return self._build(req)

    @action(consumes={"Retry": 1}, produces={"AgentRequest": 1, "AttemptMeta": 1})
    def from_retry(self, retry_req: OptAttemptRequest) -> dict[str, object]:
        return self._build(retry_req)
