"""Node 12 merge & UB-relief state-machine controller.

Incrementally composes winning patches in descending order of operator speedup.
If applying a patch triggers a Unified Buffer (UB) overflow or high UB pressure
regression, routes the merged workspace to UbReliefAgent before re-testing.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from lib.config import load_runtime_config
from lib.models import (
    AllHypothesesSummary,
    HypothesisOutcome,
    MergeResult,
    MergeStepRecord,
)
from lib.npu_runner import format_execution_context, run_on_npu
from lib.parsers import extract_json_object
from lib.paths import create_isolated_workspace, join_target_path
from wfpy import Port, action, task


def _hyp_uid(o: HypothesisOutcome) -> str:
    return f"{o.chunk_index:02d}-{o.chunk_name}/{o.hyp_index:02d}-{o.hyp_name}"


@task
class MergeController:
    """Orchestrates greedy patch merging with an optional UB-relief micro-loop."""

    ub_relief_budget: int  # parameter

    # Per-actor mutable state (deep-copied per instance by wfpy)
    _summary: AllHypothesesSummary | None = None
    _pending: list[HypothesisOutcome] = []
    _current: HypothesisOutcome | None = None
    _merged_dir: str = ""
    _snapshot_dir: str = ""
    _applied: list[str] = []
    _steps: list[MergeStepRecord] = []
    _best_us: float = 0.0
    _best_ub: int = 0
    _ub_retries_current: int = 0
    _ub_relief_total: int = 0

    class Ports:
        SummaryIn = Port[AllHypothesesSummary](direction="in")
        PatchReply = Port[str](direction="in")
        UbReply = Port[str](direction="in")
        ToMergeAgent = Port[str](direction="out")
        ToUbReliefAgent = Port[str](direction="out")
        MergedOut = Port[MergeResult](direction="out")

    class Schedule:
        initial = "init"
        transitions = [
            ("init", "start_merge", "merging"),
            ("merging", "on_patch_reply", "merging"),
            ("merging", "on_ub_reply", "merging"),
        ]

    def _save_snapshot(self) -> None:
        assert self._summary is not None
        cfg = load_runtime_config()
        exec_target = self._summary.profile.run_spec.execution
        if exec_target.is_remote and not cfg.dry_run_npu:
            create_isolated_workspace(
                self._merged_dir,
                self._snapshot_dir,
                execution=exec_target,
                dry_run=False,
            )
            return
        src = Path(self._merged_dir)
        snap = Path(self._snapshot_dir)
        if snap.exists():
            shutil.rmtree(snap, ignore_errors=True)
        shutil.copytree(src, snap)

    def _restore_snapshot(self) -> None:
        assert self._summary is not None
        cfg = load_runtime_config()
        exec_target = self._summary.profile.run_spec.execution
        if exec_target.is_remote and not cfg.dry_run_npu:
            create_isolated_workspace(
                self._snapshot_dir,
                self._merged_dir,
                execution=exec_target,
                dry_run=False,
            )
            return
        src = Path(self._merged_dir)
        snap = Path(self._snapshot_dir)
        if snap.exists():
            if src.exists():
                shutil.rmtree(src, ignore_errors=True)
            shutil.copytree(snap, src)

    def _finish(self) -> dict[str, object]:
        assert self._summary is not None
        baseline_us = self._summary.profile.baseline_us or 120.0
        merged_us = self._best_us if self._best_us > 0 else baseline_us
        speedup = (baseline_us / merged_us) if merged_us > 0 else 1.0
        result = MergeResult(
            summary=self._summary,
            merged_workspace_dir=self._merged_dir,
            applied_hypotheses=tuple(self._applied),
            ub_relief_invocations=self._ub_relief_total,
            baseline_us=baseline_us,
            merged_us=round(merged_us, 4),
            final_operator_speedup=round(speedup, 4),
            final_ub_used_bytes=self._best_ub,
            steps=tuple(self._steps),
        )
        return {"MergedOut": result}

    def _dispatch_next_or_finish(self) -> dict[str, object]:
        assert self._summary is not None
        if not self._pending:
            return self._finish()

        self._current = self._pending.pop(0)
        self._ub_retries_current = 0
        self._save_snapshot()

        exec_target = self._summary.profile.run_spec.execution
        req = {
            "merged_workspace_dir": self._merged_dir,
            "already_applied": list(self._applied),
            "candidate_id": _hyp_uid(self._current),
            "candidate_kind": self._current.kind,
            "candidate_worktree": self._current.worktree_dir,
            "candidate_patch_file": self._current.patch_file,
            "candidate_summary": self._current.optimization_description,
            "current_merged_us": self._best_us,
            "current_ub_used_bytes": self._best_ub,
            "ub_capacity_bytes": self._summary.profile.ub_capacity_bytes,
            "execution": format_execution_context(exec_target, self._merged_dir),
        }
        return {"ToMergeAgent": json.dumps(req, indent=2)}

    def _evaluate_merged(self, *, after_ub_relief: bool, agent_note: str) -> dict[str, object]:
        assert self._summary is not None
        assert self._current is not None
        cfg = load_runtime_config()
        run_spec = self._summary.profile.run_spec
        exec_target = run_spec.execution
        baseline_us = self._summary.profile.baseline_us or 120.0
        cand_id = _hyp_uid(self._current)

        # In dry-run mode, simulate UB_RELIEF_APPLIED marker when coming back from UbReliefAgent
        if after_ub_relief and cfg.dry_run_npu:
            marker = Path(self._merged_dir) / "ub_relief_applied.patch"
            marker.write_text("// UB_RELIEF_APPLIED\n", encoding="utf-8")

        build = run_on_npu(
            run_spec.build_command,
            self._merged_dir,
            stage="build",
            execution=exec_target,
            needs_npu_lock=False,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )

        # Trigger UB-relief micro-loop if compile hit Unified Buffer overflow
        if build.ub_overflow and self._ub_retries_current < self.ub_relief_budget:
            self._ub_retries_current += 1
            self._ub_relief_total += 1
            ub_req = {
                "merged_workspace_dir": self._merged_dir,
                "candidate_id": cand_id,
                "ub_capacity_bytes": run_spec.ub_capacity_bytes,
                "reported_ub_used_bytes": build.ub_used_bytes,
                "ub_relief_attempt": self._ub_retries_current,
                "compiler_error": build.stderr,
                "execution": format_execution_context(exec_target, self._merged_dir),
                "available_ub_relief_hypotheses": [
                    {
                        "id": _hyp_uid(o),
                        "description": o.optimization_description,
                        "patch_file": o.patch_file,
                    }
                    for o in self._summary.outcomes
                    if o.kind == "ub_relief" and o.succeeded
                ],
            }
            return {"ToUbReliefAgent": json.dumps(ub_req, indent=2)}

        if not build.ok:
            self._restore_snapshot()
            self._steps.append(
                MergeStepRecord(
                    hyp_id=cand_id,
                    action="skipped_conflict",
                    merged_us=self._best_us,
                    speedup_vs_baseline=round(baseline_us / self._best_us, 4),
                    ub_used_bytes=self._best_ub,
                    note=f"Build failed after merge: {build.stderr[:180]}",
                )
            )
            return self._dispatch_next_or_finish()

        acc = run_on_npu(
            run_spec.correctness_command,
            self._merged_dir,
            stage="correctness",
            execution=exec_target,
            needs_npu_lock=True,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        if not acc.ok:
            self._restore_snapshot()
            self._steps.append(
                MergeStepRecord(
                    hyp_id=cand_id,
                    action="skipped_conflict",
                    merged_us=self._best_us,
                    speedup_vs_baseline=round(baseline_us / self._best_us, 4),
                    ub_used_bytes=self._best_ub,
                    note=f"Accuracy mismatch after merge: {acc.stderr[:180]}",
                )
            )
            return self._dispatch_next_or_finish()

        bench = run_on_npu(
            run_spec.benchmark_command,
            self._merged_dir,
            stage="merge_benchmark",
            execution=exec_target,
            needs_npu_lock=True,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        new_us = bench.latency_us if (bench.ok and bench.latency_us) else self._best_us
        new_ub = (
            bench.ub_used_bytes
            if bench.ub_used_bytes is not None
            else (build.ub_used_bytes or self._best_ub)
        )

        improves = new_us <= self._best_us
        ub_relief_win = (
            self._current.kind == "ub_relief"
            and new_ub < self._best_ub
            and new_us <= self._best_us * 1.01
        )
        if bench.ok and (improves or ub_relief_win):
            self._best_us = new_us
            self._best_ub = new_ub
            self._applied.append(cand_id)
            self._steps.append(
                MergeStepRecord(
                    hyp_id=cand_id,
                    action="applied_after_ub_relief" if after_ub_relief else "applied",
                    merged_us=round(new_us, 4),
                    speedup_vs_baseline=round(baseline_us / new_us, 4),
                    ub_used_bytes=new_ub,
                    note=agent_note,
                )
            )
        else:
            self._restore_snapshot()
            self._steps.append(
                MergeStepRecord(
                    hyp_id=cand_id,
                    action="skipped_regression",
                    merged_us=round(self._best_us, 4),
                    speedup_vs_baseline=round(baseline_us / self._best_us, 4),
                    ub_used_bytes=self._best_ub,
                    note=(
                        f"Merged latency {new_us:.3f} us regressed vs current best "
                        f"{self._best_us:.3f} us."
                    ),
                )
            )
        return self._dispatch_next_or_finish()

    @action(
        consumes={"SummaryIn": 1},
        produces={"ToMergeAgent": 1, "MergedOut": 1},
    )
    def start_merge(self, summary: AllHypothesesSummary) -> dict[str, object]:
        cfg = load_runtime_config()
        self._summary = summary
        self._best_us = summary.profile.baseline_us or 120.0
        self._best_ub = summary.profile.ub_used_bytes
        self._applied = []
        self._steps = []
        self._ub_relief_total = 0

        exec_target = summary.profile.run_spec.execution
        merged_dst = join_target_path(
            summary.profile.run_spec.workspace_dir,
            "merged_final",
            "workspace",
            execution=exec_target,
        )
        snap_dst = join_target_path(
            summary.profile.run_spec.workspace_dir,
            "merged_final",
            "snapshot",
            execution=exec_target,
        )
        wt = create_isolated_workspace(
            summary.profile.owned_dir,
            merged_dst,
            execution=exec_target,
            dry_run=cfg.dry_run_npu,
        )
        self._merged_dir = (
            str(wt).replace("\\", "/")
            if (exec_target.is_remote and not cfg.dry_run_npu)
            else str(wt)
        )
        self._snapshot_dir = snap_dst

        winners = [o for o in summary.outcomes if o.succeeded]
        winners.sort(key=lambda o: (-o.operator_speedup, o.chunk_index, o.hyp_index))
        self._pending = winners
        return self._dispatch_next_or_finish()

    @action(
        consumes={"PatchReply": 1},
        produces={"ToMergeAgent": 1, "ToUbReliefAgent": 1, "MergedOut": 1},
    )
    def on_patch_reply(self, reply: str) -> dict[str, object]:
        data = extract_json_object(reply, default={"merged": True, "note": "Applied patch."})
        note = str(data.get("note", "Applied patch."))
        if not data.get("merged", True):
            assert self._summary is not None and self._current is not None
            baseline_us = self._summary.profile.baseline_us or 120.0
            self._restore_snapshot()
            self._steps.append(
                MergeStepRecord(
                    hyp_id=_hyp_uid(self._current),
                    action="skipped_conflict",
                    merged_us=round(self._best_us, 4),
                    speedup_vs_baseline=round(baseline_us / self._best_us, 4),
                    ub_used_bytes=self._best_ub,
                    note=note,
                )
            )
            return self._dispatch_next_or_finish()
        return self._evaluate_merged(after_ub_relief=False, agent_note=note)

    @action(
        consumes={"UbReply": 1},
        produces={"ToMergeAgent": 1, "ToUbReliefAgent": 1, "MergedOut": 1},
    )
    def on_ub_reply(self, reply: str) -> dict[str, object]:
        data = extract_json_object(reply, default={"ub_relief_summary": "Applied UB relief."})
        note = f"UB relief: {data.get('ub_relief_summary', 'Applied UB relief.')}"
        return self._evaluate_merged(after_ub_relief=True, agent_note=note)
