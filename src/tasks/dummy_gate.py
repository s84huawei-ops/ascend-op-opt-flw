"""Node 9 routing gate: passes confirmed bottlenecks to Node 10, skips non-bottlenecks."""

from __future__ import annotations

from lib.models import DummyAblationResult, HypothesisOutcome
from wfpy import Port, action, guard, task


@task
class DummyGate:
    """Routes Node 9 ablation results using Schedule, Priority, and pure guards."""

    class Ports:
        AblationIn = Port[DummyAblationResult](direction="in")
        ToOptimize = Port[DummyAblationResult](direction="out")
        SkippedOutcome = Port[HypothesisOutcome](direction="out")

    class Schedule:
        initial = "deciding"
        transitions = [
            ("deciding", "proceed", "done"),
            ("deciding", "skip", "done"),
        ]

    class Priority:
        rules = [["proceed", "skip"]]

    @action(consumes={"AblationIn": 1}, produces={"ToOptimize": 1})
    @guard(lambda self, ab: ab.bottleneck_confirmed)
    def proceed(self, ab: DummyAblationResult) -> DummyAblationResult:
        return ab

    @action(consumes={"AblationIn": 1}, produces={"SkippedOutcome": 1})
    def skip(self, ab: DummyAblationResult) -> HypothesisOutcome:
        hyp = ab.hypothesis
        return HypothesisOutcome(
            chunk_index=hyp.chunk_index,
            chunk_name=hyp.chunk_name,
            hyp_index=hyp.hyp_index,
            hyp_name=hyp.hyp_name,
            kind=hyp.kind,
            title=hyp.title,
            code_snippet=ab.research.chunk.code_snippet,
            research_summary=ab.research.summary_markdown,
            report_path=hyp.report_path,
            worktree_dir=ab.worktree_dir,
            patch_file="",
            bottleneck_confirmed=False,
            baseline_us=ab.baseline_us,
            dummy_us=ab.dummy_us,
            ceiling_speedup=ab.ceiling_speedup,
            optimization_attempted=False,
            succeeded=False,
            compiled=ab.compiled,
            accuracy_passed=False,
            optimized_us=ab.baseline_us,
            operator_speedup=1.0,
            ub_delta_bytes=0,
            attempts_used=0,
            optimization_description="",
            bottleneck_sentence="",
            success_sentence="",
            diagnostic=(
                f"Skipped after Node 9 dummy ablation (ceiling_speedup={ab.ceiling_speedup:.3f}x). "
                f"{ab.diagnostic}"
            ),
        )
