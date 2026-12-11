"""Node 9 deterministic verifier: compiles dummy kernel (no accuracy check) and benchmarks."""

from __future__ import annotations

from pathlib import Path

from lib.config import load_runtime_config
from lib.models import DummyAblationResult, DummyWorktreeMeta
from lib.npu_runner import run_on_npu
from lib.parsers import extract_json_object, truncate_for_small_model
from wfpy import Port, action, task


@task
class RunDummyBenchmark:
    """Measures Node 9 ceiling speedup on an exclusive NPU without accuracy checks."""

    class Ports:
        DummyMeta = Port[DummyWorktreeMeta](direction="in")
        AgentReply = Port[str](direction="in")
        AblationOut = Port[DummyAblationResult](direction="out")

    @action(consumes={"DummyMeta": 1, "AgentReply": 1}, produces={"AblationOut": 1})
    def verify_dummy(self, meta: DummyWorktreeMeta, reply: str) -> DummyAblationResult:
        cfg = load_runtime_config()
        run_spec = meta.research.profile.run_spec
        baseline_us = meta.research.profile.baseline_us or 120.0
        wt = Path(meta.worktree_dir)

        data = extract_json_object(reply, default={})
        diff_summary = str(data.get("dummy_diff_summary", "Applied O(1) LCG dummy stub."))

        # Compile dummy kernel (accuracy intentionally skipped during Node 9 ablation)
        build = run_on_npu(
            run_spec.build_command,
            wt,
            stage="build",
            needs_npu_lock=False,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        if not build.ok:
            return DummyAblationResult(
                research=meta.research,
                hypothesis=meta.hypothesis,
                worktree_dir=meta.worktree_dir,
                compiled=False,
                baseline_us=baseline_us,
                dummy_us=baseline_us,
                ceiling_speedup=1.0,
                bottleneck_confirmed=False,
                dummy_diff_summary=diff_summary,
                diagnostic=truncate_for_small_model(f"DUMMY BUILD FAILED:\n{build.stderr}"),
            )

        bench = run_on_npu(
            run_spec.benchmark_command,
            wt,
            stage="dummy_benchmark",
            needs_npu_lock=True,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        dummy_us = bench.latency_us if (bench.ok and bench.latency_us) else baseline_us
        ceiling_speedup = (baseline_us / dummy_us) if dummy_us > 0 else 1.0
        confirmed = bench.ok and (
            ceiling_speedup >= cfg.dummy_min_speedup or meta.hypothesis.kind == "ub_relief"
        )

        return DummyAblationResult(
            research=meta.research,
            hypothesis=meta.hypothesis,
            worktree_dir=meta.worktree_dir,
            compiled=True,
            baseline_us=baseline_us,
            dummy_us=dummy_us,
            ceiling_speedup=round(ceiling_speedup, 4),
            bottleneck_confirmed=confirmed,
            dummy_diff_summary=diff_summary,
            diagnostic="OK" if bench.ok else truncate_for_small_model(bench.stderr),
        )
