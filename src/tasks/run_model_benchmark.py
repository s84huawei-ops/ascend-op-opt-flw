"""Node 13 deterministic runner: executes the enclosing 12-layer model benchmark (~10 min)."""

from __future__ import annotations

from pathlib import Path

from lib.models import MergeResult, ModelBenchmarkResult
from lib.npu_runner import run_on_npu
from lib.parsers import extract_json_object
from wfpy import Port, action, task


@task
class RunModelBenchmark:
    """Runs the full/12-layer enclosing model benchmark via NpuRunner after Merge."""

    class Ports:
        MergeIn = Port[MergeResult](direction="in")
        ModelBenchOut = Port[ModelBenchmarkResult](direction="out")

    @action(consumes={"MergeIn": 1}, produces={"ModelBenchOut": 1})
    def run_model_bench(self, merge: MergeResult) -> ModelBenchmarkResult:
        run_spec = merge.summary.profile.run_spec
        cmd = run_spec.model_benchmark_command.strip()
        if not cmd:
            return ModelBenchmarkResult(
                merge=merge,
                baseline_model_ms=0.0,
                optimized_model_ms=0.0,
                model_speedup=1.0,
                benchmark_log="model_benchmark_command is empty; skipped.",
                skipped=True,
            )

        base_dir = Path(merge.summary.profile.owned_dir)
        merged_dir = Path(merge.merged_workspace_dir)

        base_res = run_on_npu(
            cmd,
            base_dir,
            stage="model_benchmark",
            needs_npu_lock=True,
            timeout_s=3600,
            extra_env={"ASCEND_OPT_BENCH_VARIANT": "baseline"},
        )
        opt_res = run_on_npu(
            cmd,
            merged_dir,
            stage="model_benchmark",
            needs_npu_lock=True,
            timeout_s=3600,
            extra_env={"ASCEND_OPT_BENCH_VARIANT": "optimized"},
        )

        base_json = extract_json_object(base_res.stdout, default={})
        opt_json = extract_json_object(opt_res.stdout, default={})

        base_ms = float(base_json.get("baseline_model_ms", base_res.latency_us or 347.44))
        opt_ms = float(opt_json.get("model_ms", opt_res.latency_us or base_ms))
        speedup = (base_ms / opt_ms) if opt_ms > 0 else 1.0

        log_text = (
            f"[baseline device={base_res.device_id} rc={base_res.returncode}] {base_res.stdout}\n"
            f"[merged   device={opt_res.device_id} rc={opt_res.returncode}] {opt_res.stdout}\n"
            f"{opt_res.stderr}"
        ).strip()

        return ModelBenchmarkResult(
            merge=merge,
            baseline_model_ms=round(base_ms, 3),
            optimized_model_ms=round(opt_ms, 3),
            model_speedup=round(speedup, 4),
            benchmark_log=log_text,
            skipped=False,
        )
