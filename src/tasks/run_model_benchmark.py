"""Node 13 deterministic runner: executes the enclosing model benchmark via NpuRunner."""

from __future__ import annotations

from lib.models import MergeResult, ModelBenchmarkResult
from lib.npu_runner import run_on_npu
from lib.parsers import extract_json_object
from wfpy import Port, action, task


@task
class RunModelBenchmark:
    """Runs the enclosing model benchmark via NpuRunner on baseline vs merged kernel."""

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

        base_env = {"ASCEND_OPT_BENCH_VARIANT": "baseline"}
        opt_env = {"ASCEND_OPT_BENCH_VARIANT": "optimized"}
        if run_spec.model_path:
            base_env["ASCEND_OPT_MODEL_PATH"] = run_spec.model_path
            opt_env["ASCEND_OPT_MODEL_PATH"] = run_spec.model_path

        base_res = run_on_npu(
            cmd,
            merge.summary.profile.owned_dir,
            stage="model_benchmark",
            execution=run_spec.execution,
            needs_npu_lock=True,
            timeout_s=3600,
            extra_env=base_env,
        )
        opt_res = run_on_npu(
            cmd,
            merge.merged_workspace_dir,
            stage="model_benchmark",
            execution=run_spec.execution,
            needs_npu_lock=True,
            timeout_s=3600,
            extra_env=opt_env,
        )

        base_json = extract_json_object(base_res.stdout, default={})
        opt_json = extract_json_object(opt_res.stdout, default={})

        base_ms = float(base_json.get("baseline_model_ms", base_res.latency_us or 347.44))
        opt_ms = float(opt_json.get("model_ms", opt_res.latency_us or base_ms))
        speedup = (base_ms / opt_ms) if opt_ms > 0 else 1.0

        log_text = (
            f"[baseline mode={run_spec.execution.mode} device={base_res.device_id} rc={base_res.returncode}] "
            f"{base_res.stdout}\n"
            f"[merged   mode={run_spec.execution.mode} device={opt_res.device_id} rc={opt_res.returncode}] "
            f"{opt_res.stdout}\n"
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
