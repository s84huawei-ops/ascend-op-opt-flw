"""Node 11 deterministic fail-fast evaluator: compile -> numerical correctness -> NPU speedup."""

from __future__ import annotations

from lib.config import load_runtime_config
from lib.models import HypothesisOutcome, OptAttemptRequest, OptEvalToken
from lib.npu_runner import run_on_npu
from lib.parsers import extract_json_object, truncate_for_small_model
from lib.paths import join_target_path
from wfpy import Port, action, task


@task
class EvaluateOptimization:
    """Evaluates a Node 10 optimization proposal via fail-fast compile, accuracy, and benchmark."""

    class Ports:
        AttemptMeta = Port[OptAttemptRequest](direction="in")
        AgentReply = Port[str](direction="in")
        EvalOut = Port[OptEvalToken](direction="out")

    @action(consumes={"AttemptMeta": 1, "AgentReply": 1}, produces={"EvalOut": 1})
    def evaluate(self, req: OptAttemptRequest, reply: str) -> OptEvalToken:
        cfg = load_runtime_config()
        ab = req.ablation
        hyp = ab.hypothesis
        profile = ab.research.profile
        run_spec = profile.run_spec
        exec_target = run_spec.execution

        data = extract_json_object(reply, default={})
        raw_patch = str(data.get("patch_file", "optimization.patch")).strip()
        if raw_patch.startswith("/") or (len(raw_patch) > 1 and raw_patch[1] == ":"):
            patch_path_str = raw_patch
        else:
            patch_path_str = join_target_path(req.worktree_dir, raw_patch, execution=exec_target)
        opt_summary = str(data.get("optimization_summary", hyp.mechanism))

        bottleneck_s = (
            f"In chunk `{hyp.chunk_index:02d}-{hyp.chunk_name}`, dummy ablation confirmed "
            f"`{hyp.title}` as a bottleneck with `{ab.ceiling_speedup:.3f}x` ceiling speedup "
            f"(`{ab.baseline_us:.2f} us` -> `{ab.dummy_us:.2f} us`)."
        )

        def _make(
            *,
            succeeded: bool,
            compiled: bool,
            accuracy_passed: bool,
            opt_us: float,
            ub_delta: int,
            diag: str,
        ) -> OptEvalToken:
            speedup = (ab.baseline_us / opt_us) if opt_us > 0 else 1.0
            success_s = (
                f"Implementing the `{hyp.kind}` optimization achieved `{speedup:.3f}x` "
                f"operator speedup (`{opt_us:.2f} us`, UB `{ub_delta:+d} B`)."
                if succeeded
                else ""
            )
            outcome = HypothesisOutcome(
                chunk_index=hyp.chunk_index,
                chunk_name=hyp.chunk_name,
                hyp_index=hyp.hyp_index,
                hyp_name=hyp.hyp_name,
                kind=hyp.kind,
                title=hyp.title,
                code_snippet=ab.research.chunk.code_snippet,
                research_summary=ab.research.summary_markdown,
                report_path=hyp.report_path,
                worktree_dir=req.worktree_dir,
                patch_file=patch_path_str,
                bottleneck_confirmed=True,
                baseline_us=ab.baseline_us,
                dummy_us=ab.dummy_us,
                ceiling_speedup=ab.ceiling_speedup,
                optimization_attempted=True,
                succeeded=succeeded,
                compiled=compiled,
                accuracy_passed=accuracy_passed,
                optimized_us=opt_us,
                operator_speedup=round(speedup, 4),
                ub_delta_bytes=ub_delta,
                attempts_used=req.attempt,
                optimization_description=opt_summary,
                bottleneck_sentence=bottleneck_s,
                success_sentence=success_s,
                diagnostic=diag,
            )
            return OptEvalToken(request=req, outcome=outcome)

        # 1. Fail-fast compile
        build = run_on_npu(
            run_spec.build_command,
            req.worktree_dir,
            stage="build",
            execution=exec_target,
            needs_npu_lock=False,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        if not build.ok:
            return _make(
                succeeded=False,
                compiled=False,
                accuracy_passed=False,
                opt_us=ab.baseline_us,
                ub_delta=0,
                diag=truncate_for_small_model(f"COMPILE FAILED:\n{build.stderr}\n{build.stdout}"),
            )

        # 2. Fail-fast numerical accuracy check
        acc = run_on_npu(
            run_spec.correctness_command,
            req.worktree_dir,
            stage="correctness",
            execution=exec_target,
            needs_npu_lock=True,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        if not acc.ok:
            return _make(
                succeeded=False,
                compiled=True,
                accuracy_passed=False,
                opt_us=ab.baseline_us,
                ub_delta=0,
                diag=truncate_for_small_model(f"ACCURACY FAILED:\n{acc.stderr}\n{acc.stdout}"),
            )

        # 3. Exclusive NPU operator benchmark
        bench = run_on_npu(
            run_spec.benchmark_command,
            req.worktree_dir,
            stage="opt_benchmark",
            execution=exec_target,
            needs_npu_lock=True,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        opt_us = bench.latency_us if (bench.ok and bench.latency_us) else ab.baseline_us
        ub_used = (
            bench.ub_used_bytes
            if bench.ub_used_bytes is not None
            else (build.ub_used_bytes or profile.ub_used_bytes)
        )
        ub_delta = ub_used - profile.ub_used_bytes
        speedup = (ab.baseline_us / opt_us) if opt_us > 0 else 1.0

        if hyp.kind == "ub_relief":
            passed = bench.ok and (
                speedup >= 0.98 and (ub_delta < 0 or speedup >= cfg.opt_min_speedup)
            )
        else:
            passed = bench.ok and speedup >= cfg.opt_min_speedup

        diag = (
            "OK"
            if passed
            else (
                f"NO SPEEDUP: operator_speedup={speedup:.4f}x < threshold "
                f"{cfg.opt_min_speedup:.4f}x (opt_us={opt_us:.3f}, baseline_us={ab.baseline_us:.3f}, "
                f"ub_delta={ub_delta:+d}B). {bench.stderr}"
            )
        )
        return _make(
            succeeded=passed,
            compiled=True,
            accuracy_passed=True,
            opt_us=opt_us,
            ub_delta=ub_delta,
            diag=truncate_for_small_model(diag),
        )
