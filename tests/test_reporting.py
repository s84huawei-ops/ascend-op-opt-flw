"""Unit tests verifying exact report layout and 1-sentence / 2-sentence Report.md rules."""

from __future__ import annotations

from pathlib import Path

from lib.models import (
    AllHypothesesSummary,
    HypothesisOutcome,
    MergeResult,
    MergeStepRecord,
    ModelBenchmarkResult,
    ProfileSummary,
    RunSpec,
)
from lib.reporting import write_hypothesis_report_md, write_main_report_md


def test_report_layout_and_sentence_rules(tmp_path: Path) -> None:
    rep_dir = tmp_path / "glm53-quant-lightning-indexer"
    chunk_dir = rep_dir / "01-kv-page-load"
    chunk_dir.mkdir(parents=True)

    run_spec = RunSpec(
        model_name="glm53",
        model_path="/mnt/paas/models/glm53",
        operator_name="quant-lightning-indexer",
        reference_api="torch_npu.npu_quant_lightning_indexer",
        soc_version="Ascend950DT_9582",
        cann_root="/usr/local/Ascend",
        owned_source_dir="",
        workload_description="test",
        shapes=(),
        build_command="bash build.sh",
        correctness_command="bash run_correctness.sh",
        benchmark_command="bash run_benchmark.sh",
        profile_command="bash run_profile.sh",
        model_benchmark_command="bash run_glm_12layer_bench.sh",
        papers_dir=str(tmp_path),
        reports_root=str(tmp_path),
        ub_capacity_bytes=262144,
        workspace_dir=str(tmp_path / "ws"),
        report_dir=str(rep_dir),
    )
    profile = ProfileSummary(
        run_spec=run_spec,
        owned_dir=str(tmp_path / "owned"),
        kernel_file="kernel.cpp",
        baseline_us=120.0,
        ub_used_bytes=163840,
        ub_capacity_bytes=262144,
        mte2_ratio=0.64,
        vector_ratio=0.52,
        cube_ratio=0.41,
        scalar_ratio=0.14,
        fixpipe_ratio=0.19,
        stall_summary="MTE2 stalls",
        raw_profile_path="profile.json",
    )

    h1 = HypothesisOutcome(
        chunk_index=1,
        chunk_name="kv-page-load",
        hyp_index=1,
        hyp_name="ping-pong",
        kind="speedup",
        title="Ping-pong prefetch",
        code_snippet="DataCopy(...);",
        research_summary="Double buffering hides HBM latency.",
        report_path=str(chunk_dir / "01-ping-pong.md"),
        worktree_dir=str(tmp_path / "wt1"),
        patch_file="p1.patch",
        bottleneck_confirmed=True,
        baseline_us=120.0,
        dummy_us=96.0,
        ceiling_speedup=1.25,
        optimization_attempted=True,
        succeeded=True,
        compiled=True,
        accuracy_passed=True,
        optimized_us=104.0,
        operator_speedup=1.1538,
        ub_delta_bytes=16384,
        attempts_used=1,
        optimization_description="Added ping-pong UB queues.",
        bottleneck_sentence="Dummy ablation confirmed KV load bottleneck at 1.250x ceiling.",
        success_sentence="Ping-pong buffering achieved 1.154x operator speedup.",
        diagnostic="OK",
    )
    h2 = HypothesisOutcome(
        chunk_index=1,
        chunk_name="kv-page-load",
        hyp_index=2,
        hyp_name="failed-opt",
        kind="speedup",
        title="Vectorized index pack",
        code_snippet="Pack(...);",
        research_summary="Vector packing notes.",
        report_path=str(chunk_dir / "02-failed-opt.md"),
        worktree_dir=str(tmp_path / "wt2"),
        patch_file="p2.patch",
        bottleneck_confirmed=True,
        baseline_us=120.0,
        dummy_us=110.0,
        ceiling_speedup=1.0909,
        optimization_attempted=True,
        succeeded=False,
        compiled=True,
        accuracy_passed=True,
        optimized_us=121.0,
        operator_speedup=0.9917,
        ub_delta_bytes=0,
        attempts_used=3,
        optimization_description="Tried vector pack.",
        bottleneck_sentence="Dummy ablation confirmed index pack bottleneck at 1.091x ceiling.",
        success_sentence="",
        diagnostic="NO SPEEDUP",
    )
    h3 = HypothesisOutcome(
        chunk_index=1,
        chunk_name="kv-page-load",
        hyp_index=3,
        hyp_name="not-bottleneck",
        kind="speedup",
        title="Scalar loop unroll",
        code_snippet="for (...) {}",
        research_summary="Unroll notes.",
        report_path=str(chunk_dir / "03-not-bottleneck.md"),
        worktree_dir=str(tmp_path / "wt3"),
        patch_file="",
        bottleneck_confirmed=False,
        baseline_us=120.0,
        dummy_us=119.5,
        ceiling_speedup=1.004,
        optimization_attempted=False,
        succeeded=False,
        compiled=True,
        accuracy_passed=False,
        optimized_us=120.0,
        operator_speedup=1.0,
        ub_delta_bytes=0,
        attempts_used=0,
        optimization_description="",
        bottleneck_sentence="",
        success_sentence="",
        diagnostic="Skipped after Node 9",
    )

    for h in (h1, h2, h3):
        write_hypothesis_report_md(h)

    merge = MergeResult(
        summary=AllHypothesesSummary(profile=profile, outcomes=(h1, h2, h3)),
        merged_workspace_dir=str(tmp_path / "merged"),
        applied_hypotheses=("01-kv-page-load/01-ping-pong",),
        ub_relief_invocations=0,
        baseline_us=120.0,
        merged_us=104.0,
        final_operator_speedup=1.1538,
        final_ub_used_bytes=180224,
        steps=(
            MergeStepRecord(
                hyp_id="01-kv-page-load/01-ping-pong",
                action="applied",
                merged_us=104.0,
                speedup_vs_baseline=1.1538,
                ub_used_bytes=180224,
                note="Applied cleanly",
            ),
        ),
    )
    model_bench = ModelBenchmarkResult(
        merge=merge,
        baseline_model_ms=347.44,
        optimized_model_ms=323.20,
        model_speedup=1.075,
        benchmark_log="12-layer GLM benchmark OK",
    )

    main_path = write_main_report_md(model_bench)
    text = main_path.read_text(encoding="utf-8")

    # h1 passed Node 9 AND Node 11/12 -> both sentences present
    assert "Dummy ablation confirmed KV load bottleneck at 1.250x ceiling." in text
    assert "Ping-pong buffering achieved 1.154x operator speedup." in text
    # h2 passed Node 9 only -> first sentence present, no second success sentence
    assert "Dummy ablation confirmed index pack bottleneck at 1.091x ceiling." in text
    # h3 failed Node 9 -> excluded from main Report.md bullet list
    assert "03-not-bottleneck" not in text
    # Winning hypothesis report backfilled with 12-layer model speedup
    h1_text = Path(h1.report_path).read_text(encoding="utf-8")
    assert "1.075x" in h1_text
