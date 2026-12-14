"""End-to-end offline wfpy workflow tests (mock transport + dry-run NPU).

Verifies:
1. Full pipeline (Nodes 1-14) produces the exact report folder tree with 0 leftover queues.
2. From-owned pipeline (Nodes 5-14) skips Nodes 1-4 cleanly with 0 leftover queues.
3. Node 9 non-bottleneck skip path exits cleanly without entering Node 10/11.
4. Node 10 <-> 11 repair loop respects max_retries on persistent compile failure.
5. Node 12 Merge triggers UB-relief micro-loop on Unified Buffer overflow and recovers.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from lib.paths import REPO_ROOT


def _run_subprocess_py(
    code: str, env_overrides: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["ASCEND_OPT_TRANSPORT"] = "mock"
    env["ASCEND_OPT_DRY_RUN_NPU"] = "1"
    env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _write_test_config(tmp_path: Path, owned_dir: str = "") -> Path:
    papers = tmp_path / "papers"
    papers.mkdir(exist_ok=True)
    (papers / "ascend_mte2.md").write_text(
        "Ping-pong double buffering in Unified Buffer overlaps MTE2 KV page loads "
        "with Vector TopK reduction on Ascend 950DT.",
        encoding="utf-8",
    )
    cfg = {
        "model_name": "glm53-test",
        "operator_name": "lightning-indexer",
        "reference_api": "torch_npu.npu_quant_lightning_indexer",
        "soc_version": "Ascend950DT_9582",
        "cann_root": "/usr/local/Ascend/ascend-toolkit/latest",
        "owned_source_dir": owned_dir,
        "workload_description": "Test decode/prefill workload",
        "shapes": [{"name": "decode_kv2k", "q_len": 1, "kv_len": 2048}],
        "build_command": "bash build.sh",
        "correctness_command": "bash run_correctness.sh",
        "benchmark_command": "bash run_benchmark.sh",
        "profile_command": "bash run_profile.sh",
        "model_benchmark_command": "bash run_glm_12layer_bench.sh",
        "papers_dir": str(papers),
        "reports_root": str(tmp_path / "reports"),
        "ub_capacity_bytes": 262144,
    }
    cfg_path = tmp_path / "run_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_path


def test_full_optimize_operator_mock_end_to_end(tmp_path: Path) -> None:
    cfg_path = _write_test_config(tmp_path)
    out_dir = tmp_path / "wf-out"
    code = (
        "from wfpy import run\n"
        "from optimize_operator import optimize_operator\n"
        f"res = run(optimize_operator, out_dir=r'{out_dir}', run_id='full-e2e')\n"
        "assert 'ReportFile' in res and len(res['ReportFile']) == 1\n"
        "assert 'Summary' in res and len(res['Summary']) == 1\n"
        "print(res['Summary'][0])\n"
    )
    proc = _run_subprocess_py(code, {"ASCEND_OPT_CONFIG": str(cfg_path)})
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # Verify zero leftover queues in wfpy queue trace
    qfile = out_dir / "full-e2e" / "run.wf-queues.json"
    assert qfile.exists(), "Expected run.wf-queues.json to be written"
    qdata = json.loads(qfile.read_text(encoding="utf-8"))
    assert qdata.get("leftovers", []) == [], f"Unexpected leftover queues: {qdata.get('leftovers')}"

    # Verify exact report directory structure
    op_rep = tmp_path / "reports" / "glm53-test-lightning-indexer"
    assert (op_rep / "Report.md").exists()
    assert (op_rep / "01-kv-page-load" / "00-research.md").exists()
    assert (op_rep / "01-kv-page-load" / "01-mte2-ping-pong-prefetch.md").exists()
    assert (op_rep / "01-kv-page-load" / "02-ub-buffer-reuse.md").exists()
    assert (op_rep / "02-topk-vector-select" / "00-research.md").exists()
    assert (op_rep / "02-topk-vector-select" / "01-mte2-ping-pong-prefetch.md").exists()

    main_md = (op_rep / "Report.md").read_text(encoding="utf-8")
    assert "Confirmed Bottlenecks & Winning Optimizations" in main_md
    assert "Merge & Unified Buffer Composition Trace" in main_md
    assert "Enclosing model benchmark (12-layer)" in main_md


def test_from_owned_mock_end_to_end(tmp_path: Path) -> None:
    owned_dir = tmp_path / "my_owned_op"
    owned_dir.mkdir()
    (owned_dir / "kernel.cpp").write_text("// owned kernel\n", encoding="utf-8")
    cfg_path = _write_test_config(tmp_path, owned_dir=str(owned_dir))
    out_dir = tmp_path / "wf-out"
    code = (
        "from wfpy import run\n"
        "from optimize_from_owned import optimize_from_owned\n"
        f"res = run(optimize_from_owned, out_dir=r'{out_dir}', run_id='from-owned-e2e')\n"
        "assert len(res['ReportFile']) == 1\n"
    )
    proc = _run_subprocess_py(code, {"ASCEND_OPT_CONFIG": str(cfg_path)})
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    qdata = json.loads(
        (out_dir / "from-owned-e2e" / "run.wf-queues.json").read_text(encoding="utf-8")
    )
    assert qdata.get("leftovers", []) == []
    assert (tmp_path / "reports" / "glm53-test-lightning-indexer" / "Report.md").exists()


def test_hypothesis_eval_skip_and_retry_loops(tmp_path: Path) -> None:
    owned_dir = tmp_path / "owned"
    owned_dir.mkdir()
    (owned_dir / "kernel.cpp").write_text("// NO_BOTTLENECK\n", encoding="utf-8")
    rep_dir = tmp_path / "reports" / "m-op" / "01-chunk"
    rep_dir.mkdir(parents=True)

    payload = {
        "research": {
            "profile": {
                "run_spec": {
                    "model_name": "m",
                    "operator_name": "op",
                    "reference_api": "api",
                    "soc_version": "Ascend950DT_9582",
                    "cann_root": "",
                    "owned_source_dir": str(owned_dir),
                    "workload_description": "",
                    "shapes": [],
                    "build_command": "bash build.sh",
                    "correctness_command": "bash run_correctness.sh",
                    "benchmark_command": "bash run_benchmark.sh",
                    "profile_command": "bash run_profile.sh",
                    "model_benchmark_command": "",
                    "papers_dir": str(tmp_path),
                    "reports_root": str(tmp_path / "reports"),
                    "ub_capacity_bytes": 262144,
                    "workspace_dir": str(tmp_path / "ws"),
                    "report_dir": str(tmp_path / "reports" / "m-op"),
                },
                "owned_dir": str(owned_dir),
                "kernel_file": str(owned_dir / "kernel.cpp"),
                "baseline_us": 120.0,
                "ub_used_bytes": 163840,
                "ub_capacity_bytes": 262144,
                "mte2_ratio": 0.5,
                "vector_ratio": 0.5,
                "cube_ratio": 0.2,
                "scalar_ratio": 0.1,
                "fixpipe_ratio": 0.1,
                "stall_summary": "test",
                "raw_profile_path": "p.json",
            },
            "chunk": {
                "chunk_index": 1,
                "chunk_name": "chunk",
                "file_path": str(owned_dir / "kernel.cpp"),
                "start_line": 1,
                "end_line": 10,
                "code_snippet": "// NO_BOTTLENECK",
                "dominant_pipe": "MTE2",
                "rationale": "test",
            },
            "chunk_report_dir": str(rep_dir),
            "research_md_path": str(rep_dir / "00-research.md"),
            "key_findings": ["f1"],
            "citations": ["c1"],
            "summary_markdown": "summary",
        },
        "hypothesis": {
            "chunk_index": 1,
            "chunk_name": "chunk",
            "hyp_index": 1,
            "hyp_name": "no-gain",
            "kind": "speedup",
            "title": "No gain hyp",
            "mechanism": "noop",
            "expected_effect": "none",
            "dummy_strategy": "lcg",
            "report_path": str(rep_dir / "01-no-gain.md"),
        },
    }
    pfile = tmp_path / "hyp_skip.json"
    pfile.write_text(json.dumps(payload), encoding="utf-8")

    # Case 1: Node 9 dummy ablation shows no bottleneck -> skipped cleanly
    out_dir = tmp_path / "wf-skip"
    code_skip = (
        "import json\n"
        "from pathlib import Path\n"
        "from wfpy import run\n"
        "from workflows.hypothesis_eval import hypothesis_eval\n"
        f"res = run(hypothesis_eval, inputs={{'HypPayloadPath': r'{pfile}'}}, out_dir=r'{out_dir}', run_id='skip')\n"
        "out = json.loads(Path(res['OutcomePath'][0]).read_text())\n"
        "assert out['bottleneck_confirmed'] is False\n"
        "assert out['optimization_attempted'] is False\n"
    )
    proc = _run_subprocess_py(code_skip, {})
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}"
    qdata = json.loads((out_dir / "skip" / "run.wf-queues.json").read_text(encoding="utf-8"))
    assert qdata.get("leftovers", []) == []

    # Case 2: Node 11 fails with FORCE_REGRESSION -> retries max_retries=2 times then gives up cleanly
    (owned_dir / "kernel.cpp").write_text("// FORCE_REGRESSION\n", encoding="utf-8")
    out_dir_retry = tmp_path / "wf-retry"
    code_retry = (
        "import json\n"
        "from pathlib import Path\n"
        "from wfpy import run\n"
        "from workflows.hypothesis_eval import hypothesis_eval\n"
        f"res = run(hypothesis_eval, inputs={{'HypPayloadPath': r'{pfile}'}}, out_dir=r'{out_dir_retry}', run_id='retry')\n"
        "out = json.loads(Path(res['OutcomePath'][0]).read_text())\n"
        "assert out['bottleneck_confirmed'] is True\n"
        "assert out['succeeded'] is False\n"
        "assert out['attempts_used'] == 3\n"
    )
    proc2 = _run_subprocess_py(code_retry, {"ASCEND_OPT_OPT_RETRIES": "2"})
    assert proc2.returncode == 0, f"STDERR:\n{proc2.stderr}"
    qdata2 = json.loads(
        (out_dir_retry / "retry" / "run.wf-queues.json").read_text(encoding="utf-8")
    )
    assert qdata2.get("leftovers", []) == []


def test_merge_triggers_ub_relief_on_ub_overflow(tmp_path: Path) -> None:
    owned_dir = tmp_path / "owned_ub"
    owned_dir.mkdir()
    # Marker triggers UB overflow during build until UB_RELIEF_APPLIED is written by MergeController
    (owned_dir / "kernel.cpp").write_text("// UB_OVERFLOW_TEST\n", encoding="utf-8")
    rep_dir = tmp_path / "reports" / "m-op"
    (rep_dir / "01-chunk").mkdir(parents=True)
    out_dir = tmp_path / "wf-ub"

    code = f"""
from pathlib import Path
from wfpy import run
from lib.models import AllHypothesesSummary, HypothesisOutcome, ProfileSummary, RunSpec
from workflows.merge_and_report import merge_and_report

rs = RunSpec(
    model_name="m", model_path="", operator_name="op", reference_api="api", soc_version="Ascend950DT_9582",
    cann_root="", owned_source_dir=r"{owned_dir}", workload_description="", shapes=(),
    build_command="bash build.sh", correctness_command="bash run_correctness.sh",
    benchmark_command="bash run_benchmark.sh", profile_command="bash run_profile.sh",
    model_benchmark_command="bash run_glm_12layer_bench.sh",
    papers_dir=r"{tmp_path}", reports_root=r"{tmp_path / "reports"}",
    ub_capacity_bytes=262144, workspace_dir=r"{tmp_path / "ws"}", report_dir=r"{rep_dir}",
)
prof = ProfileSummary(
    run_spec=rs, owned_dir=r"{owned_dir}", kernel_file=r"{owned_dir / "kernel.cpp"}",
    baseline_us=120.0, ub_used_bytes=200000, ub_capacity_bytes=262144,
    mte2_ratio=0.6, vector_ratio=0.5, cube_ratio=0.3, scalar_ratio=0.1, fixpipe_ratio=0.1,
    stall_summary="high UB", raw_profile_path="p.json",
)
h1 = HypothesisOutcome(
    chunk_index=1, chunk_name="chunk", hyp_index=1, hyp_name="dbuf", kind="speedup",
    title="Double buffer", code_snippet="...", research_summary="...",
    report_path=r"{rep_dir / "01-chunk" / "01-dbuf.md"}", worktree_dir=r"{owned_dir}",
    patch_file="p.patch", bottleneck_confirmed=True, baseline_us=120.0, dummy_us=95.0,
    ceiling_speedup=1.26, optimization_attempted=True, succeeded=True, compiled=True,
    accuracy_passed=True, optimized_us=102.0, operator_speedup=1.176, ub_delta_bytes=65536,
    attempts_used=1, optimization_description="Double buffer",
    bottleneck_sentence="Bottleneck confirmed.", success_sentence="Achieved 1.176x speedup.",
    diagnostic="OK",
)
summary = AllHypothesesSummary(profile=prof, outcomes=(h1,))
res = run(merge_and_report, inputs={{"SummaryIn": summary}}, out_dir=r"{out_dir}", run_id="ub-test")
report_text = Path(str(res["ReportFile"][0])).read_text(encoding="utf-8")
assert "applied_after_ub_relief" in report_text, report_text
assert "UB-relief cycles used: `1`" in report_text, report_text
"""
    proc = _run_subprocess_py(code, {"ASCEND_OPT_UB_RELIEF_RETRIES": "2"})
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    qdata = json.loads((out_dir / "ub-test" / "run.wf-queues.json").read_text(encoding="utf-8"))
    assert qdata.get("leftovers", []) == []
