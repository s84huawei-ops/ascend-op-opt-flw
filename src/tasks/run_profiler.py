"""Node 5 deterministic NPU measurement + msprof profiler runner & parser."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

from lib.config import load_runtime_config
from lib.models import OwnedVerifyResult, ProfileSummary
from lib.npu_runner import format_execution_context, run_on_npu
from lib.parsers import extract_json_object, truncate_for_small_model
from wfpy import Port, action, task


def _read_kernel_source(owned: OwnedVerifyResult, *, dry_run: bool) -> str:
    exec_target = owned.run_spec.execution
    if exec_target.is_remote and not dry_run and exec_target.ssh_host:
        proc = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                exec_target.ssh_host,
                f"cat {shlex.quote(owned.kernel_file)}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout
        return "// remote kernel source unavailable; inspect via execution.example_exec"
    kp = Path(owned.kernel_file)
    if kp.exists():
        return kp.read_text(encoding="utf-8", errors="ignore")
    return "// kernel source unavailable"


@task
class RunProfiler:
    """Runs unprofiled baseline timing and msprof profiling via NpuRunner."""

    class Ports:
        OwnedIn = Port[OwnedVerifyResult](direction="in")
        AgentReply = Port[str](direction="in")
        ProfileOut = Port[ProfileSummary](direction="out")
        SplitRequest = Port[str](direction="out")

    @action(
        consumes={"OwnedIn": 1, "AgentReply": 1},
        produces={"ProfileOut": 1, "SplitRequest": 1},
    )
    def run_profile(self, owned: OwnedVerifyResult, reply: str) -> dict[str, object]:
        cfg = load_runtime_config()
        run_spec = owned.run_spec
        cfg_data = extract_json_object(reply, default={})

        bench_cmd = str(cfg_data.get("benchmark_command", run_spec.benchmark_command))
        prof_cmd = str(cfg_data.get("profile_command", run_spec.profile_command))

        bench = run_on_npu(
            bench_cmd,
            owned.owned_dir,
            stage="baseline_benchmark",
            execution=run_spec.execution,
            needs_npu_lock=True,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        prof = run_on_npu(
            prof_cmd,
            owned.owned_dir,
            stage="profile",
            execution=run_spec.execution,
            needs_npu_lock=True,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        prof_json = extract_json_object(prof.stdout, default={})
        baseline_us = (
            bench.latency_us
            if bench.latency_us is not None
            else float(prof_json.get("latency_us", 120.0))
        )
        ub_used = int(prof_json.get("ub_used_bytes", prof.ub_used_bytes or 163840))

        # Always store local summary alongside reports so remote ssh_docker works cleanly
        raw_prof_path = Path(run_spec.report_dir) / "profile_summary.json"
        raw_prof_path.parent.mkdir(parents=True, exist_ok=True)
        raw_prof_path.write_text(
            json.dumps(
                {
                    "baseline_us": baseline_us,
                    "ub_used_bytes": ub_used,
                    "prof_stdout": prof.stdout,
                    "prof_stderr": prof.stderr,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        summary = ProfileSummary(
            run_spec=run_spec,
            owned_dir=owned.owned_dir,
            kernel_file=owned.kernel_file,
            baseline_us=baseline_us,
            ub_used_bytes=ub_used,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
            mte2_ratio=float(prof_json.get("mte2_ratio", 0.0)),
            vector_ratio=float(prof_json.get("vector_ratio", 0.0)),
            cube_ratio=float(prof_json.get("cube_ratio", 0.0)),
            scalar_ratio=float(prof_json.get("scalar_ratio", 0.0)),
            fixpipe_ratio=float(prof_json.get("fixpipe_ratio", 0.0)),
            stall_summary=str(prof_json.get("stall_summary", "No profiler stall summary.")),
            raw_profile_path=str(raw_prof_path),
        )

        kernel_code = _read_kernel_source(owned, dry_run=cfg.dry_run_npu)
        split_brief = {
            "operator_name": run_spec.operator_name,
            "kernel_file": owned.kernel_file,
            "baseline_us": summary.baseline_us,
            "ub_used_bytes": summary.ub_used_bytes,
            "ub_capacity_bytes": summary.ub_capacity_bytes,
            "pipes": {
                "mte2_ratio": summary.mte2_ratio,
                "vector_ratio": summary.vector_ratio,
                "cube_ratio": summary.cube_ratio,
                "scalar_ratio": summary.scalar_ratio,
                "fixpipe_ratio": summary.fixpipe_ratio,
            },
            "stall_summary": summary.stall_summary,
            "execution": format_execution_context(run_spec.execution, owned.owned_dir),
            "kernel_source": truncate_for_small_model(kernel_code, 6000),
        }
        return {
            "ProfileOut": summary,
            "SplitRequest": json.dumps(split_brief, indent=2),
        }
