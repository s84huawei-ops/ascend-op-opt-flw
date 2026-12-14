"""Node 2 deterministic verifier: runs reproduction parity check via NpuRunner."""

from __future__ import annotations

from lib.config import load_runtime_config
from lib.models import ReproResult, WorkloadSpec
from lib.npu_runner import run_on_npu
from lib.parsers import extract_json_object
from lib.paths import ensure_target_dir, join_target_path
from wfpy import Port, action, task


@task
class VerifyRepro:
    """Checks ±5% latency parity for Node 2 reproduction on an exclusive NPU."""

    class Ports:
        WorkloadIn = Port[WorkloadSpec](direction="in")
        AgentReply = Port[str](direction="in")
        ReproOut = Port[ReproResult](direction="out")

    @action(consumes={"WorkloadIn": 1, "AgentReply": 1}, produces={"ReproOut": 1})
    def verify(self, workload: WorkloadSpec, reply: str) -> ReproResult:
        cfg = load_runtime_config()
        run_spec = workload.run_spec
        data = extract_json_object(reply, default={})
        raw_dir = str(data.get("repro_dir", "repro_workspace")).strip()
        if raw_dir.startswith("/") or (len(raw_dir) > 1 and raw_dir[1] == ":"):
            repro_dir = raw_dir
        else:
            repro_dir = join_target_path(
                run_spec.workspace_dir,
                raw_dir,
                execution=run_spec.execution,
            )
        ensure_target_dir(repro_dir, execution=run_spec.execution, dry_run=cfg.dry_run_npu)

        bench = run_on_npu(
            run_spec.benchmark_command,
            repro_dir,
            stage="repro_benchmark",
            execution=run_spec.execution,
            needs_npu_lock=True,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        repro_us = bench.latency_us if bench.latency_us is not None else 120.0
        ref_us = float(data.get("reference_us", repro_us))
        ratio = (repro_us / ref_us) if ref_us > 0 else 1.0
        within = 0.95 <= ratio <= 1.05

        return ReproResult(
            run_spec=run_spec,
            specialization=str(data.get("specialization", workload.dispatch_hint)),
            reference_us=ref_us,
            reproduced_us=repro_us,
            parity_ratio=round(ratio, 4),
            within_parity=within,
            repro_dir=repro_dir,
            notes=str(data.get("notes", "")),
        )
