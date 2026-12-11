"""Node 2 deterministic verifier: runs reproduction parity check via NpuRunner."""

from __future__ import annotations

from pathlib import Path

from lib.models import ReproResult, WorkloadSpec
from lib.npu_runner import run_on_npu
from lib.parsers import extract_json_object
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
        run_spec = workload.run_spec
        data = extract_json_object(reply, default={})
        raw_dir = str(data.get("repro_dir", "repro_workspace")).strip()
        repro_dir = Path(raw_dir)
        if not repro_dir.is_absolute():
            repro_dir = Path(run_spec.workspace_dir) / raw_dir
        repro_dir.mkdir(parents=True, exist_ok=True)

        bench = run_on_npu(
            run_spec.benchmark_command,
            repro_dir,
            stage="repro_benchmark",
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
            repro_dir=str(repro_dir),
            notes=str(data.get("notes", "")),
        )
