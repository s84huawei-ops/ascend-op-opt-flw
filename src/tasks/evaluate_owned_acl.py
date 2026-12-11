"""Node 4 deterministic evaluator: build -> torch-free check -> accuracy -> NPU benchmark."""

from __future__ import annotations

from pathlib import Path

from lib.config import load_runtime_config
from lib.models import OwnedSourceRequest, OwnedVerifyResult
from lib.npu_runner import run_on_npu
from lib.parsers import extract_json_object, truncate_for_small_model
from wfpy import Port, action, task


def _check_torch_free(owned_dir: Path) -> tuple[bool, str]:
    """Check candidate launcher scripts do not import torch or torch_npu."""
    for candidate in sorted(owned_dir.glob("*.py")):
        if "ref" in candidate.name.lower() or "compare" in candidate.name.lower():
            continue
        text = candidate.read_text(encoding="utf-8", errors="ignore")
        for forbidden in ("import torch", "from torch", "torch_npu"):
            if forbidden in text:
                return False, f"Forbidden import '{forbidden}' found in {candidate.name}"
    return True, "torch-free check passed"


@task
class EvaluateOwnedAcl:
    """Deterministically verifies Node 3 owned Ascend C build, torch-free launch, and accuracy."""

    class Ports:
        AttemptMeta = Port[OwnedSourceRequest](direction="in")
        AgentReply = Port[str](direction="in")
        EvalOut = Port[OwnedVerifyResult](direction="out")

    @action(consumes={"AttemptMeta": 1, "AgentReply": 1}, produces={"EvalOut": 1})
    def evaluate(self, req: OwnedSourceRequest, reply: str) -> OwnedVerifyResult:
        cfg = load_runtime_config()
        run_spec = req.run_spec
        data = extract_json_object(reply, default={})

        raw_owned = str(data.get("owned_dir", req.owned_dir)).strip() or req.owned_dir
        owned_dir = Path(raw_owned)
        if not owned_dir.is_absolute():
            owned_dir = Path(run_spec.workspace_dir) / raw_owned
        owned_dir.mkdir(parents=True, exist_ok=True)

        raw_kernel = str(data.get("kernel_file", "kernel.cpp")).strip() or "kernel.cpp"
        kernel_file = Path(raw_kernel)
        if not kernel_file.is_absolute():
            # Avoid double nesting if agent returned "owned_operator/kernel.cpp"
            candidate = owned_dir / kernel_file.name
            alt = Path(run_spec.workspace_dir) / kernel_file
            kernel_file = alt if alt.exists() else candidate

        if cfg.dry_run_npu and not kernel_file.exists():
            kernel_file.parent.mkdir(parents=True, exist_ok=True)
            kernel_file.write_text(
                "// Owned atomic Ascend C kernel (dry-run scaffold)\n"
                'extern "C" __global__ __aicore__ void quant_lightning_indexer_kernel() {\n'
                "    // Stage 1: MTE2 paged KV block load into UB\n"
                "    // Stage 2: Vector score reduction and Top-K selection\n"
                "}\n",
                encoding="utf-8",
            )

        # 1. Compile (no NPU lock needed)
        build = run_on_npu(
            str(data.get("build_script", run_spec.build_command)),
            owned_dir,
            stage="build",
            needs_npu_lock=False,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        if not build.ok:
            return OwnedVerifyResult(
                run_spec=run_spec,
                owned_dir=str(owned_dir),
                kernel_file=str(kernel_file),
                passed=False,
                compiled=False,
                torch_free=False,
                accuracy_passed=False,
                latency_us=0.0,
                attempts_used=req.attempt,
                diagnostic=truncate_for_small_model(
                    f"BUILD FAILED:\n{build.stderr}\n{build.stdout}"
                ),
            )

        # 2. Torch-free launch check
        tf_ok, tf_msg = _check_torch_free(owned_dir)
        if not tf_ok:
            return OwnedVerifyResult(
                run_spec=run_spec,
                owned_dir=str(owned_dir),
                kernel_file=str(kernel_file),
                passed=False,
                compiled=True,
                torch_free=False,
                accuracy_passed=False,
                latency_us=0.0,
                attempts_used=req.attempt,
                diagnostic=f"TORCH-FREE CHECK FAILED: {tf_msg}",
            )

        # 3. Numerical correctness on exclusive NPU
        acc = run_on_npu(
            run_spec.correctness_command,
            owned_dir,
            stage="correctness",
            needs_npu_lock=True,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        if not acc.ok:
            return OwnedVerifyResult(
                run_spec=run_spec,
                owned_dir=str(owned_dir),
                kernel_file=str(kernel_file),
                passed=False,
                compiled=True,
                torch_free=True,
                accuracy_passed=False,
                latency_us=0.0,
                attempts_used=req.attempt,
                diagnostic=truncate_for_small_model(
                    f"ACCURACY FAILED:\n{acc.stderr}\n{acc.stdout}"
                ),
            )

        # 4. Baseline timing check on exclusive NPU
        bench = run_on_npu(
            str(data.get("launch_script", run_spec.benchmark_command)),
            owned_dir,
            stage="owned_benchmark",
            needs_npu_lock=True,
            ub_capacity_bytes=run_spec.ub_capacity_bytes,
        )
        lat_us = bench.latency_us if bench.latency_us is not None else 120.0
        return OwnedVerifyResult(
            run_spec=run_spec,
            owned_dir=str(owned_dir),
            kernel_file=str(kernel_file),
            passed=bench.ok,
            compiled=True,
            torch_free=True,
            accuracy_passed=True,
            latency_us=lat_us,
            attempts_used=req.attempt,
            diagnostic="OK" if bench.ok else truncate_for_small_model(bench.stderr),
        )
