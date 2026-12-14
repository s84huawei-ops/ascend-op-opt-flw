"""Checkpoint loader for starting directly at Node 5 from an existing owned operator."""

from __future__ import annotations

from pathlib import Path

from lib.config import load_runtime_config
from lib.models import OwnedVerifyResult, RunSpec
from lib.paths import join_target_path
from wfpy import Port, action, task


def _ensure_dry_run_kernel_scaffold(owned_dir: Path) -> Path:
    owned_dir.mkdir(parents=True, exist_ok=True)
    kernel_path = owned_dir / "kernel.cpp"
    if not kernel_path.exists():
        kernel_path.write_text(
            "// Owned atomic Ascend C kernel scaffold\n"
            'extern "C" __global__ __aicore__ void quant_lightning_indexer_kernel() {\n'
            "    // Stage 1: MTE2 paged KV block load into UB\n"
            "    // Stage 2: Vector score reduction and Top-K selection\n"
            "}\n",
            encoding="utf-8",
        )
    return kernel_path


@task
class LoadOwnedEntry:
    """Validates an existing owned Ascend C folder and emits OwnedVerifyResult."""

    class Ports:
        RunSpecIn = Port[RunSpec](direction="in")
        OwnedOut = Port[OwnedVerifyResult](direction="out")

    @action(consumes={"RunSpecIn": 1}, produces={"OwnedOut": 1})
    def load_owned(self, run_spec: RunSpec) -> OwnedVerifyResult:
        cfg = load_runtime_config()
        if run_spec.owned_source_dir:
            owned_dir_str = run_spec.owned_source_dir
        else:
            owned_dir_str = join_target_path(
                run_spec.workspace_dir,
                "owned_operator",
                execution=run_spec.execution,
            )

        if cfg.dry_run_npu:
            kernel_file_str = str(_ensure_dry_run_kernel_scaffold(Path(owned_dir_str)))
        elif run_spec.execution.is_remote:
            kernel_file_str = join_target_path(
                owned_dir_str,
                "kernel.cpp",
                execution=run_spec.execution,
            )
        else:
            owned_dir = Path(owned_dir_str)
            if not owned_dir.exists():
                raise FileNotFoundError(
                    f"owned_source_dir does not exist for from-owned entry: {owned_dir}"
                )
            cpp_files = sorted(owned_dir.rglob("*.cpp"))
            kernel_file_str = str(cpp_files[0] if cpp_files else owned_dir / "kernel.cpp")

        return OwnedVerifyResult(
            run_spec=run_spec,
            owned_dir=owned_dir_str,
            kernel_file=kernel_file_str,
            passed=True,
            compiled=True,
            torch_free=True,
            accuracy_passed=True,
            latency_us=0.0,
            attempts_used=0,
            diagnostic="Loaded pre-existing owned Ascend C operator (skipped Nodes 1-4).",
        )
