"""NPU-safe command execution with cross-process per-device locking and target routing.

Supports four execution targets via ``ExecutionTarget``:
- ``local``: direct execution in ``cwd`` (e.g. codeagent inside a Docker container)
- ``local_docker``: ``docker exec`` into a local container
- ``ssh``: remote execution over ``ssh <ssh_host>``
- ``ssh_docker``: ``ssh <ssh_host>`` + ``docker exec`` (e.g. gemini via ``ssh huawei-blue-npu``)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lib.config import load_runtime_config
from lib.models import ExecutionTarget
from lib.parsers import truncate_for_small_model
from lib.paths import LOCKS_ROOT, map_to_container_path

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # POSIX
    msvcrt = None  # type: ignore[assignment]


@dataclass(frozen=True)
class CommandResult:
    """Structured result of running a build, correctness, or benchmark command."""

    ok: bool
    returncode: int
    device_id: str
    stdout: str
    stderr: str
    elapsed_s: float
    latency_us: float | None = None
    ub_used_bytes: int | None = None
    ub_overflow: bool = False


class NpuDevicePool:
    """Exclusive cross-process lock pool over Ascend NPU device IDs."""

    def __init__(self, devices: tuple[str, ...], lock_dir: Path | None = None) -> None:
        self.devices = devices or ("0",)
        self.lock_dir = lock_dir or LOCKS_ROOT
        self.lock_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _try_lock(fd: int) -> bool:
        if fcntl is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                return False
        if msvcrt is not None:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return True
            except OSError:
                return False
        return True

    @staticmethod
    def _unlock(fd: int) -> None:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        elif msvcrt is not None:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass

    @contextmanager
    def acquire(self, poll_interval_s: float = 0.05) -> Iterator[str]:
        """Acquire exclusive access to one free NPU device ID."""
        while True:
            for dev in self.devices:
                lock_path = self.lock_dir / f"npu_{dev}.lock"
                fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"0")
                if self._try_lock(fd):
                    try:
                        yield dev
                    finally:
                        self._unlock(fd)
                        os.close(fd)
                    return
                os.close(fd)
            time.sleep(poll_interval_s)


def build_target_invocation(
    command: str,
    cwd: Path | str,
    *,
    execution: ExecutionTarget | None = None,
    device_id: str = "0",
    extra_env: dict[str, str] | None = None,
) -> tuple[list[str] | str, bool, str | None]:
    """Build subprocess invocation ``(args, use_shell, local_cwd)`` for an ``ExecutionTarget``."""
    target = execution or ExecutionTarget()
    env_pairs = {
        "ASCEND_RT_VISIBLE_DEVICES": device_id,
        "NPU_DEVICE_ID": device_id,
    }
    if extra_env:
        env_pairs.update(extra_env)

    inner_cmd = f"{target.shell_setup} && {command}" if target.shell_setup else command

    if target.mode == "local":
        return inner_cmd, True, str(cwd)

    if target.mode == "local_docker":
        if not target.docker_container:
            raise ValueError("execution.docker_container must be set for local_docker mode")
        cont_cwd = map_to_container_path(str(cwd), target)
        argv = ["docker", "exec", "-w", cont_cwd]
        for k, v in env_pairs.items():
            argv.extend(["-e", f"{k}={v}"])
        argv.extend([target.docker_container, "bash", "-lc", inner_cmd])
        return argv, False, None

    if target.mode == "ssh":
        if not target.ssh_host:
            raise ValueError("execution.ssh_host must be set for ssh mode")
        remote_cwd = str(cwd).replace("\\", "/")
        exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_pairs.items())
        remote_script = f"cd {shlex.quote(remote_cwd)} && export {exports} && {inner_cmd}"
        return ["ssh", "-o", "BatchMode=yes", target.ssh_host, remote_script], False, None

    if target.mode == "ssh_docker":
        if not target.ssh_host:
            raise ValueError("execution.ssh_host must be set for ssh_docker mode")
        if not target.docker_container:
            raise ValueError("execution.docker_container must be set for ssh_docker mode")
        cont_cwd = map_to_container_path(str(cwd), target)
        docker_parts = ["docker", "exec", "-w", shlex.quote(cont_cwd)]
        for k, v in env_pairs.items():
            docker_parts.extend(["-e", shlex.quote(f"{k}={v}")])
        docker_parts.extend(
            [shlex.quote(target.docker_container), "bash", "-lc", shlex.quote(inner_cmd)]
        )
        remote_cmd = " ".join(docker_parts)
        return ["ssh", "-o", "BatchMode=yes", target.ssh_host, remote_cmd], False, None

    raise ValueError(f"Unsupported execution.mode: {target.mode!r}")


def format_execution_context(
    execution: ExecutionTarget,
    work_dir: str,
) -> dict[str, Any]:
    """Return a compact JSON-serializable execution brief for agent prompts."""
    ctx: dict[str, Any] = {
        "mode": execution.mode,
        "work_dir": work_dir.replace("\\", "/") if execution.is_remote else work_dir,
    }
    if execution.ssh_host:
        ctx["ssh_host"] = execution.ssh_host
    if execution.docker_container:
        ctx["docker_container"] = execution.docker_container
        ctx["container_work_dir"] = map_to_container_path(work_dir, execution)
    if execution.shell_setup:
        ctx["shell_setup"] = execution.shell_setup
    if execution.mode == "ssh_docker" and execution.ssh_host and execution.docker_container:
        cdir = map_to_container_path(work_dir, execution)
        ctx["example_exec"] = (
            f"ssh {execution.ssh_host} "
            f"\"docker exec -w {cdir} {execution.docker_container} bash -lc '<cmd>'\""
        )
    elif execution.mode == "local_docker" and execution.docker_container:
        cdir = map_to_container_path(work_dir, execution)
        ctx["example_exec"] = f"docker exec -w {cdir} {execution.docker_container} bash -lc '<cmd>'"
    elif execution.mode == "ssh" and execution.ssh_host:
        rdir = work_dir.replace("\\", "/")
        ctx["example_exec"] = f'ssh {execution.ssh_host} "cd {rdir} && <cmd>"'
    return ctx


_LATENCY_RE = re.compile(
    r"(?:latency_us|kernel_us|median_us|mean_us|elapsed_us)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_MODEL_MS_RE = re.compile(
    r"(?:model_ms|ttft_ms|latency_ms|elapsed_ms)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_UB_BYTES_RE = re.compile(
    r"(?:ub_used_bytes|ub_bytes|unified_buffer_bytes)\s*[:=]\s*([0-9]+)",
    re.IGNORECASE,
)
_UB_OVERFLOW_RE = re.compile(
    r"(?:ub\s+overflow|unified\s+buffer\s+overflow|out\s+of\s+ub|exceeds\s+ub\s+size)",
    re.IGNORECASE,
)


def parse_metrics_from_output(output: str) -> tuple[float | None, int | None, bool]:
    """Parse latency (us), UB usage (bytes), and UB overflow flags from command output."""
    latency_us: float | None = None
    ub_bytes: int | None = None
    ub_overflow = bool(_UB_OVERFLOW_RE.search(output))

    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    for k in ("latency_us", "median_us", "kernel_us", "model_ms"):
                        if k in obj and isinstance(obj[k], (int, float)):
                            latency_us = float(obj[k])
                            break
                    if "ub_used_bytes" in obj and isinstance(obj["ub_used_bytes"], int):
                        ub_bytes = int(obj["ub_used_bytes"])
                    if obj.get("ub_overflow"):
                        ub_overflow = True
                    if latency_us is not None or ub_bytes is not None:
                        return latency_us, ub_bytes, ub_overflow
            except json.JSONDecodeError:
                pass

    lat_m = _LATENCY_RE.search(output)
    if lat_m:
        latency_us = float(lat_m.group(1))
    else:
        ms_m = _MODEL_MS_RE.search(output)
        if ms_m:
            latency_us = float(ms_m.group(1))

    ub_m = _UB_BYTES_RE.search(output)
    if ub_m:
        ub_bytes = int(ub_m.group(1))

    return latency_us, ub_bytes, ub_overflow


def _dry_run_result(
    stage: str,
    cwd: Path,
    device_id: str,
    ub_capacity_bytes: int = 262144,
) -> CommandResult:
    """Deterministic simulator used when ``ASCEND_OPT_DRY_RUN_NPU=1`` (offline CI/mock runs)."""
    marker_file = cwd / ".dry_run_state.json"
    state: dict[str, object] = {}
    if marker_file.exists():
        try:
            state = json.loads(marker_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}

    patch_text = ""
    if cwd.exists():
        for candidate in sorted(cwd.glob("*.cpp")) + sorted(cwd.glob("*.patch")):
            try:
                patch_text += "\n" + candidate.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                pass

    digest = int(hashlib.sha256(f"{cwd.name}:{stage}".encode()).hexdigest()[:8], 16)

    if stage == "build":
        if state.get("fail_build") or "FORCE_COMPILE_ERROR" in patch_text:
            return CommandResult(
                ok=False,
                returncode=1,
                device_id=device_id,
                stdout="",
                stderr="bisheng: error: undeclared identifier in Ascend C kernel (dry-run)",
                elapsed_s=0.01,
                ub_overflow=False,
            )
        ub_used = int(state.get("ub_used_bytes", 163840))
        if "UB_OVERFLOW_TEST" in patch_text and "UB_RELIEF_APPLIED" not in patch_text:
            ub_used = ub_capacity_bytes + 32768
            return CommandResult(
                ok=False,
                returncode=2,
                device_id=device_id,
                stdout="",
                stderr=(
                    f"ccec: error: Unified Buffer overflow: requested {ub_used} bytes "
                    f"exceeds UB size {ub_capacity_bytes}"
                ),
                elapsed_s=0.01,
                ub_used_bytes=ub_used,
                ub_overflow=True,
            )
        if "UB_RELIEF_APPLIED" in patch_text:
            ub_used = max(98304, ub_capacity_bytes - 65536)
        return CommandResult(
            ok=True,
            returncode=0,
            device_id=device_id,
            stdout=json.dumps({"stage": "build", "ub_used_bytes": ub_used}),
            stderr="",
            elapsed_s=0.01,
            ub_used_bytes=ub_used,
            ub_overflow=False,
        )

    if stage == "correctness":
        if state.get("fail_accuracy") or "FORCE_ACCURACY_ERROR" in patch_text:
            return CommandResult(
                ok=False,
                returncode=1,
                device_id=device_id,
                stdout="",
                stderr="accuracy mismatch: max_abs_diff=1.25e-1 exceeds tolerance (dry-run)",
                elapsed_s=0.01,
            )
        return CommandResult(
            ok=True,
            returncode=0,
            device_id=device_id,
            stdout="correctness: PASS (max_abs_diff=0.0, topk_overlap=1.000)",
            stderr="",
            elapsed_s=0.01,
        )

    if stage == "dummy_benchmark":
        baseline_us = float(state.get("baseline_us", 120.0))
        if state.get("dummy_no_bottleneck") or "NO_BOTTLENECK" in patch_text:
            dummy_us = baseline_us * 0.992
        else:
            reduction = 0.12 + (digest % 13) * 0.01
            dummy_us = round(baseline_us * (1.0 - reduction), 3)
        return CommandResult(
            ok=True,
            returncode=0,
            device_id=device_id,
            stdout=json.dumps({"stage": "dummy_benchmark", "latency_us": dummy_us}),
            stderr="",
            elapsed_s=0.01,
            latency_us=dummy_us,
        )

    if stage == "profile":
        baseline_us = float(state.get("baseline_us", 120.0))
        ub_used = int(state.get("ub_used_bytes", 172032))
        payload = {
            "latency_us": baseline_us,
            "ub_used_bytes": ub_used,
            "mte2_ratio": 0.64,
            "vector_ratio": 0.52,
            "cube_ratio": 0.41,
            "scalar_ratio": 0.14,
            "fixpipe_ratio": 0.19,
            "stall_summary": (
                "High MTE2 wait cycles on KV page loads (64% active) and Vector TopK "
                "reduction stalls (52% active); UB usage at 168 KB / 256 KB."
            ),
        }
        return CommandResult(
            ok=True,
            returncode=0,
            device_id=device_id,
            stdout=json.dumps(payload),
            stderr="",
            elapsed_s=0.01,
            latency_us=baseline_us,
            ub_used_bytes=ub_used,
        )

    if stage == "model_benchmark":
        baseline_ms = float(state.get("baseline_model_ms", 347.44))
        speedup = float(state.get("expected_model_speedup", 1.075))
        opt_ms = round(baseline_ms / speedup, 3)
        return CommandResult(
            ok=True,
            returncode=0,
            device_id=device_id,
            stdout=json.dumps({"model_ms": opt_ms, "baseline_model_ms": baseline_ms}),
            stderr="",
            elapsed_s=0.02,
            latency_us=opt_ms,
        )

    baseline_us = float(state.get("baseline_us", 120.0))
    if state.get("fail_speedup") or "FORCE_REGRESSION" in patch_text:
        opt_us = round(baseline_us * 1.03, 3)
    elif "latency_us" in state:
        opt_us = float(state["latency_us"])
    else:
        gain = 0.06 + (digest % 9) * 0.01
        opt_us = round(baseline_us * (1.0 - gain), 3)
    ub_used = int(state.get("ub_used_bytes", 184320))
    if "UB_RELIEF_APPLIED" in patch_text:
        ub_used = max(98304, ub_capacity_bytes - 65536)
    return CommandResult(
        ok=True,
        returncode=0,
        device_id=device_id,
        stdout=json.dumps({"stage": stage, "latency_us": opt_us, "ub_used_bytes": ub_used}),
        stderr="",
        elapsed_s=0.01,
        latency_us=opt_us,
        ub_used_bytes=ub_used,
    )


def run_on_npu(
    command: str,
    cwd: Path | str,
    *,
    stage: str,
    execution: ExecutionTarget | None = None,
    needs_npu_lock: bool = True,
    timeout_s: int = 1200,
    ub_capacity_bytes: int = 262144,
    extra_env: dict[str, str] | None = None,
) -> CommandResult:
    """Execute a build/test/benchmark command on the configured ExecutionTarget."""
    cfg = load_runtime_config()
    pool = NpuDevicePool(cfg.npu_devices)
    target = execution or ExecutionTarget()

    def _exec(device_id: str) -> CommandResult:
        if cfg.dry_run_npu:
            return _dry_run_result(
                stage, Path(str(cwd)), device_id, ub_capacity_bytes=ub_capacity_bytes
            )

        args, use_shell, local_cwd = build_target_invocation(
            command,
            cwd,
            execution=target,
            device_id=device_id,
            extra_env=extra_env,
        )
        env = os.environ.copy()
        if target.mode == "local":
            env["ASCEND_RT_VISIBLE_DEVICES"] = device_id
            env["NPU_DEVICE_ID"] = device_id
            if extra_env:
                env.update(extra_env)

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                args,
                cwd=local_cwd,
                shell=use_shell,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
                check=False,
            )
            elapsed = time.monotonic() - t0
            combined = f"{proc.stdout}\n{proc.stderr}"
            lat_us, ub_bytes, ub_ovf = parse_metrics_from_output(combined)
            return CommandResult(
                ok=proc.returncode == 0 and not ub_ovf,
                returncode=proc.returncode,
                device_id=device_id,
                stdout=truncate_for_small_model(proc.stdout, 4000),
                stderr=truncate_for_small_model(proc.stderr, 4000),
                elapsed_s=round(elapsed, 3),
                latency_us=lat_us,
                ub_used_bytes=ub_bytes,
                ub_overflow=ub_ovf,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - t0
            return CommandResult(
                ok=False,
                returncode=124,
                device_id=device_id,
                stdout="",
                stderr=f"Command timed out after {timeout_s}s: {exc}",
                elapsed_s=round(elapsed, 3),
            )

    if needs_npu_lock:
        with pool.acquire() as device_id:
            return _exec(device_id)
    return _exec(cfg.npu_devices[0])
