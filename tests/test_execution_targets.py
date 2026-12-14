"""Tests for ExecutionTarget routing (local, local_docker, ssh, ssh_docker) and connector profiles."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from lib.config import load_runtime_config
from lib.models import ExecutionTarget
from lib.npu_runner import build_target_invocation, format_execution_context
from lib.paths import REPO_ROOT, join_target_path, map_to_container_path


def test_build_target_invocation_all_modes() -> None:
    # 1. local (e.g. codeagent inside Docker container)
    local_exec = ExecutionTarget(
        mode="local",
        work_root="/workspace/op_workspace",
        shell_setup="source /usr/local/Ascend/ascend-toolkit/set_env.sh",
    )
    args, use_shell, local_cwd = build_target_invocation(
        "bash build.sh",
        "/workspace/op_workspace/sfa",
        execution=local_exec,
        device_id="0",
    )
    assert use_shell is True
    assert local_cwd == "/workspace/op_workspace/sfa"
    assert isinstance(args, str)
    assert "set_env.sh && bash build.sh" in args

    # 2. local_docker
    ld_exec = ExecutionTarget(
        mode="local_docker",
        docker_container="sfa-dev",
        docker_mount_host="/host/op_workspace",
        docker_mount_container="/container/op_workspace",
    )
    args2, use_shell2, local_cwd2 = build_target_invocation(
        "bash run_benchmark.sh",
        "/host/op_workspace/sfa/hyp_01",
        execution=ld_exec,
        device_id="2",
    )
    assert use_shell2 is False
    assert local_cwd2 is None
    assert isinstance(args2, list)
    assert args2[:4] == ["docker", "exec", "-w", "/container/op_workspace/sfa/hyp_01"]
    assert "ASCEND_RT_VISIBLE_DEVICES=2" in args2
    assert "sfa-dev" in args2

    # 3. ssh
    ssh_exec = ExecutionTarget(
        mode="ssh",
        work_root="/home/s84435910/op_workspace",
        ssh_host="huawei-blue-npu",
    )
    args3, use_shell3, _ = build_target_invocation(
        "bash run_profile.sh",
        "/home/s84435910/op_workspace/sfa",
        execution=ssh_exec,
        device_id="1",
    )
    assert use_shell3 is False
    assert isinstance(args3, list)
    assert args3[:4] == ["ssh", "-o", "BatchMode=yes", "huawei-blue-npu"]
    assert "/home/s84435910/op_workspace/sfa" in args3[4]
    assert "ASCEND_RT_VISIBLE_DEVICES=1" in args3[4]

    # 4. ssh_docker (e.g. gemini via ssh huawei-blue-npu inside Docker)
    sd_exec = ExecutionTarget(
        mode="ssh_docker",
        work_root="/home/s84435910/op_workspace",
        ssh_host="huawei-blue-npu",
        docker_container="sfa-a5",
        docker_mount_host="/home/s84435910/op_workspace",
        docker_mount_container="/workspace/op_workspace",
        shell_setup="source /usr/local/Ascend/ascend-toolkit/set_env.sh",
    )
    remote_path = join_target_path(
        sd_exec.work_root,
        "deepseek-sfa",
        "hyp_01",
        execution=sd_exec,
    )
    assert remote_path == "/home/s84435910/op_workspace/deepseek-sfa/hyp_01"
    assert (
        map_to_container_path(remote_path, sd_exec) == "/workspace/op_workspace/deepseek-sfa/hyp_01"
    )
    args4, use_shell4, local_cwd4 = build_target_invocation(
        "bash run_benchmark.sh",
        remote_path,
        execution=sd_exec,
        device_id="3",
    )
    assert use_shell4 is False
    assert local_cwd4 is None
    assert isinstance(args4, list)
    assert args4[:4] == ["ssh", "-o", "BatchMode=yes", "huawei-blue-npu"]
    assert "docker exec" in args4[4]
    assert "/workspace/op_workspace/deepseek-sfa/hyp_01" in args4[4]
    assert "sfa-a5" in args4[4]
    assert "ASCEND_RT_VISIBLE_DEVICES=3" in args4[4]

    ctx = format_execution_context(sd_exec, remote_path)
    assert ctx["ssh_host"] == "huawei-blue-npu"
    assert ctx["docker_container"] == "sfa-a5"
    assert ctx["container_work_dir"] == "/workspace/op_workspace/deepseek-sfa/hyp_01"
    assert "ssh huawei-blue-npu" in ctx["example_exec"]


def test_config_profiles_select_codeagent_and_gemini(monkeypatch) -> None:
    monkeypatch.delenv("ASCEND_OPT_CONNECTOR", raising=False)
    monkeypatch.delenv("ASCEND_OPT_MODEL", raising=False)

    monkeypatch.setenv(
        "ASCEND_OPT_CONFIG",
        str(REPO_ROOT / "configs" / "deepseek_v32_sfa_codeagent_docker.json"),
    )
    cfg_ca = load_runtime_config()
    assert cfg_ca.connector == "codeagent"
    assert cfg_ca.model == "deepseek-v4.1-flash"

    monkeypatch.setenv(
        "ASCEND_OPT_CONFIG",
        str(REPO_ROOT / "configs" / "deepseek_v32_sfa_gemini_ssh_docker.json"),
    )
    cfg_gem = load_runtime_config()
    assert cfg_gem.connector == "gemini"
    assert cfg_gem.model is None


def test_gemini_ssh_docker_config_mock_e2e(tmp_path: Path) -> None:
    import json

    orig_cfg = json.loads(
        (REPO_ROOT / "configs" / "deepseek_v32_sfa_gemini_ssh_docker.json").read_text(
            encoding="utf-8"
        )
    )
    orig_cfg["reports_root"] = str(tmp_path / "rep")
    cfg_file = tmp_path / "gemini_cfg.json"
    cfg_file.write_text(json.dumps(orig_cfg, indent=2), encoding="utf-8")

    out_dir = tmp_path / "o"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["ASCEND_OPT_TRANSPORT"] = "mock"
    env["ASCEND_OPT_DRY_RUN_NPU"] = "1"
    env["ASCEND_OPT_CONFIG"] = str(cfg_file)
    env["ASCEND_OPT_OUT_DIR"] = str(out_dir)
    code = (
        "import json\n"
        "from pathlib import Path\n"
        "from wfpy import run\n"
        "from optimize_from_owned import optimize_from_owned\n"
        f"res = run(optimize_from_owned, out_dir=r'{out_dir}', run_id='gem')\n"
        "assert len(res['ReportFile']) == 1\n"
        f"qdata = json.loads((Path(r'{out_dir}') / 'gem' / 'run.wf-queues.json').read_text())\n"
        "assert qdata.get('leftovers', []) == []\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
