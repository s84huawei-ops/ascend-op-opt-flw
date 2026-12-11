"""Node 3 @agent: Produce owned atomic Ascend C source with Explicit Direct-ACL launch."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "owned_dir": "owned_operator",
        "kernel_file": "owned_operator/kernel.cpp",
        "build_script": "bash build.sh",
        "launch_script": "bash run_benchmark.sh",
        "summary": "Extracted atomic Ascend C kernel with explicit Direct-ACL host launcher and build.sh.",
    }
)


@agent(
    skill="build-owned-acl",
    use_skill=True,
    use_prompt=True,
    prompt="Create or repair the owned atomic Ascend C kernel, Direct-ACL launcher, and build.sh. Return JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=True,
    context_budget=6,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class BuildOwnedAclAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
