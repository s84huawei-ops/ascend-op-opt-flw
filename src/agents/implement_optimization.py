"""Node 10 @agent: Implement optimization hypothesis in isolated Ascend C worktree."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "patch_file": "optimization.patch",
        "optimization_summary": (
            "Implemented ping-pong double buffering with explicit SetFlag/WaitFlag pipe "
            "synchronization to overlap MTE2 fetches with Vector/Cube execution."
        ),
    }
)


@agent(
    skill="implement-opt",
    use_skill=True,
    use_prompt=True,
    prompt="Implement or repair the optimization patch in the isolated worktree. Return JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=True,
    context_budget=6,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class ImplementOptimizationAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
