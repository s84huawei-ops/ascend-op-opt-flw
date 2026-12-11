"""Node 9 @agent: Replace target chunk with safe, input-dependent O(1) LCG dummy op."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "dummy_diff_summary": (
            "Replaced target chunk body with O(1) input-seeded LCG stub "
            "(seed = in[0] ^ in[n-1]; out[0] = (seed * 1664525u + 1013904223u) & bound_mask) "
            "preserving shape, alignment, and pipe barriers."
        )
    }
)


@agent(
    skill="dummy-ablation",
    use_skill=True,
    use_prompt=True,
    prompt="Apply the safe, input-dependent O(1) LCG dummy replacement inside the isolated worktree. Return JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=False,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class WriteDummyOpAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
