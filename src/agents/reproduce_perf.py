"""Node 2 @agent: Identify exact runtime dispatch and reproduce baseline performance."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "specialization": "QuantLightningIndexerArch35_TND_FP8_TopK2048",
        "repro_dir": "repro_workspace",
        "notes": "Matched CANN compiler flags, tiling struct, and blockDim for ±5% latency parity.",
    }
)


@agent(
    skill="reproduce-perf",
    use_skill=True,
    use_prompt=True,
    prompt="Identify the exact runtime specialization and prepare the performance reproduction workspace. Return JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=False,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class ReproducePerfAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
