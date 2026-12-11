"""Node 7a @agent: Dedicated W3 web researcher feeding chunk-research."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "web_findings": [
            "L2 cache locality and ping-pong MTE2 prefetching in Ascend C cut HBM stall cycles on paged KV loads.",
            "Fusing score quantization and threshold filtering reduces Vector UB traffic before Top-K.",
        ],
        "citations": [
            "https://github.com/huawei-csl/pto-kernels/pull/26",
            "https://github.com/huawei-csl/npu-skillyard",
        ],
        "web_summary": (
            "Public Ascend kernel PRs highlight ping-pong MTE2 buffering, L2 tile ordering, "
            "and in-UB fusion as primary levers for memory- and vector-bound sparse attention stages."
        ),
    }
)


@agent(
    skill="web-research",
    use_skill=True,
    use_prompt=True,
    prompt="Search W3 for Ascend C / NPU optimizations relevant to this kernel chunk and return compact JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=False,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class WebResearchAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
