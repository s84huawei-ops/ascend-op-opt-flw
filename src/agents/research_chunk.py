"""Node 7 @agent: Chunk-scoped research combining local paper RAG and W3 search."""

from __future__ import annotations

import json

from lib.config import load_runtime_config
from wfpy import Port, agent

_CFG = load_runtime_config()

_MOCK_REPLY = json.dumps(
    {
        "key_findings": [
            "Double-buffering MTE2 KV tile loads with ping-pong UB queues hides HBM fetch latency behind Vector/Cube work.",
            "Fusing score scaling into the Top-K pre-filter reduces redundant UB round-trips.",
        ],
        "citations": [
            "local-papers-rag (BM25)",
            "https://github.com/huawei-csl/pto-kernels/pull/26",
        ],
        "summary_markdown": (
            "Research indicates that overlapping MTE2 page fetches via ping-pong UB queues and "
            "reducing redundant UB temporary buffers can significantly cut exposed stalls on Ascend AI Cores."
        ),
    }
)


@agent(
    skill="chunk-research",
    use_skill=True,
    use_prompt=True,
    prompt="Synthesize the provided local paper RAG excerpts and WebResearchAgent W3 findings for this Ascend C chunk. Return compact JSON only.",
    transport=_CFG.transport,
    connector=_CFG.connector,
    model=_CFG.model,
    timeout_ms=_CFG.agent_timeout_ms,
    stateful=False,
    mock_outputs={"Reply": _MOCK_REPLY},
)
class ResearchChunkAgent:
    class Ports:
        Request = Port[str](direction="in")
        Reply = Port[str](direction="out")
