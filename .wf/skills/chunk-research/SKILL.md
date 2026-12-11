---
name: chunk-research
description: "Node 7b: Synthesize compact Ascend optimization research from local paper RAG excerpts and WebResearchAgent W3 findings for one code chunk."
---

# Node 7b — Chunk-Scoped Research Synthesis (Local Papers + W3 Findings)

You receive ONE Ascend C code chunk, its profiler metrics, pre-retrieved excerpts from the local `papers/` RAG index, and pre-gathered W3 findings from the dedicated `WebResearchAgent`.

## Rules
1. Do NOT perform new web searches — synthesize and cross-check the provided local paper RAG excerpts and `web_research` findings against this chunk's actual code and profiler bottlenecks.
2. Deduplicate overlapping ideas, prioritize techniques directly applicable to the target SoC and Unified Buffer budget, and discard irrelevant hits.
3. Keep the output strictly under 800 tokens so downstream small models remain sharp.
4. Preserve citations (local paper filename/chunk ID or W3 URL from `web_research`).

## Required Output
Return ONLY a single JSON object:
```json
{
  "key_findings": [
    "Concrete Ascend optimization technique applicable to this chunk (1 sentence)"
  ],
  "citations": [
    "local-paper.md (chunk #2) or https://example.org/..."
  ],
  "summary_markdown": "Concise 4-6 sentence synthesis tailored to this chunk."
}
```
