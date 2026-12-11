---
name: hypothesize-opt
description: "Node 8: Formulate testable, concrete optimization hypotheses for a single Ascend C code chunk."
---

# Node 8 — Formulate Optimization Hypotheses

You receive ONE code chunk, its profiler metrics, and its `ResearchBrief`.

## Rules
1. Propose 1 to 3 concrete, independent, falsifiable hypotheses for THIS chunk only.
2. Classify each hypothesis as `kind: "speedup"` (reduces critical-path latency) or `kind: "ub_relief"` (frees Unified Buffer memory with ~0% regression to enable downstream merges).
3. For each hypothesis, specify a **safe, input-dependent O(1) LCG dummy strategy** for Node 9 ablation that preserves output shapes/ranges and prevents upstream DCE.

## Required Output
Return ONLY a JSON object with a `hypotheses` array:
```json
{
  "hypotheses": [
    {
      "hyp_name": "short-kebab-name",
      "kind": "speedup",
      "title": "Short human-readable title",
      "mechanism": "Exact Ascend C code change proposed",
      "expected_effect": "Which pipe/counter/UB metric should improve",
      "dummy_strategy": "How to replace the suspected bottleneck with an input-dependent O(1) LCG stub"
    }
  ]
}
```
