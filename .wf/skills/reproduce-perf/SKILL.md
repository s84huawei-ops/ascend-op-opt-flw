---
name: reproduce-perf
description: "Node 2: Identify exact runtime dispatch specialization and reproduce reference NPU latency within ±5%."
---

# Node 2 — Identify Exact Implementation and Reproduce Performance

## Rules
1. Inspect actual runtime dispatch (ACLNN / binary specialization / tiling key), not just API names.
2. Copy the kernel and build wrapper into the experiment directory (preserving license/provenance).
3. Match compiler flags, tiling data, workspace, blockDim, layouts, and warmup protocol so device latency reproduces reference within ±5% per shape.

## Required Output
Return ONLY a single JSON object:
```json
{
  "specialization": "Exact kernel specialization / tiling key",
  "repro_dir": "/abs/path/to/repro_workspace",
  "notes": "Key flags, tiling, and parity observations (<= 3 sentences)"
}
```
