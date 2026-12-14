---
name: define-workload
description: "Node 1: Define concrete workload shapes/dtypes/layouts, locate Ascend CANN operator source, and verify reference outputs."
---

# Node 1 — Define Workload, Find Source, Check Outputs

You operate on a single Ascend operator specification. Keep output strictly scoped and concise.

## Rules
1. Respect `execution` in the request: if `execution.mode` is `ssh` or `ssh_docker`, run inspection commands via `execution.example_exec` (never assume local paths on the controller host).
2. Confirm exact target operator API, model path, SoC, tensor dtypes, physical layouts, quantization, and representative shapes (decode & prefill).
3. Locate the CANN / Ascend C source implementing this operator and record exact file paths and provenance. Never modify installed CANN files in place.
4. Run or outline a minimal reference invocation on identical deterministic inputs and record output shapes, finite checks, and any mutated buffers (e.g. KV caches).

## Required Output
Return ONLY a single JSON object (no extra prose):
```json
{
  "source_path": "/abs/path/to/operator/kernel.cpp",
  "dispatch_hint": "Specialization / tiling key observed or expected",
  "reference_output_summary": "Shapes, dtypes, finite check summary",
  "notes": "Provenance and key assumptions (<= 3 sentences)"
}
```
