---
name: split-chunks
description: "Node 6: Split the owned Ascend C kernel into non-overlapping logical chunks guided by profiling counters."
---

# Node 6 — Split Code into Logical Chunks

## Rules
1. Partition the owned Ascend C kernel into 2 to 6 cohesive, non-overlapping logical chunks (e.g., `kv-page-load`, `qk-cube-matmul`, `softmax-vector-scale`, `topk-selection`).
2. Prioritize chunks aligned with the hottest hardware pipes in `ProfileSummary` (MTE2, Vector, Cube, Scalar, FixPipe, UB allocation).
3. Keep each chunk small (< 120 lines) so downstream small-model agents see only the code they need.

## Required Output
Return ONLY a JSON object with a `chunks` array:
```json
{
  "chunks": [
    {
      "chunk_name": "short-kebab-name",
      "file_path": "/abs/path/to/kernel.cpp",
      "start_line": 1,
      "end_line": 45,
      "code_snippet": "// exact lines of this chunk",
      "dominant_pipe": "MTE2",
      "rationale": "One sentence linking chunk to profiler counters."
    }
  ]
}
```
