---
name: profile-operator
description: "Node 5: Define repeatable NPU timing and msprof profiling harness for the owned Ascend C operator."
---

# Node 5 — Define Target, Measurement Harness, and Profiling Script

## Rules
1. Keep warmup, timed repetitions, and device event timing strictly separate from `msprof` profiling replay.
2. Ensure `run_benchmark.sh` prints a final JSON line `{"latency_us": <float>, "ub_used_bytes": <int>}`.
3. Ensure `run_profile.sh` runs `msprof` (or `msopprof`) and prints a final JSON line containing `latency_us`, `ub_used_bytes`, `mte2_ratio`, `vector_ratio`, `cube_ratio`, `scalar_ratio`, `fixpipe_ratio`, and `stall_summary`.

## Required Output
Return ONLY a single JSON object:
```json
{
  "benchmark_command": "bash run_benchmark.sh",
  "profile_command": "bash run_profile.sh",
  "notes": "Measurement protocol and counter sets configured (<= 3 sentences)"
}
```
