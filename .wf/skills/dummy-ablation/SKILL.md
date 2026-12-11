---
name: dummy-ablation
description: "Node 9: Replace a suspected bottleneck chunk with a safe, input-dependent O(1) LCG dummy operation to measure ceiling speedup."
---

# Node 9 — Hypothesis Ceiling Verification (Input-Dependent O(1) LCG Dummy)

You edit ONLY the isolated worktree for this hypothesis.

## Rules
1. Replace the suspected bottleneck code inside the target chunk with an $O(1)$ stub that preserves exact tensor dimensions, buffer alignment, and pipeline synchronization (`SetFlag`/`WaitFlag`).
2. **Prevent Dead Code Elimination (DCE)**: derive a 32-bit seed from the chunk's inputs (e.g., `uint32_t seed = in[0] ^ in[last];`) and compute a 1-step LCG (`seed = seed * 1664525u + 1013904223u;`), masking/clamping into a **safe valid range** (e.g., valid indices so downstream stages never crash with OOB).
3. Do NOT touch unrelated chunks or benchmark harnesses. Numerical accuracy is intentionally ignored during Node 9.

## Required Output
Return ONLY a single JSON object:
```json
{
  "dummy_diff_summary": "1-2 sentences describing the exact O(1) input-dependent LCG stub applied"
}
```
