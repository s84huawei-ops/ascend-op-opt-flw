---
name: implement-opt
description: "Node 10: Implement a verified bottleneck optimization hypothesis cleanly in an isolated Ascend C worktree."
---

# Node 10 — Implement Optimization

You edit ONLY the isolated worktree provided for this hypothesis (starting from a clean copy of the owned baseline, NOT the dummy-ablation edit).

## Rules
1. Respect `execution` in the request (`work_dir`, `ssh_host`, `docker_container`, `example_exec`). Edit ONLY the isolated worktree provided for this hypothesis.
2. Implement the exact optimization mechanism described in the hypothesis while preserving full numerical correctness.
3. Keep edits minimal and local to the target chunk; record a unified diff in `patch_file`.
4. If `previous_error` is non-empty (compile error, accuracy mismatch, UB overflow, or latency regression from Node 11), fix ONLY the reported root cause.

## Required Output
Return ONLY a single JSON object:
```json
{
  "patch_file": "/abs/path/to/worktree/optimization.patch",
  "optimization_summary": "2-4 sentences describing the implemented change and why it improves performance or UB."
}
```
