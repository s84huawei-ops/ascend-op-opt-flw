---
name: build-owned-acl
description: "Node 3: Produce owned atomic Ascend C source with Explicit Direct-ACL launch and a standalone build script."
---

# Node 3 — Owned Atomic Ascend C Source with Explicit Direct-ACL Launch

## Rules
1. Respect `execution` in the request: write files under `execution.work_dir` (remotely over `execution.ssh_host` if `mode` is `ssh`/`ssh_docker`) and run commands inside `execution.docker_container` via `execution.example_exec` when configured.
2. Put all algorithmic Ascend C source (no hidden prebuilt matmul/attention/reduction calls) into `owned_dir`.
3. Remove `torch` and `torch_npu` from candidate execution: construct explicit tiling structs, device buffers, workspace, stream, and ACL launch calls.
4. Provide deterministic scripts in `owned_dir`: `build.sh`, `run_correctness.sh`, and `run_benchmark.sh`.
5. If `previous_error` is non-empty, fix ONLY the reported build/torch-free/parity defect without rewriting unrelated logic.

## Required Output
Return ONLY a single JSON object:
```json
{
  "owned_dir": "/abs/path/to/owned_operator",
  "kernel_file": "/abs/path/to/owned_operator/kernel.cpp",
  "build_script": "bash build.sh",
  "launch_script": "bash run_benchmark.sh",
  "summary": "Concise summary of files created or fixed (<= 3 sentences)"
}
```
