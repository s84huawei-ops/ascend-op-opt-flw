---
name: merge-patches
description: "Node 12a: Combine two winning Ascend C optimization patches cleanly into the merged workspace."
---

# Node 12a — Merge Winning Optimization Patch

You receive the current merged Ascend C workspace and one additional winning hypothesis patch to integrate.

## Rules
1. Apply the new patch onto the merged workspace cleanly, resolving any hunk/register/tiling conflicts without losing previous accepted gains.
2. Preserve all numerical invariants and explicit ACL launch contracts.
3. Do NOT drop an earlier accepted optimization silently; if the two optimizations are mutually exclusive, state so clearly.

## Required Output
Return ONLY a single JSON object:
```json
{
  "merged": true,
  "note": "One sentence summarizing how the patch was integrated (or why it conflicted)."
}
```
