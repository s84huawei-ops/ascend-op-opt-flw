#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${ASCEND_OPT_OUT_DIR:-$REPO_ROOT/wf-out}"
CONFIG_PATH="${ASCEND_OPT_CONFIG:-$REPO_ROOT/configs/deepseek_v32_sfa_codeagent_docker.json}"

cmd="${1:-help}"
shift || true

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_OPT_CONFIG="$CONFIG_PATH"

case "$cmd" in
  full)
    exec wfpy run "$REPO_ROOT/src/optimize_operator.py" --out-dir "$OUT_DIR" "$@"
    ;;
  from-owned)
    exec wfpy run "$REPO_ROOT/src/optimize_from_owned.py" --out-dir "$OUT_DIR" "$@"
    ;;
  codeagent-sfa)
    ASCEND_OPT_CONFIG="$REPO_ROOT/configs/deepseek_v32_sfa_codeagent_docker.json" \
    exec wfpy run "$REPO_ROOT/src/optimize_operator.py" --out-dir "$OUT_DIR" "$@"
    ;;
  gemini-sfa)
    ASCEND_OPT_CONFIG="$REPO_ROOT/configs/deepseek_v32_sfa_gemini_ssh_docker.json" \
    exec wfpy run "$REPO_ROOT/src/optimize_operator.py" --out-dir "$OUT_DIR" "$@"
    ;;
  mock-test)
    ASCEND_OPT_TRANSPORT=mock \
    ASCEND_OPT_DRY_RUN_NPU=1 \
    exec wfpy run "$REPO_ROOT/src/optimize_operator.py" --out-dir "$OUT_DIR" "$@"
    ;;
  mock-from-owned)
    ASCEND_OPT_TRANSPORT=mock \
    ASCEND_OPT_DRY_RUN_NPU=1 \
    exec wfpy run "$REPO_ROOT/src/optimize_from_owned.py" --out-dir "$OUT_DIR" "$@"
    ;;
  plan)
    wfpy plan "$REPO_ROOT/src/optimize_operator.py" --format graph
    wfpy plan "$REPO_ROOT/src/optimize_from_owned.py" --format graph
    ;;
  skills)
    wfpy skills "$REPO_ROOT/src/optimize_operator.py"
    ;;
  rag-index)
    python3 -m lib.rag index --papers-dir "$REPO_ROOT/papers" "$@"
    ;;
  rag-query)
    python3 -m lib.rag query "$@" --papers-dir "$REPO_ROOT/papers"
    ;;
  help|*)
    cat <<EOF
Usage: ./run.sh <subcommand> [args...]

Subcommands:
  full             Run full optimization pipeline (Nodes 1-14) using ASCEND_OPT_CONFIG
  from-owned       Run optimization from existing owned Ascend C source (Nodes 5-14)
  codeagent-sfa    Run DeepSeek-V3.2 SFA profile for CodeAgent inside a Docker container
  gemini-sfa       Run DeepSeek-V3.2 SFA profile for Gemini via ssh huawei-blue-npu + Docker
  mock-test        Offline end-to-end smoke run of full pipeline (transport=mock, dry-run NPU)
  mock-from-owned  Offline end-to-end smoke run from owned source
  plan             Export wfpy JSON graph plans for both top-level workflows
  skills           List resolved skills for the workflow
  rag-index        Build/refresh local BM25 index over papers/
  rag-query <q>    Query local paper RAG index
EOF
    ;;
esac
