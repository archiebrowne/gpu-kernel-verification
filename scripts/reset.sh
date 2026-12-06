#!/usr/bin/env bash
# reset.sh -- start a new model/experiment namespace, preserving all prior
# artifacts unchanged.
#
# A "model reset" in this campaign never deletes history: candidates, logs,
# round records, and the append-only ledger of every earlier namespace stay
# exactly where they are. This script only (1) verifies the requested new
# namespace is unused, (2) creates its directory skeleton, and (3) clears the
# transient round workspace (which never holds archived data).
#
# Usage: reset.sh <model-tag> <new-experiment-id>
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/campaign-env.sh"

[ $# -eq 2 ] || { echo "usage: reset.sh <model-tag> <new-experiment-id>" >&2; exit 3; }
MODEL_TAG=$(echo "$1" | tr -c 'A-Za-z0-9._\n-' '-')
EXPERIMENT=$(echo "$2" | tr -c 'A-Za-z0-9._\n-' '-')

for tree in "logging" "cuda-kernels" "KernelValidation/proving-environment"; do
  ns="$KV_REPO_ROOT/$tree/$MODEL_TAG/$EXPERIMENT"
  if [ -e "$ns" ]; then
    echo "FATAL: namespace already exists: $ns" >&2
    echo "       Historical namespaces are immutable; choose a new experiment id." >&2
    exit 1
  fi
done

for tree in "logging" "cuda-kernels" "KernelValidation/proving-environment"; do
  mkdir -p "$KV_REPO_ROOT/$tree/$MODEL_TAG/$EXPERIMENT"
done
rm -rf "$KV_REPO_ROOT/.campaign/workspace"
mkdir -p "$KV_REPO_ROOT/.campaign/workspace"

echo "new experiment namespace ready: $MODEL_TAG/$EXPERIMENT"
echo "run:  python3 scripts/run-campaign.py --model <opencode-model-id> \\"
echo "        --model-tag $MODEL_TAG --experiment $EXPERIMENT --levels 1"
