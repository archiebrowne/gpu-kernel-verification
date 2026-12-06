#!/usr/bin/env bash
# mock-generator.sh -- test stand-in for the OpenCode generator.
#
# run-campaign.py --mock-generator invokes this with CAMPAIGN_WORKSPACE,
# CAMPAIGN_LEVEL, CAMPAIGN_PROBLEM, CAMPAIGN_ROUND set. It copies a fixture
# into the workspace: the schedule (round -> fixture) comes from
# MOCK_SCHEDULE, a comma-separated list of fixture basenames indexed by round
# (1-based); rounds past the end reuse the last entry.
#
#   MOCK_SCHEDULE="reject_outfragment.cu,relu_pass.cu" -> round 1 rejects,
#   round 2 (and later) submits the good candidate.
set -euo pipefail
FIXTURES="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fixtures"
SCHEDULE="${MOCK_SCHEDULE:-relu_pass.cu}"
IFS=',' read -r -a ENTRIES <<< "$SCHEDULE"
IDX=$((CAMPAIGN_ROUND - 1))
[ "$IDX" -ge "${#ENTRIES[@]}" ] && IDX=$(( ${#ENTRIES[@]} - 1 ))
SRC="$FIXTURES/${ENTRIES[$IDX]}"
[ -f "$SRC" ] || { echo "mock-generator: no fixture $SRC" >&2; exit 1; }
mkdir -p "$CAMPAIGN_WORKSPACE"
cp "$SRC" "$CAMPAIGN_WORKSPACE/candidate.cu"
echo "mock-generator: round $CAMPAIGN_ROUND -> ${ENTRIES[$IDX]}"
