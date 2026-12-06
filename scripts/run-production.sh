#!/usr/bin/env bash
# run-production.sh -- run the FULL campaign (every compiled spec, KernelBench
# levels 1 and 2) across a fixed roster of models, sequentially and
# autonomously: one model's failure never blocks the next.
#
#   bash scripts/run-production.sh [start-tag]
#   nohup bash scripts/run-production.sh > production.out 2>&1 &   # detached
#
# Optional [start-tag] (e.g. `opus-5-fast`) skips the models BEFORE that tag
# in the roster — for resuming a sweep without fast-forwarding through
# already-finished campaigns. Each campaign is itself crash-resumable, so
# rerunning without the argument is also safe, just slower to skip through.
#
# Per model: logs/archives land in the usual namespaces under
# logging/<model-tag>/prod (plus cuda-kernels/... and
# KernelValidation/proving-environment/...). Every important event
# (model start/end, campaign/problem/round boundaries with durations) is
# appended to logging/timeline.log. Each campaign is crash-resumable: rerun
# this script and completed problems are skipped, partial ones resume.
#
# Do NOT run `lake build` in this repo while this is going: the controller
# owns the build cache.

set -u
cd "$(dirname "$0")/.."

# model id (opencode) -> log namespace tag, run as "<id>|<tag>"
MODELS=(
  "openai/gpt-5.6-terra-fast|gpt-5-fast"
  "anthropic/claude-opus-5-fast|opus-5-fast"
)

EXPERIMENT="prod"
LEVELS="1 2"
PROVER_BUDGET=300
TIMELINE="logging/timeline.log"

# Run ONLY the problems with compiled spec modules (KernelValidationSpecs
# sidecars) — not the whole KernelBench level (which would burn an
# fx-extraction + spec-generation attempt on ~170 unsupported problems per
# model before skipping them).
PROBLEMS=$(ls KernelValidationSpecs/Level*/S*.json \
             | sed 's|.*/S||; s|\.json$||' | sort -u | tr '\n' ' ')
echo "compiled-spec problems: $(echo $PROBLEMS | wc -w)"

ts() { date -u +%Y-%m-%dT%H:%M:%S%z; }
tl() {
  mkdir -p "$(dirname "$TIMELINE")"
  echo "$(ts) [production] $*" | tee -a "$TIMELINE"
}

tl "PRODUCTION SWEEP START: ${#MODELS[@]} models, levels $LEVELS, experiment $EXPERIMENT"
SWEEP_T0=$(date +%s)

START_TAG="${1:-}"
STARTED=$([ -z "$START_TAG" ] && echo 1 || echo 0)

for entry in "${MODELS[@]}"; do
  model="${entry%%|*}"
  tag="${entry##*|}"
  if [ "$STARTED" = 0 ]; then
    if [ "$tag" = "$START_TAG" ]; then STARTED=1
    else tl "MODEL SKIP: $model (tag $tag) — before start tag $START_TAG"; continue
    fi
  fi
  tl "MODEL START: $model (tag $tag)"
  T0=$(date +%s)
  python3 scripts/run-campaign.py \
      --model "$model" --model-tag "$tag" --experiment "$EXPERIMENT" \
      --levels $LEVELS --problems $PROBLEMS \
      --prover-budget "$PROVER_BUDGET" \
      --timeline "$TIMELINE" < /dev/null
  rc=$?
  tl "MODEL END: $model (tag $tag) exit=$rc ($(( $(date +%s) - T0 ))s)"
  if [ "$rc" -ne 0 ]; then
    tl "MODEL $tag exited nonzero; continuing with the next model"
  fi
done

tl "PRODUCTION SWEEP END ($(( $(date +%s) - SWEEP_T0 ))s total)"
