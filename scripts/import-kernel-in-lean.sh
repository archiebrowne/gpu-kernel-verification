#!/usr/bin/env bash
# import-kernel-in-lean.sh -- the strict CUDA -> Lean admission gate.
#
# IMPORT_OK is reported only when ALL of the following hold:
#   1. the candidate contains at least one concrete __global__ kernel,
#   2. the translator EMITs every kernel (zero REJECTs -- a partial
#      translation is an import failure),
#   3. every emitted Lean file elaborates cleanly with the proof stripped
#      (structure + contract WIRING against the problem's fx-graph spec
#      module, including the JOINT GUARD `<SpecNs>.Scalar = Scalar := rfl`),
# The PyTorch specification is attached by pointing the translator at the
# problem's generated spec module (KernelValidationSpecs.Level<N>.S<slug>),
# which itself `#import_fx_graph`s the problem's fx IR. That module must be
# built before this gate runs (the campaign controller prepares it once per
# problem); a missing spec sidecar is SPEC_UNAVAILABLE, an infrastructure
# failure distinct from a candidate failure.
#
# Exit status: 0 iff IMPORT_OK. The final stdout line is always exactly
# `IMPORT_OK` or `IMPORT_FAILED <category>`. Full diagnostics go to --log,
# and a machine-readable result to --json. This script never invokes a model
# and never mutates the candidate.
#
# Usage:
#   import-kernel-in-lean.sh --cu CANDIDATE.cu --level N --problem SLUG \
#       --round-lean OUT.lean --workdir DIR [--log FILE] [--json FILE]
#
# Categories (import.json .category):
#   NO_KERNEL | TRANSLATE_REFUSED | TRANSLATE_ERROR | ELAB_FAILED |
#   SPEC_UNAVAILABLE | HELPERS_UNAVAILABLE | TIMEOUT

set -u
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/campaign-env.sh"

CU="" LEVEL="" PROBLEM="" ROUND_LEAN="" WORKDIR="" LOG="" JSON=""
while [ $# -gt 0 ]; do
  case "$1" in
    --cu) CU="$2"; shift 2;;
    --level) LEVEL="$2"; shift 2;;
    --problem) PROBLEM="$2"; shift 2;;
    --round-lean) ROUND_LEAN="$2"; shift 2;;
    --workdir) WORKDIR="$2"; shift 2;;
    --log) LOG="$2"; shift 2;;
    --json) JSON="$2"; shift 2;;
    *) echo "unknown argument: $1" >&2; exit 3;;
  esac
done
[ -n "$CU" ] && [ -n "$LEVEL" ] && [ -n "$PROBLEM" ] && [ -n "$ROUND_LEAN" ] \
  && [ -n "$WORKDIR" ] || { echo "usage: see header" >&2; exit 3; }
CU="$(kv_abspath "$CU")"
ROUND_LEAN="$(kv_abspath "$ROUND_LEAN")"
WORKDIR="$(kv_abspath "$WORKDIR")"
LOG="${LOG:-$WORKDIR/import-kernel-in-lean.log}"
JSON="${JSON:-$WORKDIR/import.json}"
LOG="$(kv_abspath "$LOG")"
JSON="$(kv_abspath "$JSON")"
mkdir -p "$WORKDIR" "$(dirname "$ROUND_LEAN")" "$(dirname "$LOG")" "$(dirname "$JSON")"
: > "$LOG"

kv_require lake "$KV_LAKE"
kv_require python3 "$(command -v python3 || true)"

log() { echo "$*" | tee -a "$LOG"; }

# fail CATEGORY DETAIL -- write JSON, print verdict, exit 1.
fail() {
  local category="$1" detail="$2"
  python3 - "$JSON" "$category" "$detail" "$TRANSLATE_LOG" <<'PY'
import json, sys, pathlib
out, category, detail, tlog = sys.argv[1:5]
translate = pathlib.Path(tlog).read_text() if pathlib.Path(tlog).exists() else ""
json.dump({"status": "IMPORT_FAILED", "category": category, "detail": detail,
           "translate_log_tail": translate[-8000:]},
          open(out, "w"), indent=2)
PY
  log "IMPORT_FAILED $category"
  exit 1
}

TRANSLATE_LOG="$WORKDIR/translate.log"

# ---- 0. spec module sidecar --------------------------------------------------
SIDE="$KV_REPO_ROOT/KernelValidationSpecs/Level$LEVEL/S$PROBLEM.json"
if [ ! -f "$SIDE" ]; then
  : > "$TRANSLATE_LOG"
  fail SPEC_UNAVAILABLE "spec sidecar not found: $SIDE (controller must prepare the problem first)"
fi
SPEC_MODULE=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['module'])" "$SIDE")
SPEC_NAME=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['spec'] or '')" "$SIDE")
SPEC_VALID=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('valid') or '')" "$SIDE")
SPEC_KIND=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('spec_kind') or 'elementwise')" "$SIDE")
# Contract wiring per spec family. `elementwise` uses the scalar `spec`;
# `matmul_2d` uses the sidecar's INDEXED kernel_contract (out[i]! = specAt … i,
# with __IN<i>__/__NAT<i>__ placeholders the translator resolves against the
# candidate's own signature). Anything else is refused honestly.
SPEC_IDX=""; SPEC_BOUND=""; SPEC_BINDS=()
case "$SPEC_KIND" in
  elementwise)
    if [ -z "$SPEC_NAME" ]; then
      fail SPEC_UNAVAILABLE "elementwise sidecar without a scalar spec name (sidecar: $SIDE)"
    fi
    ;;
  matmul_2d|linear_elementwise|rowwise_reduction|global_reduction)
    SPEC_IDX=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['kernel_contract']['spec_indexed'])" "$SIDE" 2>/dev/null || true)
    SPEC_BOUND=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['kernel_contract']['bound'])" "$SIDE" 2>/dev/null || true)
    if [ -z "$SPEC_IDX" ] || [ -z "$SPEC_BOUND" ]; then
      fail SPEC_UNAVAILABLE "$SPEC_KIND sidecar without kernel_contract (regenerate the spec module; sidecar: $SIDE)"
    fi
    while IFS= read -r b; do [ -n "$b" ] && SPEC_BINDS+=("$b"); done < <(
      python3 -c "import json,sys
for b in json.load(open(sys.argv[1]))['kernel_contract'].get('binds') or []: print(b)" "$SIDE")
    ;;
  *)
    fail SPEC_UNAVAILABLE "spec_kind '$SPEC_KIND' has no kernel-side contract wiring yet (sidecar: $SIDE)"
    ;;
esac

# ---- 0.5. per-problem helper lemma library ------------------------------------
# The emitted round file imports KernelValidationHelpers (reset per problem by
# the controller, extendable by the caged prover), and `lake env lean` does
# not build imports, so the module must be built here. The controller reverts
# a broken library after each round, so a failure here is an infrastructure
# error (like SPEC_UNAVAILABLE), never the candidate's fault.
if ! ( cd "$KV_REPO_ROOT" && \
       timeout "$KV_LEAN_TIMEOUT" "$KV_LAKE" build KernelValidationHelpers ) \
     > "$WORKDIR/helpers-build.log" 2>&1; then
  : > "$TRANSLATE_LOG"
  cat "$WORKDIR/helpers-build.log" >> "$LOG"
  fail HELPERS_UNAVAILABLE "KernelValidationHelpers failed to build; see helpers-build.log"
fi

# ---- 1. translate (CUDA -> Velvet method, contract wired to the fx spec) ----
if ! kv_have_clang; then
  : > "$TRANSLATE_LOG"
  fail TRANSLATE_ERROR "no usable clang front end: set KERNELEQ_CLANG (clang++-17) or start a docker daemon"
fi

TRANSLATE_ARGS=(--ieee --intrinsics-import KernelValidation.Intrinsics
                --helpers-import KernelValidationHelpers
                --spec-import "$SPEC_MODULE"
                --out "$ROUND_LEAN")
if [ -n "$SPEC_IDX" ]; then
  TRANSLATE_ARGS+=(--spec-indexed "$SPEC_IDX" --bound "$SPEC_BOUND")
  for b in "${SPEC_BINDS[@]}"; do TRANSLATE_ARGS+=(--spec-bind "$b"); done
else
  TRANSLATE_ARGS+=(--spec "$SPEC_NAME")
  if [ -n "$SPEC_VALID" ]; then TRANSLATE_ARGS+=(--spec-valid "$SPEC_VALID"); fi
fi

log "== translate: $CU"
log "   spec module: $SPEC_MODULE  kind: $SPEC_KIND  spec: ${SPEC_NAME:-<indexed: $SPEC_IDX>}  valid: ${SPEC_VALID:-<none>}"
if ! timeout 600 python3 "$KV_TRANSLATOR" "$CU" "${TRANSLATE_ARGS[@]}" \
     > "$TRANSLATE_LOG" 2>&1; then
  cat "$TRANSLATE_LOG" >> "$LOG"
  fail TRANSLATE_ERROR "translator subprocess failed (crash or timeout); see translate.log"
fi
cat "$TRANSLATE_LOG" >> "$LOG"

# The translator exits 0 even when every kernel is refused: scrape stdout.
NKERNELS=$(sed -n 's/^\([0-9][0-9]*\) concrete __global__ kernel(s).*/\1/p' "$TRANSLATE_LOG" | head -1)
NKERNELS="${NKERNELS:-0}"
EMITS=$(grep -c '^  EMIT ' "$TRANSLATE_LOG" || true)
REJECTS=$(grep -c '^  REJECT ' "$TRANSLATE_LOG" || true)

if [ "$NKERNELS" -eq 0 ]; then
  fail NO_KERNEL "candidate contains no concrete __global__ kernel"
fi
if [ "$REJECTS" -gt 0 ] || [ "$EMITS" -eq 0 ]; then
  DETAIL=$(grep '^  REJECT ' "$TRANSLATE_LOG" | sed 's/^  //' | head -20)
  fail TRANSLATE_REFUSED "${DETAIL:-no kernel emitted}"
fi

# Emitted files: the first kernel keeps ROUND_LEAN's name, later kernels get
# __<kernelname> suffixes; the translator prints each as "         -> <path>".
EMITTED=()
while IFS= read -r line; do EMITTED+=("$line"); done < <(sed -n 's/^ *-> //p' "$TRANSLATE_LOG")
if [ "${#EMITTED[@]}" -eq 0 ]; then
  fail TRANSLATE_ERROR "EMIT reported but no output file recorded"
fi

# ---- 2. elaborate every emitted file with the proof stripped -----------------
# `prove_correct <name> by\n  loom_solve` is removed so this stage checks
# structure + wiring, not provability. The trailing `#print axioms
# <ns>.<method>_correct` audit hook references the correctness theorem that
# `prove_correct` defines, so it must be stripped along with the proof.
# Proof search happens later (validate-submission.sh); its failure consumes
# a valid attempt, an elaboration failure here does not.
WF_DIR="$WORKDIR/wf"
mkdir -p "$WF_DIR"
ELAB_FAIL=""
for f in "${EMITTED[@]}"; do
  base="$(basename "$f")"
  wf="$WF_DIR/wf_$base"
  sed -e '/^prove_correct /d' -e '/^  loom_solve$/d' \
      -e '/^#print axioms /d' "$f" > "$wf"
  log "== elaborate (proof stripped): $base"
  ELOG="$WF_DIR/wf_$base.log"
  kv_run_lean "$wf" "$ELOG"; rc=$?
  nerr=$(kv_count_lean_errors "$ELOG")
  cat "$ELOG" >> "$LOG"
  if [ "$rc" -eq 124 ]; then
    fail TIMEOUT "elaboration of $base exceeded ${KV_LEAN_TIMEOUT}s"
  fi
  if [ "$rc" -ne 0 ] || [ "${nerr:-0}" -gt 0 ]; then
    ELAB_FAIL="$base"
    break
  fi
done
if [ -n "$ELAB_FAIL" ]; then
  python3 - "$JSON" "$ELAB_FAIL" "$WF_DIR" "$TRANSLATE_LOG" <<'PY'
import json, sys, pathlib
out, base, wfdir, tlog = sys.argv[1:5]
elog = pathlib.Path(wfdir) / f"wf_{base}.log"
json.dump({"status": "IMPORT_FAILED", "category": "ELAB_FAILED",
           "detail": f"Lean elaboration failed for {base} (proof-stripped)",
           "elab_log_tail": elog.read_text()[-8000:] if elog.exists() else "",
           "translate_log_tail": pathlib.Path(tlog).read_text()[-4000:]},
          open(out, "w"), indent=2)
PY
  log "IMPORT_FAILED ELAB_FAILED"
  exit 1
fi

# ---- 3. success ---------------------------------------------------------------
python3 - "$JSON" "$NKERNELS" "$EMITS" "$TRANSLATE_LOG" "${EMITTED[@]}" <<'PY'
import json, sys, pathlib
out, nk, emits, tlog, *files = sys.argv[1:]
json.dump({"status": "IMPORT_OK", "kernels": int(nk), "emits": int(emits),
           "emitted_files": files,
           "translate_log_tail": pathlib.Path(tlog).read_text()[-4000:]},
          open(out, "w"), indent=2)
PY
log "IMPORT_OK"
exit 0
