#!/usr/bin/env bash
# validate-submission.sh -- deterministic post-round validation hook.
#
# Runs after EVERY valid attempt (successful import), unconditionally, and
# records both results even when one has already failed:
#
#   LEAN SEMANTIC RESULT -- independent rerun. The round file (with its
#     `prove_correct ... loom_solve` proof, possibly edited by the caged
#     prover agent) is elaborated fresh; a pass additionally requires:
#       * frozen-region integrity: everything above `prove_correct` is
#         byte-identical to the gate-emitted original (loop `invariant`
#         lines masked on both sides -- strengthening invariants is the
#         one legal edit inside the method body),
#       * no forbidden constructs in the proof region (sorry, admit,
#         native_decide, axiom, unsafe, opaque, implemented_by, extern,
#         partial def, macro, elab, new imports, heartbeat/recursion raises),
#       * axiom audit: every `#print axioms` in the output reports a subset
#         of {propext, Classical.choice, Quot.sound}.
#     Neither a model agent nor its transcript is ever trusted for this.
#
#   VERCORS SAFETY RESULT -- VerCors is the AUTHORITATIVE thread and memory
#     safety validator. Pass iff the recorded subprocess prints
#     "Verification completed successfully." and exits 0. A crash, timeout,
#     inconclusive run, or missing binary is NOT a pass.
#
# Exit status: 0 when the hook completed and recorded both results
# (regardless of pass/fail); nonzero only for usage/internal errors.
# Final stdout line: `SUBMISSION lean=<ST> vercors=<ST> joint=<true|false>`.
#
# Usage:
#   validate-submission.sh --cu KERNEL.cu --round-lean ROUND.lean \
#       --orig ROUND.lean.orig --workdir DIR [--log FILE] [--json FILE] \
#       [--helpers HELPERS.lean]  # per-problem lemma library: audited
#                                 # (forbidden constructs, import whitelist)
#                                 # and rebuilt; failure = lean FAIL_HELPERS
#       [--extra-lean FILE ...]   # __<kernel> siblings of multi-kernel rounds
#       [--skip-vercors]          # prover pre-checks only: record vercors as
#                                 # SKIPPED (never a pass); the round's final
#                                 # validation must not pass this flag

set -u
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/campaign-env.sh"

CU="" ROUND_LEAN="" ORIG="" WORKDIR="" LOG="" JSON="" HELPERS=""
SKIP_VERCORS=false
VERCORS_ONLY=false
EXTRA_LEAN=()
while [ $# -gt 0 ]; do
  case "$1" in
    --cu) CU="$2"; shift 2;;
    --round-lean) ROUND_LEAN="$2"; shift 2;;
    --orig) ORIG="$2"; shift 2;;
    --workdir) WORKDIR="$2"; shift 2;;
    --log) LOG="$2"; shift 2;;
    --json) JSON="$2"; shift 2;;
    --extra-lean) EXTRA_LEAN+=("$2"); shift 2;;
    --helpers) HELPERS="$2"; shift 2;;
    --skip-vercors) SKIP_VERCORS=true; shift 1;;
    # --vercors-only: judge ONLY thread/memory safety of the .cu (used by the
    # controller on IMPORT_FAILED rounds, where no Lean contract exists but
    # the safety statistic is still wanted per round). Lean is recorded as
    # SKIPPED and can never pass this way.
    --vercors-only) VERCORS_ONLY=true; shift 1;;
    *) echo "unknown argument: $1" >&2; exit 3;;
  esac
done
if [ "$VERCORS_ONLY" = true ]; then
  [ -n "$CU" ] && [ -n "$WORKDIR" ] || { echo "usage: see header" >&2; exit 3; }
  ROUND_LEAN="${ROUND_LEAN:-/nonexistent}"
else
  [ -n "$CU" ] && [ -n "$ROUND_LEAN" ] && [ -n "$WORKDIR" ] || {
    echo "usage: see header" >&2; exit 3; }
fi
CU="$(kv_abspath "$CU")"
ROUND_LEAN="$(kv_abspath "$ROUND_LEAN")"
WORKDIR="$(kv_abspath "$WORKDIR")"
[ -n "$ORIG" ] && ORIG="$(kv_abspath "$ORIG")"
[ -n "$HELPERS" ] && HELPERS="$(kv_abspath "$HELPERS")"
if [ "${#EXTRA_LEAN[@]}" -gt 0 ]; then
  _abs=(); for f in "${EXTRA_LEAN[@]}"; do _abs+=("$(kv_abspath "$f")"); done
  EXTRA_LEAN=("${_abs[@]}")
fi
LOG="${LOG:-$WORKDIR/validate-submission.log}"
JSON="${JSON:-$WORKDIR/validate-submission.json}"
LOG="$(kv_abspath "$LOG")"
JSON="$(kv_abspath "$JSON")"
mkdir -p "$WORKDIR" "$(dirname "$LOG")" "$(dirname "$JSON")"
: > "$LOG"
log() { echo "$*" | tee -a "$LOG"; }

kv_require lake "$KV_LAKE"
kv_require python3 "$(command -v python3 || true)"

LEAN_STATUS="FAIL_ELAB"
LEAN_DETAIL=""
AXIOMS_JSON="[]"

if [ "$VERCORS_ONLY" = true ]; then
  LEAN_STATUS="SKIPPED"
  LEAN_DETAIL="--vercors-only: no Lean contract for this round (import failed); never a pass"
  HELPERS_STATUS="SKIPPED"
  HELPERS_DETAIL="--vercors-only"
  HELPERS_LOG="$WORKDIR/helpers-build.log"
  AUDIT_JSON="$WORKDIR/lean-audit.json"
  log "-- lean semantic result: SKIPPED (--vercors-only)"
else

# ---- 0. helper lemma library: audit + build (--helpers, optional) -------------
# The round contract imports the per-problem library, so an unbuildable or
# audit-failing library blocks the Lean stage outright (FAIL_HELPERS); relying
# on a stale .olean would let the archived source diverge from what was
# actually elaborated. The audit forbids the same proof-subversion constructs
# as the proof region and whitelists imports; the axiom audit on the round
# file (below) independently covers anything a helper lemma smuggles in.
HELPERS_STATUS="SKIPPED"
HELPERS_DETAIL="no --helpers provided"
HELPERS_LOG="$WORKDIR/helpers-build.log"
if [ -n "$HELPERS" ]; then
  if [ ! -f "$HELPERS" ]; then
    HELPERS_STATUS="FAIL_AUDIT"; HELPERS_DETAIL="helpers file not found: $HELPERS"
  else
    HAUDIT=$(python3 - "$HELPERS" <<'PY'
import json, re, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_text()

def strip_inert(s: str) -> str:
    """Blank out Lean comments (nested /- -/ and line --) and string
    literals, preserving offsets/newlines, so the audit sees only code.
    Comments are inert (no evasion possible by removing them), and keeping
    string contents would let `"--"` hide the rest of a code line."""
    out, i, n = list(s), 0, len(s)
    def blank(a, b):
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "
    while i < n:
        c2 = s[i:i+2]
        if c2 == "/-":                      # nested block comment
            depth, j = 1, i + 2
            while j < n and depth:
                if s[j:j+2] == "/-": depth += 1; j += 2
                elif s[j:j+2] == "-/": depth -= 1; j += 2
                else: j += 1
            blank(i, j); i = j
        elif c2 == "--":                    # line comment
            j = s.find("\n", i)
            j = n if j < 0 else j
            blank(i, j); i = j
        elif s[i] == '"':                   # string literal
            j = i + 1
            while j < n and s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            blank(i, j + 1); i = j + 1
        else:
            i += 1
    return "".join(out)

text = strip_inert(raw)
bad = []
FORBIDDEN = re.compile(
    r"\b(sorry|admit|native_decide|axiom|unsafe|partial\s+def|opaque|"
    r"implemented_by|extern|macro|elab)\b"
    r"|maxRecDepth\s+(?:[5-9]\d{3,}|\d{5,})"
    r"|maxHeartbeats\s+(?:[2-9]\d{6,}|\d{8,})", re.M)
for m in FORBIDDEN.finditer(text):
    bad.append(m.group(0).strip())
ALLOWED = ("Velvet", "Loom", "KernelValidation.Intrinsics",
           "KernelValidation.Float32Context", "KernelValidationSpecs.")
for m in re.finditer(r"^\s*import\s+(\S+)", text, re.M):
    mod = m.group(1)
    if not any(mod == a or mod.startswith(a) for a in ALLOWED):
        bad.append(f"import {mod} (not whitelisted)")
print(json.dumps({"ok": not bad, "bad": bad}))
PY
)
    HOK=$(printf '%s' "$HAUDIT" | python3 -c "import json,sys;print(json.load(sys.stdin)['ok'])")
    if [ "$HOK" != "True" ]; then
      HELPERS_STATUS="FAIL_AUDIT"
      HELPERS_DETAIL="forbidden constructs or non-whitelisted imports: $HAUDIT"
    else
      log "== helpers: lake build KernelValidationHelpers"
      ( cd "$KV_REPO_ROOT" && \
        timeout "$KV_LEAN_TIMEOUT" "$KV_LAKE" build KernelValidationHelpers ) \
        > "$HELPERS_LOG" 2>&1
      hrc=$?
      cat "$HELPERS_LOG" >> "$LOG"
      if [ "$hrc" -eq 124 ]; then
        HELPERS_STATUS="FAIL_BUILD"; HELPERS_DETAIL="build exceeded ${KV_LEAN_TIMEOUT}s"
      elif [ "$hrc" -ne 0 ]; then
        HELPERS_STATUS="FAIL_BUILD"; HELPERS_DETAIL="lake build KernelValidationHelpers failed (exit $hrc)"
      else
        HELPERS_STATUS="OK"; HELPERS_DETAIL="audit clean, library builds"
      fi
    fi
  fi
  log "-- helpers library: $HELPERS_STATUS ($HELPERS_DETAIL)"
fi

# ---- 1a. frozen-region + forbidden-token audit (pure text, no model trust) ---
AUDIT_JSON="$WORKDIR/lean-audit.json"
python3 - "$ROUND_LEAN" "${ORIG:-}" "$AUDIT_JSON" <<'PY'
import json, re, sys, pathlib

round_path, orig_path, out = sys.argv[1:4]
result = {"frozen_ok": True, "forbidden": [], "notes": []}

def strip_inert(s: str) -> str:
    """Blank out Lean comments (nested /- -/ and line --) and string
    literals, preserving offsets/newlines, so the forbidden-token scan sees
    only code. Comments/strings are inert, and the translator itself emits
    `-- ... axiom-clean.` which must not trip the audit."""
    out_, i, n = list(s), 0, len(s)
    def blank(a, b):
        for k in range(a, b):
            if out_[k] != "\n":
                out_[k] = " "
    while i < n:
        c2 = s[i:i+2]
        if c2 == "/-":
            depth, j = 1, i + 2
            while j < n and depth:
                if s[j:j+2] == "/-": depth += 1; j += 2
                elif s[j:j+2] == "-/": depth -= 1; j += 2
                else: j += 1
            blank(i, j); i = j
        elif c2 == "--":
            j = s.find("\n", i)
            j = n if j < 0 else j
            blank(i, j); i = j
        elif s[i] == '"':
            j = i + 1
            while j < n and s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            blank(i, j + 1); i = j + 1
        else:
            i += 1
    return "".join(out_)

text = pathlib.Path(round_path).read_text()

# Split at the first `prove_correct <name> by` line: everything above is the
# generated frozen region (imports, Scalar, spec wiring, method + contract);
# everything from that line on is the proof region the prover may edit.
m = re.search(r"^prove_correct \S+ by\s*$", text, re.M)
if not m:
    result["frozen_ok"] = False
    result["notes"].append("no `prove_correct <name> by` line found")
    prefix, proof_region = text, ""
else:
    prefix, proof_region = text[:m.start()], text[m.start():]

def mask_invariants(s: str) -> str:
    # Loop invariants are the one legal edit inside the frozen region:
    # strengthening them is proof work, not contract work. Lines are DROPPED
    # (not blanked) so the prover may also ADD invariant lines — a loop can
    # legitimately need several (e.g. `k ≤ K` plus a dot-product
    # accumulator invariant); everything else must match byte-for-byte.
    return "\n".join(ln for ln in s.splitlines()
                     if not re.match(r"\s*invariant\b", ln))

if orig_path:
    orig = pathlib.Path(orig_path).read_text()
    m0 = re.search(r"^prove_correct \S+ by\s*$", orig, re.M)
    orig_prefix = orig[:m0.start()] if m0 else orig
    if mask_invariants(prefix) != mask_invariants(orig_prefix):
        result["frozen_ok"] = False
        result["notes"].append("frozen region differs from gate-emitted original "
                               "(invariant lines masked)")
    # The trailing audit hooks must survive: `end <ns>` and `#print axioms`.
    for needle in [ln for ln in orig.splitlines()
                   if ln.startswith("#print axioms ") or ln.startswith("end ")]:
        if needle not in text:
            result["frozen_ok"] = False
            result["notes"].append(f"required line removed: {needle!r}")
else:
    result["notes"].append("no --orig provided: frozen-region check skipped")

FORBIDDEN = re.compile(
    r"\b(sorry|admit|native_decide|axiom|unsafe|partial\s+def|opaque|"
    r"implemented_by|extern|macro|elab)\b|^\s*import\s"
    r"|maxRecDepth\s+(?:[5-9]\d{3,}|\d{5,})"
    r"|maxHeartbeats\s+(?:[2-9]\d{6,}|\d{8,})", re.M)
for mm in FORBIDDEN.finditer(strip_inert(proof_region)):
    result["forbidden"].append(mm.group(0).strip())

json.dump(result, open(out, "w"), indent=2)
PY

FROZEN_OK=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['frozen_ok'])" "$AUDIT_JSON")
NFORBIDDEN=$(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['forbidden']))" "$AUDIT_JSON")

if [ "$HELPERS_STATUS" != "SKIPPED" ] && [ "$HELPERS_STATUS" != "OK" ]; then
  LEAN_STATUS="FAIL_HELPERS"
  LEAN_DETAIL="helper lemma library rejected ($HELPERS_STATUS); see helpers section"
elif [ "$FROZEN_OK" != "True" ]; then
  LEAN_STATUS="FAIL_FROZEN"
  LEAN_DETAIL="frozen region modified; see lean-audit.json"
elif [ "$NFORBIDDEN" -gt 0 ]; then
  LEAN_STATUS="FAIL_FORBIDDEN"
  LEAN_DETAIL="forbidden constructs in proof region; see lean-audit.json"
else
  # ---- 1b. independent full elaboration (proof included) + axiom audit -------
  LEAN_OK=true
  LEAN_T0=$(date +%s)
  for f in "$ROUND_LEAN" ${EXTRA_LEAN[@]+"${EXTRA_LEAN[@]}"}; do
    base="$(basename "$f")"
    ELOG="$WORKDIR/lean_$base.log"
    log "== lean (full, independent rerun): $base"
    kv_run_lean "$f" "$ELOG"; rc=$?
    nerr=$(kv_count_lean_errors "$ELOG")
    LEAN_ELOG="$ELOG"
    cat "$ELOG" >> "$LOG"
    if [ "$rc" -eq 124 ]; then LEAN_STATUS="FAIL_TIMEOUT"; LEAN_DETAIL="$base exceeded ${KV_LEAN_TIMEOUT}s"; LEAN_OK=false; break; fi
    if [ "$rc" -ne 0 ] || [ "${nerr:-0}" -gt 0 ]; then LEAN_STATUS="FAIL_ELAB"; LEAN_DETAIL="$base: $nerr error line(s)"; LEAN_OK=false; break; fi
    # Axiom audit: the emitted file ends with `#print axioms <ns>.<method>_correct`;
    # its output must list a subset of the three standard axioms. KIntrinsics
    # symbols are `opaque` constants, not axioms, so they never appear here.
    AX=$(python3 - "$ELOG" <<'PY'
import re, sys, json
txt = open(sys.argv[1]).read()
allowed = {"propext", "Classical.choice", "Quot.sound"}
found, bad = [], []
for m in re.finditer(r"'([^']+)' depends on axioms: \[([^\]]*)\]", txt):
    axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
    found.append({"decl": m.group(1), "axioms": axs})
    bad += [a for a in axs if a not in allowed]
if not found and "does not depend on any axioms" not in txt:
    print(json.dumps({"ok": False, "found": [], "bad": ["<no #print axioms output>"]}))
else:
    print(json.dumps({"ok": not bad, "found": found, "bad": sorted(set(bad))}))
PY
)
    AXIOMS_JSON="$AX"
    AXOK=$(printf '%s' "$AX" | python3 -c "import json,sys;print(json.load(sys.stdin)['ok'])")
    if [ "$AXOK" != "True" ]; then
      LEAN_STATUS="FAIL_AXIOMS"; LEAN_DETAIL="$base: axiom audit failed: $AX"; LEAN_OK=false; break
    fi
  done
  if [ "$LEAN_OK" = true ]; then LEAN_STATUS="PASS"; LEAN_DETAIL="all files elaborate, axiom-clean"; fi
  LEAN_SECONDS=$(( $(date +%s) - LEAN_T0 ))
fi
log "-- lean semantic result: $LEAN_STATUS ($LEAN_DETAIL; ${LEAN_SECONDS:-0}s)"

fi  # VERCORS_ONLY

# ---- 2. VerCors: authoritative thread + memory safety -------------------------
VERCORS_STATUS="UNAVAILABLE"
VERCORS_DETAIL=""
VLOG="$WORKDIR/vercors.log"
if [ "$SKIP_VERCORS" = true ]; then
  VERCORS_STATUS="SKIPPED"
  VERCORS_DETAIL="skipped (--skip-vercors: prover pre-check; never a pass)"
elif [ -n "$KV_VERCORS" ] && command -v "$KV_VERCORS" >/dev/null 2>&1; then
  # This pinned VerCors 2.4.0 binary is NONDETERMINISTIC: correct kernels
  # intermittently CRASH (blame-handler bug) or spuriously FAIL/TIMEOUT on
  # guarded-permission contracts (cf. tests/fixtures/relu_pass.cu header and
  # tests/fixtures/vercors-mwe/). Policy (best-of-N, stop on PASS): run up to
  # KV_VERCORS_ATTEMPTS times (default 3) and accept a PASS from ANY attempt;
  # a non-PASS is recorded only after every attempt failed. Every attempt's
  # verdict is recorded in the round JSON (`vercors.attempt_verdicts`) so a
  # flaky pass stays visible in the stats.
  VERCORS_T0=$(date +%s)
  attempt=0
  VERCORS_ATTEMPT_VERDICTS=""
  while :; do
    attempt=$((attempt + 1))
    log "== vercors: $CU (timeout ${KV_VERCORS_TIMEOUT}s; attempt $attempt of ≤${KV_VERCORS_ATTEMPTS:-3})"
    # stdin from /dev/null: VerCors spawns an interactive stdin reader that
    # throws java.io.IOException (EIO) and can hang the run when stdin is an
    # inherited terminal it cannot own (subprocess capture, background jobs).
    timeout "$KV_VERCORS_TIMEOUT" "$KV_VERCORS" "$CU" < /dev/null > "$VLOG" 2>&1
    rc=$?
    cat "$VLOG" >> "$LOG"
    if [ "$rc" -eq 124 ]; then
      VERCORS_STATUS="TIMEOUT"; VERCORS_DETAIL="exceeded ${KV_VERCORS_TIMEOUT}s on $attempt attempt(s)"
    elif grep -q "VerCors has crashed" "$VLOG"; then
      VERCORS_STATUS="CRASH"
      VERCORS_DETAIL="VerCors crashed (known intermittent blame-handler crash, or a spec-language issue in the annotations)"
    elif [ "$rc" -eq 0 ] && grep -q "Verification completed successfully." "$VLOG"; then
      VERCORS_STATUS="PASS"; VERCORS_DETAIL="verification completed successfully (attempt $attempt)"
    else
      VERCORS_STATUS="FAIL"
      VERCORS_DETAIL=$(grep -E "^\[ERROR\]|https://utwente.nl/vercors#" "$VLOG" | head -10)
      VERCORS_DETAIL="${VERCORS_DETAIL:-verdict not successful (exit $rc)}"
    fi
    VERCORS_ATTEMPT_VERDICTS="${VERCORS_ATTEMPT_VERDICTS:+$VERCORS_ATTEMPT_VERDICTS,}$VERCORS_STATUS"
    [ "$VERCORS_STATUS" = "PASS" ] && break
    [ "$attempt" -lt "${KV_VERCORS_ATTEMPTS:-3}" ] || break
    log "-- vercors $VERCORS_STATUS on attempt $attempt; retrying (nondeterministic verifier; stop on PASS)"
  done
  if [ "$VERCORS_STATUS" != "PASS" ] && [ "$attempt" -gt 1 ]; then
    VERCORS_DETAIL="$VERCORS_DETAIL [no pass in $attempt attempts: $VERCORS_ATTEMPT_VERDICTS]"
  fi
  VERCORS_SECONDS=$(( $(date +%s) - VERCORS_T0 ))
else
  VERCORS_DETAIL="vercors binary not found (KV_VERCORS/PATH); an unavailable run is not a pass"
fi
log "-- vercors safety result: $VERCORS_STATUS"

# ---- 3. machine-readable record ------------------------------------------------
JOINT=false
if [ "$LEAN_STATUS" = "PASS" ] && [ "$VERCORS_STATUS" = "PASS" ]; then JOINT=true; fi

printf '%s' "$AXIOMS_JSON" > "$WORKDIR/axioms.json"
python3 - "$JSON" "$LEAN_STATUS" "$LEAN_DETAIL" "$VERCORS_STATUS" "$VERCORS_DETAIL" \
  "$JOINT" "$AUDIT_JSON" "$VLOG" "$WORKDIR/axioms.json" \
  "$HELPERS_STATUS" "$HELPERS_DETAIL" "$HELPERS_LOG" \
  "${LEAN_SECONDS:-}" "${VERCORS_SECONDS:-}" "${LEAN_ELOG:-}" \
  "${VERCORS_ATTEMPT_VERDICTS:-}" <<'PY'
import json, sys, pathlib
(out, ls, ld, vs, vd, joint, audit, vlog, axf,
 hs, hd, hlog, lsec, vsec, lelog, vattempts) = sys.argv[1:17]
try:
    axioms = json.loads(pathlib.Path(axf).read_text() or "[]")
except Exception:
    axioms = []
record = {
    "lean": {"status": ls, "detail": ld, "axioms": axioms,
             "seconds": int(lsec) if lsec else None,
             "log_tail": (pathlib.Path(lelog).read_text()[-8000:]
                          if lelog and pathlib.Path(lelog).exists() and ls != "PASS"
                          else ""),
             "audit": json.load(open(audit)) if pathlib.Path(audit).exists() else None},
    "vercors": {"status": vs, "detail": vd,
                "seconds": int(vsec) if vsec else None,
                "attempt_verdicts": [a for a in vattempts.split(",") if a],
                "log_tail": pathlib.Path(vlog).read_text()[-8000:] if pathlib.Path(vlog).exists() else ""},
    "joint_pass": joint == "true",
}
if hs != "SKIPPED":
    record["helpers"] = {"status": hs, "detail": hd,
                         "log_tail": pathlib.Path(hlog).read_text()[-4000:]
                         if pathlib.Path(hlog).exists() else ""}
json.dump(record, open(out, "w"), indent=2)
PY

log "SUBMISSION lean=$LEAN_STATUS vercors=$VERCORS_STATUS joint=$JOINT"
exit 0
