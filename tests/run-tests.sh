#!/usr/bin/env bash
# run-tests.sh -- verify the campaign infrastructure end to end.
#
# Tests never invoke a model: the campaign test uses --mock-generator with
# committed fixtures. Tests that need a missing tool (clang-17/docker, lake,
# vercors, torch venv) are SKIPPED with a reason, so the suite degrades
# gracefully on a partial environment and is complete on a provisioned one
# (scripts/setup-environment.sh).
#
# Usage: tests/run-tests.sh [--quick]
#   --quick   skip the slow stages (Lean elaboration, VerCors, mock campaign)
set -u
TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$TESTS_DIR/../scripts/campaign-env.sh"
cd "$KV_REPO_ROOT"

QUICK=false
[ "${1:-}" = "--quick" ] && QUICK=true

PASS=0; FAIL=0; SKIP=0
ok()   { PASS=$((PASS+1)); echo "  PASS  $*"; }
bad()  { FAIL=$((FAIL+1)); echo "  FAIL  $*"; }
skip() { SKIP=$((SKIP+1)); echo "  SKIP  $*"; }

have_clang() { kv_have_clang; }
have_lake()  { [ -n "$KV_LAKE" ] && [ -x "$KV_LAKE" ]; }
have_verc()  { [ -n "$KV_VERCORS" ] && command -v "$KV_VERCORS" >/dev/null 2>&1; }
have_torch() { [ -x "$KV_PYTHON" ] && "$KV_PYTHON" -c "import torch" 2>/dev/null; }

# Test namespace: recreated from scratch each run (test artifacts only; real
# campaign namespaces are never touched).
TMODEL="selftest"; TEXP="t0"
rm -rf "logging/$TMODEL" "cuda-kernels/$TMODEL" \
       "KernelValidation/proving-environment/$TMODEL"
WORK="$KV_REPO_ROOT/.campaign/test-work"
rm -rf "$WORK"; mkdir -p "$WORK"

echo "== 1. script hygiene (bash -n, python compile, --help)"
for s in scripts/import-kernel-in-lean.sh scripts/validate-submission.sh \
         scripts/reset.sh scripts/setup-environment.sh scripts/campaign-env.sh \
         tests/mock-generator.sh; do
  if bash -n "$s" 2>"$WORK/synerr"; then ok "bash -n $s"; else bad "bash -n $s: $(cat "$WORK/synerr")"; fi
done
for p in scripts/run-campaign.py scripts/generate-spec-module.py \
         scripts/generate-plots.py scripts/analyze_kernelbench.py \
         scripts/fx_analyzer.py translator/clang_to_velvet.py \
         translator/clang_to_kernel.py translator/type_solver.py; do
  if python3 -m py_compile "$p" 2>"$WORK/synerr"; then ok "py_compile $p"; else bad "py_compile $p: $(cat "$WORK/synerr")"; fi
done
if python3 scripts/run-campaign.py --help >/dev/null 2>&1; then
  ok "run-campaign.py --help"; else bad "run-campaign.py --help"; fi

echo "== 2. fx IR extraction (torch venv)"
if have_torch; then
  # Writes into the real KernelBenchIR/ cache: later stages (spec module,
  # import gate, mock campaign) read from there, exactly as the controller does.
  if "$KV_PYTHON" scripts/analyze_kernelbench.py --levels 1 \
       --problem 19_ReLU --problem 1_Square_matrix_multiplication_ \
       --out KernelBenchIR >"$WORK/fxir.log" 2>&1 \
     && [ -f "KernelBenchIR/level1/19_ReLU.fxir.json" ]; then
    ok "analyze_kernelbench --problem 19_ReLU"
  else
    bad "analyze_kernelbench --problem 19_ReLU ($(tail -1 "$WORK/fxir.log"))"
  fi
else
  skip "fx IR extraction: no torch venv (run scripts/setup-environment.sh)"
fi

echo "== 3. spec-module generator (classification, no build)"
if [ -f KernelBenchIR/level1/19_ReLU.fxir.json ]; then
  if python3 scripts/generate-spec-module.py --level 1 --problem 19_ReLU \
       >"$WORK/spec.log" 2>&1 \
     && [ -f KernelValidationSpecs/Level1/S19_ReLU.json ]; then
    ok "generate-spec-module 19_ReLU (wireable)"
  else
    bad "generate-spec-module 19_ReLU: $(tail -1 "$WORK/spec.log")"
  fi
  # a matmul graph must be refused, not mis-wired
  if [ -f KernelBenchIR/level1/1_Square_matrix_multiplication_.fxir.json ]; then
    if python3 scripts/generate-spec-module.py --level 1 \
         --problem 1_Square_matrix_multiplication_ >"$WORK/spec2.log" 2>&1; then
      bad "generate-spec-module matmul: expected NOT_WIREABLE, got success"
    else
      grep -q "NOT_WIREABLE" "$WORK/spec2.log" \
        && ok "generate-spec-module matmul -> NOT_WIREABLE" \
        || bad "generate-spec-module matmul: wrong failure: $(tail -1 "$WORK/spec2.log")"
    fi
  fi
else
  skip "spec-module generator: KernelBenchIR/level1/19_ReLU.fxir.json missing"
fi

echo "== 4. import gate"
if $QUICK; then
  skip "import gate (--quick)"
elif ! have_clang; then
  skip "import gate: no clang-17 (KERNELEQ_CLANG) and no docker"
elif ! have_lake; then
  skip "import gate: no lake"
else
  # spec module must be built for the gate's wiring elaboration
  python3 scripts/generate-spec-module.py --level 1 --problem 19_ReLU --build \
    >"$WORK/specbuild.log" 2>&1 || bad "spec module build: $(tail -3 "$WORK/specbuild.log")"

  G="$WORK/gate-pass"
  if scripts/import-kernel-in-lean.sh --cu tests/fixtures/relu_pass.cu \
       --level 1 --problem 19_ReLU --round-lean "$G/round-1.lean" \
       --workdir "$G" >"$WORK/gate1.log" 2>&1; then
    tail -1 "$WORK/gate1.log" | grep -q "^IMPORT_OK$" \
      && ok "import gate: relu_pass.cu -> IMPORT_OK" \
      || bad "import gate: exit 0 but final line not IMPORT_OK"
  else
    bad "import gate: relu_pass.cu failed: $(tail -3 "$WORK/gate1.log")"
  fi

  G2="$WORK/gate-reject"
  if scripts/import-kernel-in-lean.sh --cu tests/fixtures/reject_outfragment.cu \
       --level 1 --problem 19_ReLU --round-lean "$G2/round-1.lean" \
       --workdir "$G2" >"$WORK/gate2.log" 2>&1; then
    bad "import gate: reject_outfragment.cu unexpectedly IMPORT_OK"
  else
    grep -q "IMPORT_FAILED TRANSLATE_REFUSED" "$WORK/gate2.log" \
      && ok "import gate: reject_outfragment.cu -> TRANSLATE_REFUSED" \
      || bad "import gate: wrong failure category: $(tail -1 "$WORK/gate2.log")"
  fi
fi

echo "== 5. validate-submission audits (no Lean needed)"
# Tampering with the frozen region must be detected before any tool runs.
AUD="$WORK/audit"; mkdir -p "$AUD"
cat > "$AUD/orig.lean" <<'EOF'
import Velvet.Std
method k (a : Array Float32) return (u : Unit)
    ensures a.size = aOld.size
    do
    return
prove_correct k by
  loom_solve
end K
#print axioms K.k_correct
EOF
sed 's/ensures a.size = aOld.size/ensures True/' "$AUD/orig.lean" > "$AUD/tampered.lean"
KV_VERCORS=/nonexistent-vercors scripts/validate-submission.sh --cu tests/fixtures/relu_pass.cu \
  --round-lean "$AUD/tampered.lean" --orig "$AUD/orig.lean" \
  --workdir "$AUD/w1" >"$WORK/aud1.log" 2>&1
if python3 -c "import json,sys; d=json.load(open('$AUD/w1/validate-submission.json')); sys.exit(0 if d['lean']['status']=='FAIL_FROZEN' else 1)"; then
  ok "validate-submission: frozen-region tamper -> FAIL_FROZEN"
else
  bad "validate-submission: tamper not detected: $(tail -1 "$WORK/aud1.log")"
fi
sed 's/  loom_solve/  sorry/' "$AUD/orig.lean" > "$AUD/forbidden.lean"
KV_VERCORS=/nonexistent-vercors scripts/validate-submission.sh --cu tests/fixtures/relu_pass.cu \
  --round-lean "$AUD/forbidden.lean" --orig "$AUD/orig.lean" \
  --workdir "$AUD/w2" >"$WORK/aud2.log" 2>&1
if python3 -c "import json,sys; d=json.load(open('$AUD/w2/validate-submission.json')); sys.exit(0 if d['lean']['status']=='FAIL_FORBIDDEN' else 1)"; then
  ok "validate-submission: sorry in proof region -> FAIL_FORBIDDEN"
else
  bad "validate-submission: forbidden token not detected"
fi
# an unavailable VerCors must be recorded as UNAVAILABLE (not a pass)
if python3 -c "import json,sys; d=json.load(open('$AUD/w1/validate-submission.json')); sys.exit(0 if d['vercors']['status']=='UNAVAILABLE' and not d['joint_pass'] else 1)"; then
  ok "validate-submission: missing vercors -> UNAVAILABLE, joint_pass=false"
else
  bad "validate-submission: unavailable vercors mishandled"
fi
# a helper library with forbidden constructs must be FAIL_HELPERS before Lean
cat > "$AUD/bad-helpers.lean" <<'EOF'
import Velvet.Std
import Lean
theorem cheat : False := sorry
EOF
KV_VERCORS=/nonexistent-vercors scripts/validate-submission.sh --cu tests/fixtures/relu_pass.cu \
  --round-lean "$AUD/orig.lean" --orig "$AUD/orig.lean" \
  --helpers "$AUD/bad-helpers.lean" \
  --workdir "$AUD/w3" >"$WORK/aud3.log" 2>&1
if python3 -c "import json,sys; d=json.load(open('$AUD/w3/validate-submission.json')); sys.exit(0 if d['lean']['status']=='FAIL_HELPERS' and d['helpers']['status']=='FAIL_AUDIT' else 1)"; then
  ok "validate-submission: bad helper library -> FAIL_HELPERS (FAIL_AUDIT)"
else
  bad "validate-submission: bad helper library not rejected: $(tail -1 "$WORK/aud3.log")"
fi

echo "== 6. VerCors verdicts"
if $QUICK; then
  skip "vercors (--quick)"
elif ! have_verc; then
  skip "vercors: binary not on PATH"
else
  V="$WORK/verc"; mkdir -p "$V"
  # round-lean deliberately fails the frozen-region audit so the Lean stage
  # short-circuits (FAIL_FROZEN, no elaboration) while VerCors still runs.
  scripts/validate-submission.sh \
    --cu tests/fixtures/vercors_fail.cu --round-lean "$AUD/tampered.lean" \
    --orig "$AUD/orig.lean" --workdir "$V/fail" >"$WORK/verc1.log" 2>&1 || true
  ST=$(python3 -c "import json;print(json.load(open('$V/fail/validate-submission.json'))['vercors']['status'])" 2>/dev/null || echo "?")
  case "$ST" in
    FAIL|CRASH) ok "vercors: vercors_fail.cu -> $ST (not a pass)";;
    *) bad "vercors: vercors_fail.cu -> $ST (expected FAIL/CRASH)";;
  esac
  # vercors_pass.cu (2-per-thread, \gtid*2-strided) is the STABLE pass case;
  # relu_pass.cu's 1-per-thread contract is decided intermittently by Z3 on
  # this binary (see the fixture headers), so it must not gate this test.
  timeout "$KV_VERCORS_TIMEOUT" "$KV_VERCORS" \
    "$KV_REPO_ROOT/tests/fixtures/vercors_pass.cu" </dev/null >"$V/pass.log" 2>&1
  if grep -q "Verification completed successfully." "$V/pass.log"; then
    ok "vercors: vercors_pass.cu -> verification success"
  else
    bad "vercors: vercors_pass.cu did not verify: $(grep -m1 ERROR "$V/pass.log" || tail -1 "$V/pass.log")"
  fi
fi

echo "== 7. mock campaign (2 problems worth of rounds on 19_ReLU)"
if $QUICK; then
  skip "mock campaign (--quick)"
elif ! have_clang || ! have_lake; then
  skip "mock campaign: needs clang-17/docker and lake"
else
  # round 1 out-of-fragment (round consumed, no valid attempt),
  # round 2 unsafe-annotation candidate (valid attempt, vercors fails),
  # round 3 good candidate (valid attempt; joint pass iff loom+vercors pass)
  if MOCK_SCHEDULE="reject_outfragment.cu,vercors_fail.cu,relu_pass.cu" \
     python3 scripts/run-campaign.py --model mock/selftest --model-tag "$TMODEL" \
       --experiment "$TEXP" --levels 1 --problems 19_ReLU --no-prover \
       --mock-generator tests/mock-generator.sh >"$WORK/campaign.log" 2>&1; then
    ok "run-campaign.py completed"
  else
    bad "run-campaign.py exited nonzero: $(tail -3 "$WORK/campaign.log")"
  fi
  PDIR="logging/$TMODEL/$TEXP/level-1/19_ReLU"
  python3 - "$PDIR" <<'PY' && ok "campaign invariants (counters, archives, ledger)" || bad "campaign invariants violated (see message above)"
import json, sys, pathlib
pdir = pathlib.Path(sys.argv[1])
def die(m): print(f"        invariant: {m}"); sys.exit(1)
rounds = sorted(pdir.glob("round-*/round.json"),
                key=lambda p: int(p.parent.name.split("-")[1]))
if not rounds: die("no round records")
recs = [json.loads(p.read_text()) for p in rounds]
if recs[0]["outcome"] != "IMPORT_FAILED": die(f"round 1: {recs[0]['outcome']} != IMPORT_FAILED")
if recs[0].get("valid_attempt"): die("round 1 consumed a valid attempt")
if len(recs) < 2: die("campaign stopped after round 1")
if not recs[1].get("valid_attempt"): die("round 2 not a valid attempt")
if recs[1]["outcome"] not in ("VERCORS_FAILED", "BOTH_FAILED", "LEAN_FAILED"):
    die(f"round 2 outcome {recs[1]['outcome']}")
for i, r in enumerate(recs, 1):
    cu = pathlib.Path(r["candidate_file"]) if r.get("candidate_file") else None
    if r["outcome"] != "GENERATION_FAILED" and (cu is None or not cu.exists()):
        die(f"round {i}: archived candidate missing")
    if not (pdir / f"round-{i}" / "feedback.md").exists():
        die(f"round {i}: feedback.md missing")
ledger = pathlib.Path("logging/ledger.jsonl")
if not ledger.exists(): die("ledger.jsonl missing")
rows = [json.loads(l) for l in ledger.read_text().splitlines() if l.strip()]
if not any(r.get("event") == "round" and r.get("model_tag") == "selftest" for r in rows):
    die("no selftest round rows in ledger")
if not (pdir / "problem.json").exists(): die("problem.json missing")
print("        campaign invariants hold:",
      [r["outcome"] for r in recs], json.loads((pdir/"problem.json").read_text())["status"])
PY
fi

echo "== 8. plots from the mock campaign"
if ! ls "logging/$TMODEL/$TEXP"/level-*/*/round-*/round.json >/dev/null 2>&1; then
  skip "plots: no mock-campaign round records (stage 7 skipped or failed)"
elif have_torch && "$KV_PYTHON" -c "import matplotlib" 2>/dev/null; then
  if "$KV_PYTHON" scripts/generate-plots.py --model-tag "$TMODEL" \
       --out "$WORK/figures" >"$WORK/plots.log" 2>&1 \
     && [ -f "$WORK/figures/pass_at_k.png" ] \
     && [ -f "$WORK/figures/summary.json" ]; then
    ok "generate-plots.py (4 figures + summary)"
  else
    bad "generate-plots.py: $(tail -2 "$WORK/plots.log")"
  fi
else
  skip "plots: venv lacks matplotlib"
fi

echo
echo "== results: $PASS passed, $FAIL failed, $SKIP skipped"
[ "$FAIL" -eq 0 ]
