# Porting Velvet + Loom from Lean 4.24 to 4.33 — status

**PORT COMPLETE — all targets.** Loom builds ALL FOUR libs (`Loom`,
`CaseStudiesBase`, `CaseStudies`, `Cashmere`; 3294 jobs), Velvet builds (3312 jobs),
and the acceptance project (`kerneleq433/`, 1158 jobs) re-proves the E2E ReLU kernel
(BOTH factorisations: mirror and torch-faithful-with-validity) and a non-associative
SumFold **over core `Float32`**, axiom-clean
(`propext, Classical.choice, Quot.sound` — strictly cleaner than the 4.24 originals,
which carried the KIntrinsics opaque axioms; core Float32's compare/add are fully
specified, so nothing extra is assumed).

## State

| stage | state |
|---|---|
| toolchains retargeted; mathlib v4.33.0 + lean-auto @ main | done |
| z3 4.15.4 / cvc5 1.3.1 targets | work (needs `unzip` on PATH) |
| **Loom** (all four libs incl. `Cashmere`/`CaseStudies`) | **builds green** |
| **Velvet** | **builds green** (all 24 example/demo files) |
| acceptance (`kerneleq433/`): smoke Nat, E2E ReLU mirror, E2E ReLU torch-faithful (+scalar bridge), SumFold — all @ `Float32` | **all proved, axiom-clean** |

Reproduce:
```
cd velvet433/loom   && lake exe cache get && lake build Loom
cd velvet433/velvet && lake build
cd velvet433/kerneleq433 && lake build     # prints the three axiom-clean certificates
```
(`unzip` must be on PATH for the solver downloads.)

## Breakage taxonomy — eight classes, all with landed fixes

**1. `CCPO` redesign (dominant).** `csup` went from a data field to
`Classical.choose (has_csup hc)`; it no longer computes, so `simp [csup, flat_csup]`,
`unfold fun_csup`, `split_ifs` all die, and `csup_lift`'s *statement* changes shape.
*Recipes:* core's bridges `flat_csup_eq` / `fun_csup_eq` applied through a retyping
`have` (direct `rw` fails: concrete instances arrive via `inferInstanceAs`);
antisymmetry for `bot`-characterisations; pointwise-`bot` lemmas for Pi-shaped CCPOs;
pass chain proofs explicitly (`Lean.Order.chain_apply hchain s`).

**2. Instance-projection reducibility.** 4.33 makes class-typed definitions
semireducible; `simp` no longer unfolds instance projections. The most *pervasive*
class. *Recipes:* name the reduction (`simp [Bind.bind]`, `pure_bind`,
`bind_pure_comp`); discharge by defeq (`rfl`, `exact not_false`); or — best —
expose the projection as a `@[simp]` lemma (`OfHd_μ`, `μ_res`, `Except.bind'_error/_ok`).

**3. The do-elaborator fork.** Loom vendors a 1831-line fork of core's `Lean.Elab.Do`
(name-preserving tuples, the source of Velvet's readable VC names). Core moved it to
`Lean/Elab/Do/Legacy.lean`, renamed `liftMethod`→`nestedAction`, drifted ~227 lines.
*Recipe (done, should be a script):* extract Loom's 16-hunk delta against core-4.24 and
re-apply onto core-4.33's `Legacy.lean`; drop the redeclared `elabNestedAction` stub.

**4. The new `dependsOnNoncomputable` check.** The 4.33 compiler rejects compiled
defs that *reference* noncomputable constants, where the old code generator silently
erased dead instance arguments. Three distinct manifestations:
- `invariantGadget [MAlgOrdered m l]` embedded the (noncomputable) wp-algebra
  instance in every compiled program with an invariant → **`@[macro_inline]` on the
  gadget** (expanded before the check; the elaborated term the WPGen machinery
  matches on is unaffected — verified by the full example suite).
- `noncomputable instance : CCPO (DivM α)` was a 4.24 leftover: 4.33's `CCPO` carries
  only the `has_csup : … → Exists …` Prop (csup derived via choice at use sites), so
  the instance is now computable → **drop the marker** (extracted programs and
  `#eval` work again).
- `Options.getString/getNat/getBool (defVal := …)` → `Options.get name defVal`.

**5. Match-splitter `Unit` binders (matcher WPGen).** 4.33 splitters give nullary
match alternatives a `Unit →` binder; Loom's matcher-WPGen construction injected
non-occurring binders via `⌜xty⌝ ⇨ ·`, which requires `xty : Prop` — `⌜Unit⌝` is
ill-typed, and the resulting exception was silently swallowed by `repeat'`, leaving
`WPGen (match …)` goals that broke every method containing `match` or recursion.
*Fix:* route non-Prop non-occurring binders through the `iInf` encoding (the proof
side follows the same `dependencies` booleans, so it stays in sync automatically).

**6. Stricter instance validity.** `inductive` used as a class target must be
`class inductive`; anonymous `(_ : C x)` instance binders must become `[C x]`.

**7. Scoped-notation collisions.** 4.33's `Std.Internal.Do.Order` adds a scoped `⊤`
colliding with Mathlib's; `le_top` ambiguous. *Recipe:* qualify (`Top.top`,
`_root_.le_top`).

**8. Solver/tactic drift in example proofs (not machinery).** `grind` closes a
different (mostly smaller) set of VCs than at 4.24; `bound` fails instead of leaving
residual goals; `simp at h` errors on no-progress; `Nat.lt_succ` normalises to `≤`;
`LE.le.not_lt`→`not_gt`; two `#guard_msgs` goldens changed. Fixed per-file: the
insertionSort swap/no-swap/ensures VCs are proved manually (4 copies), the
SubstringSearch maximality VCs (5), the SpMSpV matching-indices VC, IsSorted's iff,
TestLoopControl's break path; EncodeDecodeStr conversely became *fully* automatic.
One caution: SpMSpV once failed under full parallel build load (solver timeout) and
passed standalone and on rebuild — if it flakes, raise the SMT timeout.

## The `Cashmere` repair (was: known gap) — and a port-audit lesson

The Cashmere/`#derive_lifted_wp` breakage had THREE stacked causes, now all fixed:
1. **The original port had silently DROPPED `MAlgLiftTTrans`** (Defs.lean), the
   transitive `MAlgLiftT` chaining instance — without it no multi-layer stack can
   synthesize its lifted wp. Restored; its `μ_lift` proof re-done 4.33-style (the
   old `congr! 2` now produces a type-level goal; replaced with an explicit
   `funext`-rewrite of the inner lifting step through a `letI := inst'.cl`).
   A systematic **declaration-name audit** of every ported file against 4.24
   (`cuda/.lake/packages/{Loom,Velvet}`) confirms this was the ONLY dropped
   declaration in the entire port. Lesson recorded: always diff declaration
   inventories after a port, not just build status.
2. `#derive_lifted_wp`'s normalisation `simp only`s can be no-ops at 4.33 (an
   error) — made failure-tolerant with `try`.
3. 4.33's `simp` neither unfolds `@[instance_reducible]` instance definitions
   (even as explicit simp arguments!) nor instance projections, so the lifted-wp
   chains stalled at `MonadLift.monadLift (self := (<inst>).cl.lift)`. Fixed with
   pointwise projection lemmas tagged `@[loomLogicLiftSimp]` (Meta.lean) plus the
   missing chain links in the attribute list; `instMAlgLiftStateT` named explicitly.

## De-flaking

`loom.solver.smt.timeout` defaults to 1 second; SpMSpV_Example (the one observed
in-build flake) ran with 4 — under parallel build load cvc5 can exceed either, making
`loom_solve`'s residual goals nondeterministic. Raised to 30 in that file; the knob
is the first thing to reach for if any SMT-reliant proof flakes in CI.

## The torch-faithful ReLU at core Float32 (new)

`kerneleq433/` now carries BOTH 4.24 factorisations:
- `BridgeReLU.lean`: `relu_scalar_bridge (x) : x.isNaN = false →
  (if 0 < x then x else 0) = max x 0` — the 4.24 version needed ~200 lines of
  dyadic case analysis over `IEEE32Exec` plus the KIntrinsics opaques; at 4.33 it
  is ~45 lines of case analysis on `Float.Model.UnpackedFloat`'s four constructors,
  NO axioms beyond the standard three. Port notes: core's Bool comparisons
  elaborate to `decide` of the coerced model Prop (not symbolically reducible —
  bridge through `decide_eq_true_eq`); `Sign.negative` is the FIRST constructor;
  closed `UnpackedFloat` comparisons reduce by `rfl` even with symbolic mantissa.
- `SpecReLUTorch.lean`: spec := `max x 0` — core's `Max Float32 = maxOfLe` is
  left-leaning, so the LEFT argument's NaN PROPAGATES and `max (-0.0) 0 = +0.0`:
  exactly `torch.relu`'s IEEE-maximum-with-0 behaviour (checked by `decide` in the
  file); valid := `x.isNaN = false`, carrying the honest kernel/torch divergence.
- `E2EReLUTorch.lean`: the valid-conditioned E2E, closed by `loom_solve` with the
  bridge as a `@[grind]` conditional rewrite, exactly as at 4.24.

## The translator re-point and the 100-kernel sweep (done)

The CUDA→Velvet translator now lives at `kerneleq433/python/` (the `cuda/python/`
copy stays frozen as the 4.24 record) and emits against core `Float32`:
imports `KernelEq433.Intrinsics`, `abbrev Scalar := Float32`, non-integral literals
as BIT-EXACT `Float32.ofBits 0x…` (clang already rounded the decimal text to
binary32 — no Lean-side literal parser semantics enter at all), `sqrtf/fabsf` →
core `Float32.sqrt/abs`, `fmaxf/fminf` → `KIntrinsics.maxNum/minNum` (IEEE
754-2019 maximumNumber/minimumNumber, now DEFINED over core isNaN/lt/toBits and
`decide`-checked, instead of 4.24's opaque-backed vendored implementation), and
the transcendentals unchanged as shared uninterpreted `*_spec` opaques (core's
`Float32.exp` etc. are host-libm bindings; equating them with NVIDIA's device
implementations would be a bit-level falsehood — same argument as 4.24).

**Core `Float32` exposed two genuine 4.24 translator bugs**, both fixed:
1. CUDA `float` scalar parameters (slope, alpha, eps, …) were typed `Nat`; at 4.24
   this elaborated only because `IEEE32Exec` (a `UInt32` abbrev) admitted a silent
   `NatCast` coercion — reinterpreting the parameter as a bit pattern. They are now
   `Scalar`-typed, and the canonical loop bound / fabricated size-requires draw from
   the INTEGER scalars only (the old code could pick a float as the loop bound,
   "consistent" only via a fabricated `slope = x.size` requires).
2. CUDA's implicit `int → float` conversions (clang `IntegralToFloating` casts) were
   stripped at parse time and papered over by the same coercion accident. The cast
   is now preserved through the pipeline and emitted explicitly as `Float32.ofInt`
   (round-to-nearest binary32 — exactly the C/CUDA conversion semantics).

**Sweep: 100/100 well-formed** (`kerneleq433/sweep_report.json`, criterion per
`python/sweep.py`: the translated method must elaborate; errors at or after
`prove_correct` are expected where the reference spec is a `sorry` hole — "well-formed,
just unprovable", same meaning as the 4.24 claim). 100 problems, 125 kernels, 124
emitted — the one rejection is the same deliberate float-`atomicAdd` reject as 4.24.
98 files are `wf_unproved`; 2 (`G51_Argmax`, `G52_Argmin`) are fully `wf_proved`
(their outputs are `Array Int` index arrays, so the templated ensures is
size-preservation only, which `loom_solve` closes). Output is byte-deterministic
(verified under `PYTHONHASHSEED=0` vs `42`, and equal to the committed corpus).

## The fx side without TorchLean (phases 0-2, done)

**Phase 0 — invariant pipeline re-pointed** (`kerneleq433/python/invariant_pipeline.py`,
exemplars `KernelEq433/{SumFold,MaxReduce}.lean`, trusted contract patches under
`tasks/`): G47 row-sum re-proved through the full loop (LLM proposes invariants,
`lake env lean` judges) in ROUND 1, axioms `[propext, Classical.choice, Quot.sound]`
— cleaner than the 4.24 run, which carried the vendored-IEEE kernel axioms.
Artifacts: `experiments/invariants/G47_Sum_reduction_over_a_dimension/`.

**Phase 1 — kv.fxir.v1 without torch**: `python/fxir_extract.py` statically extracts
Archie's fxir format from the Level-1 problem files (ast-walk; benchmark shapes, fx
target names, `$node` refs — format-identical to `python/fx_analyzer.py` output,
plus an explicit `"provenance": "static-ast"` field). 99/100 extracted (33 fully
shape-propagated, 66 shape-partial pending per-op rules; the one unsupported is
92_cumsum_exclusive's multi-op cat/zeros). `python/trace_level1.py` regenerates the
same files canonically on a torch-enabled box (`"provenance": "traced"`); CI's job
is to diff the two — that diff IS the fidelity review of the static extractor.

**Phase 2 — fx-derived specs over core Float32** (`python/fxir_to_spec.py`): a
per-op TRUSTED table (authored from torch docs, never from kernels; each entry
carries tier, NaN policy, and a differential-test obligation) emits
`KernelEq433/Spec/S*.lean` and re-runs the CUDA translator with `--spec-import`,
turning the generated `ensures` into the real T1 theorem. Wired and PROVED,
axiom-clean (`FxDerived/`, `lake build FxDerived` prints the four certificates):
  * `19_ReLU` — torch-faithful `max x 0` under `valid` (NaN diverges: kernel +0.0),
    closed by the scalar bridge;
  * `32_HardTanh` — UNCONDITIONAL: kernel and torch agree on every input including
    NaN (both comparison chains pass it through); sequential-clamp-vs-nested-`if`
    closed by an emitted `@[grind]` bridge whose one non-trivial case is the closed
    comparison `-1 > 1`, false by `decide`;
  * `22_Tanh`, `21_Sigmoid` — same-symbol contract through the shared opaques
    (`tanhf_spec`/`expf_spec`): exact for every interpretation; the Real relation
    is Statement 2 and deliberately NOT asserted.

**Verdict policy (revised 2026-08-11, explicit decision): UNCONDITIONAL.** The
equivalence test quantifies over ALL Float32 values — validity hypotheses no
longer gate verdicts (they had excluded exactly the inputs where a kernel
diverges). The driver now classifies every wired problem as EQUIVALENT (theorem
proves, axiom-clean) / NOT_EQUIVALENT (proof fails AND the falsifier — `decide`
over canonical + 64 seeded-pseudorandom bit patterns against the extracted
per-element kernel form — produces a witness) / UNRESOLVED (proof fails, no
witness: prover limitation, not exoneration). Current verdicts
(`fxspec_report.json`):
  * `19_ReLU` — **NOT_EQUIVALENT, witness `0x7FC00000`**: the kernel maps NaN
    to +0.0, torch.relu propagates it. The failing artifact is kept as evidence
    in `FxDiverged/` (outside the green build target); the exact total
    behaviour and the divergence are theorems
    (`Bridge.relu_kernel_total`, `Bridge.relu_nan_divergence`). The
    `valid`-conditioned partial theorem remains available as documentation but
    never upgrades a verdict.
  * `32_HardTanh`, `22_Tanh`, `21_Sigmoid` — EQUIVALENT on all inputs
    (hardtanh: both sides pass NaN through; tanh/sigmoid: same-symbol opaques,
    so both sides agree on every input for every interpretation).

TorchLean verdict for Level 1, as executed: NOT needed. Single-op graphs make graph
semantics = op semantics; core Float32 is the shared scalar; the op table + shared
opaques + per-op bridges carry the contract. TorchLean remains relevant for Level ≥2
composition and as a later independent cross-check. Known next steps: fx-constant ↔
kernel-argument binding requires (leaky_relu's negative_slope), per-op shape rules
for the shape-partial 66, matmul-family specs + invariant-pipeline runs.

## Overnight grind (2026-08-11 -> 12): 14 fx verdicts, 4 excavations, 2 pipeline proofs

**Scoreboard** (`kerneleq433/scoreboard.{json,md}`, generator `python/scoreboard.py`;
100 rows): fx verdicts EQUIVALENT 10 / NOT_EQUIVALENT 1 / UNRESOLVED 3 /
no-spec-yet 86; plus mirror-contract proofs (invariant pipeline) for 47_Sum and
48_Mean, and executable divergence witnesses for 4 more problems.

EQUIVALENT (all-input, axiom-clean; `lake build FxDerived` prints the certificates):
5_Matrix_scalar_multiplication (binary spec, runtime scalar both sides),
20_LeakyReLU + 31_ELU (fx-constant `require`-binding via new `--spec-bind`),
21_Sigmoid, 22_Tanh (same-symbol opaques), 26_GELU (ATen erf-form, bit-exact
constants), 27_SELU (documented-formula form; LOUD expm1 difftest caveat),
28_HardSigmoid (emitted clamp bridge), 30_Softsign (expression-graph composed,
falsifier-decidable), 32_HardTanh.

NOT_EQUIVALENT: 19_ReLU (NaN witness 0x7FC00000, kernel-checked).

UNRESOLVED, each with a REAL diagnostic: 25_Swish (kernel uses fast-math `__expf`
-- deliberately distinct opaque, cannot prove against torch's exp, which is the
point); 29_Softplus (kernel has a THIRD branch x < -20 -> expf x that torch's
documented contract lacks); 88_MinGPTNewGelu (kernel reassociates the cubic:
((0.044715*v)*v)*v vs 0.044715*pow(x,3); float mul is not associative).

**Excavations** (dig_reductions.py: whole-kernel differential falsifier -- runs the
translated method via NonDetT.run/#eval! against doc-authored torch reference folds
on NaN/tie/signed-zero probe rows; evidence labeled executable, one rung below
kernel-checked): ALL FOUR reduction kernels diverge from torch on NaN --
49_Max/53_Min return the non-NaN extremum where torch propagates NaN;
51_Argmax/52_Argmin skip NaN (strict v>best) where torch treats it as maximal
(witness row [1.5, NaN, 2.5, 0.5]: argmax kernel 2 vs torch 1).

**Soundness bug excavated in the translator itself**: `log1pf`/`__expf` were
undeclared in the clang shim, so clang's error recovery TYPO-CORRECTED them to
`logf`/`expf` -- 25_Swish and 29_Softplus carried wrong bodies from 4.24 until
tonight. Fixed (declarations + distinct shared opaques + a guard rejecting any AST
callee not literally present in the kernel source). Also fixed: multi-kernel
problems previously emitted to ONE file (last wins, 24 kernels silently dropped);
per-kernel `__<name>` files now, 124-file corpus, 3 newly-exposed block-prelude
ordering FAILs filed (G35/G56/G69, bucket-D machinery).

**Pipeline**: 48_Mean proved in round 1 (foldSum + `Float32.ofInt` division tail;
contract hand-adapted from G47's -- fx-side contract GENERATION is the next
structural step). Matmul family checked and deferred honestly: 16/18 matmul
kernels are tiled shared-memory (bucket D, needs distributed-loop rungs + the
block-prelude fix).

## Overnight session 2 (2026-08-12): corpus health + window-op excavations

**Translator fixes**: block-prelude ordering (uniform decls now emit before the
prelude that references them) -- G35_GroupNorm and G56 conv recovered; corpus
123/124 well-formed. The one residual FAIL (G69 transposed-conv) is a distinct
defect: an Int-typed shared-weight index missing its `Int.toNat` wrapper in the
signed-index detector; filed. New `--spec-indexed` contract mode
(`out[i]! = (EXPR) i` in ensures + prefix invariant) -- the missing template for
conv/reduction contracts, shared with future fx-generated pipeline tasks.

**Window-op digs** (dig_windows.py, doc-authored references, executable evidence):
  * 41_MaxPool1D DIVERGES two ways: NaN-skip (`v > best`, the FIFTH kernel with
    this bug class) and fully-padded windows (kernel seeds -FLT_MAX where torch
    pads MaxPool with -inf: probe L=1,K=2,P=2 window entirely out of bounds).
  * 44_AvgPool1D AGREES on all probes incl. the signed-zero pad case
    (count_include_pad semantics match) -- evidence, not proof.

**Conv spec design settled, partially executed**: kernel dim-parameter naming is
heterogeneous across all 22 flat convs (N/batch, C_in/Cin/IC/in_channels, ...),
so wiring uses per-class ROLE SCHEMAS verified by value equations
(x.size = N*Cin*Lin, w.size = Cout*Cinpg*K, ...) -- emit only when verification
passes; same-valued role swaps are harmless because the emitted requires are
instance-true either way. Array params map by type+position (in, weights, bias,
mut out). Implementation of the conv1d/avgpool exemplars is the next session's
first item; the harness covers the class with executable evidence meanwhile.

## Session 2 finale: the window-op proof pattern lands (AvgPool1D, pipeline round 1)

`44_Average_Pooling_1D` is the first WINDOW-OP theorem and the template for the
conv/pool class: an fx-derived INDEXED contract
(`ensures out[i]! = (Spec.spec x C L Lout K S P) i`, emitted with the new
`--spec-indexed`, fabricated requires suppressed, `require total = out.size`
via `--spec-bind`), a mirror-order SKIP-FORM window fold over `Float32` with
Int bounds guards (the skip-vs-add-+0.0 gap and the fold-order gap documented
and owned by the difftest), and the LLM invariant pipeline in `--wired` mode
(no hand-authored tasks file -- the fx contract IS the contract). Round-1
proof, axioms `[propext, Classical.choice, Quot.sound]`; the one manual assist
was handing core's `Nat.div_add_mod` to `grind` in the spec module (the kernel
decomposes `gid` via div/mod, the spec recomposes -- an arithmetic contract
fact, not an invariant). Proved artifact integrated into `FxDerived/` (builds
with certificate); scoreboard verdict `EQUIVALENT (pipeline)`.

Next session: replicate across the 6 pools + 22 flat convs with the role-schema
emitter (design in the previous section), then the tiled matmuls.

## Proof-of-port artifacts

`velvet433/kerneleq433/` — self-contained acceptance project over
`require Velvet from "../velvet"`:
- `Smoke.lean`: Nat method through the full pipeline + `decide`-level core-Float32
  sanity (`1.5 + 1.5 = 3.0`, sNaN canonicalisation, sign of comparisons).
- `E2EReLU.lean`: the 19_ReLU translation, body verbatim from the 4.24
  auto-generated file, `Scalar := Float32`; `prove_correct … by loom_solve`.
- `BridgeReLU.lean` / `SpecReLUTorch.lean` / `E2EReLUTorch.lean`: the
  torch-faithful factorisation (see above).
- `SumFold.lean`: left-fold sum with genuinely non-associative `Float32` addition.

All FOUR `#print axioms` certificates: `[propext, Classical.choice, Quot.sound]`.

## What this unlocks

Core `Float32` is now usable as the shared scalar between the CUDA side (this stack)
and the PyTorch side (TorchLean, main repo, 4.31→4.32+): the composed T_sys statement
(kernel = spec_mirror = S_lib = fx graph) becomes statable as ONE theorem once the
main repo converges on ≥4.33. Next steps on the CUDA side: re-point `cuda/`'s
translator output at this stack, port `KernelEq/` (Intrinsics shrinks to just the
libm-class opaques — exp/log — since compare/add/mul/div/sqrt are core-specified),
and re-run the 100-problem well-formedness sweep.

## Session A/B milestone (2026-08-12): windows + convs proved, maxpool composed-refuted

Batch driver `window_wire.py` over `wire_win.json` / `wire_g82.json`:
- **G41 MaxPool1D**: mirror proved round 1 (121s). Then `Refutations41.lean` —
  4 kernel-checked `decide` theorems at the dig witnesses (`nan_mid`: strict
  `v > best` skips NaN vs torch NaN-propagation; `pad_full`: -FLT_MAX seed
  leaks on fully-padded windows vs torch -inf). Needed `maxRecDepth 8192`
  (window folds reduce deeper than the S49-class reduce folds). Separate file
  because each Spec/S* module declares `Spec.fold` — importing two into one
  refutation file collides. → **NOT_EQUIVALENT (composed)** #5.
- **G67 conv1d (grouped, dilated, optional bias)**: mirror proved round 1
  (254s). First TWO-nested-hole pipeline proof: foldK (taps, zero-pad skip)
  inside foldC (channels-in-group), bias folded into the SEED (`if has_bias ≠ 0
  then b[oc] else 0`), `--bound total` override (first-nat heuristic picked
  batch `N`). → EQUIVALENT (pipeline).
- **G82 depthwise conv2d**: round-1 batch FAILED (4 rounds, 1998s) for two spec
  bugs, both mine: (a) missed the kernel's unconditional trailing
  `acc := acc + b[c]!` — bias must be ADDED AFTER the fold, not seeded, to
  mirror float order; (b) my foldW nested two `Int.toNat`s where the kernel
  indexes `x[toNat ((x_base + ih*in_w) + iw)]` — ONE toNat over the whole Int
  sum. Rewrote foldW to carry the row base as `Int`; proved round 1 (195s).
  **Lesson (recipe class 9): the mirror spec must reproduce the kernel's exact
  index-expression SHAPE — same coercion points, same toNat placement — or
  grind stalls on Int/Nat bridging.** → EQUIVALENT (pipeline).
- Rebalance decisions: 2D/3D pools deferred (G45/G46 count_include_pad-style
  clamped divisors; G42 seeds -3.0e38 NOT -FLT_MAX — third seed nuance; G43
  triple holes). G89/G90 scans discovered to be block-scoped shared-memory
  barrier scans — bucket D, NOT simple serial folds; dropped from session C.

Scoreboard: 10 EQUIVALENT / 3 EQUIVALENT (pipeline) / 1 NOT_EQUIVALENT /
5 NOT_EQUIVALENT (composed) / 3 UNRESOLVED / 78 no-spec-yet.

## Flat-corpus grind (2026-08-12, session 2): 22 -> 47 verdicts

Structural survey (`python/survey_structure.py` -> `structure_report.json`)
classified all 76 unresolved problems; every FLAT kernel (no __shared__/
barriers, single kernel) was then specified and proved: 25 new mirror proofs
(12 direct-mode; pools 45/46; conv2d 50/55/63; conv3d 54/59/66 four-hole;
depthwise 83/84/85; convT 71/74/75/78/79 + convT3d 58/61/70/72/73/77) and
2 new composed refutations (42 MaxPool2D -3.0e38 seed + NaN-skip, 43
MaxPool3D). Scoreboard: 10/26/1/7/3/53. `lake build FxDerived` = 1238 jobs
green, all axiom-clean.

New recipe classes:
- 10: contract SCOPING for multi-output kernels (G43 `ind` = write-only
  ballast; translator wires Array-Int outs with the Scalar spec -- strip the
  extra ensures + grid invariant, prove `out` only).
- 11: Int-COUNTER loops (G45): folds structural on iteration count + omega
  helpers toNat_sub_succ/add_toNat_sub; loom_solve may need maxHeartbeats
  bump for long let-chains.
- 12: driver gates can reject CORRECT proofs -- G54's 4-deep composed
  invariants exceeded the 400-char clause limit and were never judged
  (raised to 2000); zero-hole files assert in the pipeline (direct-judge
  mode added to window_wire).
- 13: fold FACTORY for deep families (def+zero/succ from one step string;
  step expressions stay handwritten and reviewed against the kernel -- the
  S46 kh/kd param-threading slip was caught exactly there).
Scoreboard fixes: mirror status from wire_log.json (direct/re-judged proofs
were invisible); wit-before-use ordering.

Parked with diagnosis: 36 RMSNorm (scatter-write kernel: per-gid prefix
invariant false as wired -- needs generalized grid invariant emission).

## BLOCK-PHASE BREAKTHROUGH (2026-08-12, overnight): bucket D unlocked

G4 matvec (strided partials -> 8-level barrier tree -> thread-0 writeback)
hand-proved kernel = mirror, axiom-clean: the first bucket-D proof. Exemplar
installed as `KernelEq433/BlockReduce.lean` + added to the pipeline prompt
pool. G38 L1Norm (same skeleton + SCATTER writeback) proved second: LLM
round-1 generalized every inner-loop invariant from the exemplar; 4
phase-level holes hand-filled (response parser dropped them -- TODO below).

THE IDIOM (recipe class 14):
- per-thread state array (`buf`/`sdata`): size conjunct + prefix-written /
  suffix-initial split per phase loop;
- strided inner loops (k += 256): counter facts `t ≤ k ∧ k < K + 256 ∧
  (k - t) % 256 = 0` + a PACKAGED step lemma (pfold_step, proved by omega)
  rewriting fold((k+256-t)/256) = fold((k-t)/256) + elem k;
- halving loops (s /= 2): NO existentials -- finite disjunction
  s = 128 ∨ ... ∨ 1 ∨ 0 + a `lvl` lookup fn (all cases rfl) + tree fold
  structural on level; exit s = 0 identifies lvl 8 = fully reduced;
- scatter writeback: mod-class progress `(i - base) % 256 < gid2 →
  out[i] = spec i` (thread classes complete in sequence);
- `replicate_getElem!` bridge lemma (core lacks the ! version);
- set_option maxHeartbeats 12.8M-25.6M (wp unfolding of 5-loop bodies).

Scoreboard: 10/28/1/7/3/51. TODO filed: pipeline response parser dropped
phase-hole fills when the LLM emitted extra probe files (dev_full.lean,
grind_probe.lean artifacts in G38's experiment dir) -- harden the parser,
then batch the remaining reduce-shaped bucket-D kernels (23/24 softmax
phases, 34, 94/96/98/100 loss stage kernels, 37/39/40 norms).

## Grind phase 3 (overnight 2): reduce-shaped bucket D + softmax frontier

PROVED (all axiom-clean):
- G38 L1Norm RE-PROVED FULLY HANDS-FREE by the upgraded harness (round 2:
  25.6M heartbeats via options channel + 6 SELF-AUTHORED spec_lemmas via the
  new lemma channel). The affordance-gap thesis confirmed: same model, wider
  harness, zero human lines.
- G99 TripletMarginLoss: PAIRED-buffer block reduction (sp/sn lockstep trees,
  sqrt/relu writeback) -- pipeline round 1, 1218s. -> 49 verdicts.

TRANSLATOR SOUNDNESS BUG #3 (miscompile class): phase-split thread_loop wiped
ctx["rename"] per phase, so bodies of SECOND same-named distributed loops
referenced the stale outer variable (softmax's second `for (int s ...)`: tree
never fired, kernel normalized by thread-0's partial sum). Found by READING
G23 for spec authoring; CUDA source is correct; fix = keep enclosing-loop
renames (+ collision guard). Blast radius exactly G23/G95 (deterministic
regen diff); no proved artifact affected.

PARKED: G23 Softmax at 5/[~100] VCs unsolved, resumable artifact
FxPipeline/G23_Softmax.lean (13 hand-filled holes) + Spec/S23 (3 fold
families, root-collapse wrappers, detagged defs). The 5 goals are TRIVIAL
arithmetic (isolated `grind` closes instantly) in phases 6/7/8/11; eliminated:
maxHeartbeats (160M), loom.solver.grind.splits (120), E-match def-unfolding,
literal-8 tree explosion (rootM/rootS wrappers). Remaining suspicion: loom wp
hypothesis bundling around the per-thread `_pt` broadcast arrays across
phases (unnormalized `(Array.replicate blockDimX 0).size = 256` hypotheses in
exactly the failing phases). Next step is a minimal loom repro (one broadcast
phase, two conjuncts), i.e. a Velvet/loom-level investigation -- not more
invariant text. NOTE: model-side is NOT the blocker (3 pipeline rounds hit
7000s model timeouts on the 12-hole prompt; hand-fill hit the same 5 VCs).

Harness: window_wire spec header now imports KernelEq433.Intrinsics
(expf_spec-bearing specs); model_timeout rounds recorded not crashed.

## Fable-as-author experiment (2026-08-13): the pipeline judges its own model's CUDA

7 problems generated (fable_kernels/, fable_gen.py; KernelBench-style prompt,
no trap hints). All 7 translate after 1 feedback round (pointer-local refusal
-> compliant rewrites). Verdicts: 21 Sigmoid + 29 Softplus EQUIVALENT
(axiom-clean; 29 BETTER than corpus); 19 ReLU + 32 HardTanh NOT_EQUIVALENT
via decide (FableRefute19/32: fmaxf/fminf = maxNum/minNum DROP NaN; 32 is
WORSE than corpus's if-chain); 20 parked (needs Float32.mul_comm); 41/49
translated, mirrors pending (predicted NaN-skip negatives; 41's -inf seed
FIXES the corpus pad-leak). Recipe class 15: grid-stride elementwise loops
need mod-free own-cell invariants (symbolic stride defeats omega). Translator
additions: __builtin_inff literal, AttributedStmt unwrap. New lib module
GridStride.lean (directed idx recomposition; grind-under-Velvet regression
documented there). Headline: idiomatic CUDA (fmaxf clamps) is exactly the
NaN-divergent CUDA; correctness-by-style is a myth the stack now demonstrates
with certificates in both directions on the SAME model's output.

## Fable experiment completed (2026-08-13, session 2): loop mirrors + composed verdicts

G41w (Fable MaxPool1D, -inf seed) and G49w (Fable max-reduce, first-elem
seed) mirrors PROVED via grid-stride own-cell idiom (recipe 15) + k-1 fold;
G49 needed the LINEAR bound form `k - 1 ≤ reduce_size - 1` (max-form defeats
omega at the R=0 edge) and splits=100 (context-pressure class, same as
softmax phases -- standalone VC closes instantly). Composed refutations
FableRefute41/49 include AGREEMENT theorems: 41's fully-padded window = -inf
= torch (corpus leak FIXED by Fable's seed choice), 49's seed-position NaN
propagates in both. Final experiment tally: 2 EQUIVALENT / 4 NOT_EQUIVALENT /
1 parked (Float32.mul_comm gap). All axiom-clean.

## ProofWright Listing 7 (2026-08-13): system correctly rejects the
parenthesis error

Listing 7's kernel (x + fabsf(x)/2 -- C precedence bug, not (x+|x|)/2) run
through the stack: (1) deterministic translation PRESERVES the bug
bit-for-bit; (2) proof attempt vs the independent torch spec S19 FAILS =
rejection; (3) witness certified at the ordinary input x=1 (kernel 1.5 vs
relu 1, decide, axiom-clean). pw/, FableLean/GPW_relu_listing7.lean,
KernelEq433/PWRefute.lean.

## FloatLemmas + G20 unparked (2026-08-19): the lemma pool is theorem-extensible

Recipe class 16 — MODEL-LEVEL FLOAT LEMMAS: Lean 4.33's `Float32` is
logically `Float32.Model` (bits + NaN-canonicity), ops defined via
`Float.Model.UnpackedFloat` (extern = fast path only). Tier-1 facts fall to
case analysis on the 4 unpacked constructors: every case of `mul` is
symmetric up to Sign/Nat/Int commutativity (canonical NaNs kill the payload
asymmetry that makes hardware mul_comm subtle), and `compare`-based
order facts reduce to 6-way constructor bashes. `unpack`-inversion (which
bit patterns produce `.zero`) = extractLsb→toNat conversion + omega:
`zero_classify : unpack v = .zero s → v ∈ {0x00000000, 0x80000000}`.
New standing module KernelEq433/FloatLemmas.lean: `float32_mul_comm`,
`not_zero_lt_and_le_zero` (+ grind-safe `zero_lt_imp_not_le_zero` — the
ReLU empty-case lemma from the agnosticism note, now LOADED), `lt_imp_le_bool`,
`zero_unpack`, `zero_classify`. All [propext, Classical.choice, Quot.sound].

Payoff: BridgeLeaky.leaky_bridge (HardTanh-recipe plank: kernel `≥`-guard =
spec `>`-guard; zeros collapse via zero_classify + decide on ±0, NaN branch
via mul_comm) closes Fable G20 LeakyReLU → EQUIVALENT, axiom-clean. Fable
n=7 tally now 3 EQ / 4 NOT_EQ / 0 parked. Grind note: `@[grind =]` REJECTS
ite-headed LHS patterns ("non-forbidden application expected"); plain
`@[grind]` picks a guard-subterm pattern and works (same as hardtanh_bridge).

## Level 3 unlocked (2026-08-19): tiled GEMM proved, architecture composed

First KernelBench LEVEL 3 problem (1_MLP) end-to-end: Fable wrote ONE fused
linear(+ReLU) kernel — a tiled shared-memory GEMM (TILE=16, padded weight
tile) launched 3x — and the stack proved each launch = its mirror (specA
hidden / specB output, all Float32 values at the kernel's own documented
launch shapes) plus a pure composition theorem: the chained buffers compute
mlpSpec(x) end-to-end. All axiom-clean. Details: kerneleq433/level3/RESULTS-L3.md.
The tiled-GEMM class (level-1 problems 1-18, deferred) is now unlocked:
exact tiling kills the pad branches by omega, and the mirror is the plain
ascending-k dot fold.

Recipe class 17 — SYMBOLIC-vs-LITERAL DIVISOR ATOMS: grind's cutsat expands
div/mod only for literal divisors, and CC does NOT merge `gid / blockDimX`
with `gid / 16` across the `require blockDimX = 16` equation. Bodies use the
symbolic spelling (translator output); invariants want literal 16s. Three
preservation VCs (2 tile-load prefixes, 1 mac step) mix the spellings and
grind cannot close them (measured: sizes + planks + pre-substitution still
diverge into cutsat splits). Resolution = hand finishers after loom_solve:
subst the launch-pin requires, set!-read case split (getElem!_set!_self/_ne
+ omega), one shape-matched fold-step plank (dotFold_tile_step', emitting
the body's t*16+k index form). First hand-closed VCs of the campaign —
recorded in-file. Also measured: pair-form invariants (∀ a b, a<16 → b<16 →
arr[a*16+b]! = ...) E-match body reads where entry-form (∀ e with e/16 RHS)
cannot; and defs with literal fuel 16384 need @[irreducible] sealing or
unification whnf recurses 16384 deep (maxRecDepth + heartbeat blowups).

## Level 3 v2 (2026-08-19): torch-transcribed spec, NaN-correct kernel, proved

MLP redone per direction: spec = the PyTorch reference transcribed
(relu = max _ 0, S19 form; sum order remains the kernel's -- nothing to
transcribe against cuBLAS), generation prompt STATES the activation
requirement (NaN propagates, -0 -> +0, no fmaxf). Fable produced two tiled
kernels with the inlined idiom `(v > 0) ? v : ((v != v) ? v : 0)`; both
proved against specHidden/specOut, composition mlp_compose rebuilt, all
axiom-clean. v1 (fmaxf, mirror spec, certified NaN gap) lives at edc6cb4.

TRANSLATOR FIX (bug-faithfulness): C float ==/!= were rendered as Lean
logical =/≠ (under which v ≠ v is always FALSE -- the v2 kernel's NaN test
would have translated unfaithfully, NaN -> 0). clang_to_velvet.py now maps
==/!= on float-typed operands (new _expr_is_scalarf over the kernel's
declared types) to core Float32 Bool ==/!= (IEEE beq/bne). <,<=,>,>= were
already IEEE. Level-1 corpus unaffected (no float ==/!= in accepted
kernels).

FloatLemmas grew again (walkthrough-4 loop, second run):
bne_self_imp_not_le_zero, le_zero_of_not_gt_of_beq_self (model constructor
bash; compare-self on symbolic mantissa/exponent via Std.ReflCmp).
BridgeRelu.relu_bridge assembles them: kernel activation = max _ 0.
Epilogue note (v2 vs v1 recipe): when the epilogue MUTATES the per-thread
accumulator, the full-dot invariant must be stated for the unprocessed
SUFFIX of threads only.

TRANSLATOR GAP FIX (nullptr / continue / break / return; tag
pre-translator-gap-fix = df1d5b3 = the state before). Regression method:
golden byte-diff of every previously accepted fable emission; result 51/51
unaffected files byte-identical, 8 changed = exactly the return repairs.
 * nullptr guards -> `has_<p> : Bool` method parameter. `p != nullptr` on a
   pointer PARAMETER is launch configuration (optional conv bias); emit_e
   renders the comparison as the flag (negated for ==), emit_method pre-scans
   the body, appends the Bool params in declaration order, and refuses any
   other use of a null literal. Elaboration-checked: the flag appears in wp
   goals as a clean split hypothesis.
 * continue/break eliminated structurally in clang_to_velvet (_cps_exit /
   _elim_loop_exits, post-order): an exit-carrying ite absorbs the remaining
   statement stream into both branches (continuation duplication); break =
   fresh Bool flag + continue, `¬ flag` conjoined into the loop condition,
   step guarded. Capture guard: if an exit branch declares a name the
   absorbed continuation references, REFUSE (scoping would mis-bind).
 * return = thread exit, eliminated over the whole body BEFORE barrier
   splitting; uniform ret-guards ahead of barriers become gated phases via
   the existing _split_barrier_ites (which already refuses divergent gates).
   Fixed a live soundness bug: emit_s used to drop `ret` as a TODO comment in
   13 accepted emissions (9 fable + 4 corpus Generated/) -- programs that
   were not the kernel. emit_s fallthrough now RAISES on any unemitted kind.
 * fmaf added to the clang shim (already PURE_MATH/opaque; undeclared it
   became a RecoveryExpr and refused 15 convs). Kept uninterpreted: single
   rounding, never lowered to mul-then-add.
Census 41 -> 60 (feedback wave) -> 73 (this fix). Remaining: 20 ptr-locals
(conv channel-base pointers; next class), 3 dyn-shared, 1 shadow-capture ret
(37), 1 RecoveryExpr (94), 1 bitwise &, 1 atomic (principled refusal).
Corpus Generated/*.lean with dropped rets (G23/G24/G89/G91 + 3 more) are
checked-in artifacts of the OLD translator: re-emission now either repairs
or refuses them; they are all in the deferred/unproved set.

2026-08-21 -- hardware-profile prototype: CUDA-side DEFINED erf
 * profile/gelu_profile_erf.cu: GELU whose erf is inlined in the source
   (clamped odd polynomial, least-squares fit on [0,2.5], max err ~4.1e-2 --
   deliberately simple; the boundary mechanics are the point). Translator
   emits a fully DEFINED mirror: no opaque symbol on the kernel side.
 * KernelEq433/ProfileErf.lean: erffImpl (computes; 6 decide certificates:
   exact bits at 1.0, gelu at 1.0, both clamps, zero, NaN propagation),
   geluP (profile gelu), geluP_eq_geluT (bridge to SpecViT.geluT under the
   EXPLICIT pointwise premise erffImpl = erff_spec -- the structural
   same-symbol identification becomes a visible hypothesis; for a real
   device implementation the premise is dischargeable only by exhaustive
   2^32 device enumeration, never by proof).
 * L3Lean/GProfile_gelu.lean: k_gelu_perf at <<<4,256>>>, n=1024.
   k_gelu_perf_correct = kernel vs PROFILE spec, unconditional, loom_solve
   first attempt (elementwise recipe). ensures_torch = same cells vs torch
   geluT under the premise. All three axiom-clean
   [propext, Classical.choice, Quot.sound].
 * Reading of the setup: the .cu is a spec of a program family indexed by
   toolchain choices; erff in source is an unresolved name. A profile names
   one member by DEFINING the intrinsic; the default translation stays
   parametric via the shared opaque. Write-up: presentation deck
   kerneleq433-profile (main branch).

2026-08-21 -- fourth quadrant: torch side defined too (TorchPlatform.lean)
 * TorchPlat.erfT / geluTP: the torch-side PLATFORM model, transcribed
   implementation (here: coincides with the device one -- the scenario where
   torch's CUDA backend resolves erf to the same libdevice the custom kernel
   uses). geluP_eq_geluTP closes by `rfl`, no hypothesis. The kernel contract
   closes DIRECTLY against the torch-platform spec:
   L3Lean/GProfile_gelu_torchplat.lean (loom_solve, first attempt).
 * TorchPlat.erfT_alt / geluTP_alt: same algorithm, degree-5 coefficient one
   ulp away (0x3D7778FE -> 0x3D7778FF), standing for a different backend.
   Refuted at witness input bits 0x3E584351: outputs 0x3DFC3CCE vs
   0x3DFC3CD0 (decide). not_all_geluP_eq_geluTP_alt: no bridge exists.
 * The 2x2 is now fully instantiated: (opaque,opaque) same-symbol parametric
   theorem; (defined,opaque) visible premise, enumeration obligation;
   (defined,defined,equal) closes unconditionally; (defined,defined,differ)
   machine-checked refutation. Remaining named residue: pointwise-equal but
   structurally different implementations -- enumeration-only, by design.
 * All axiom-clean [propext, Classical.choice, Quot.sound].

2026-08-25 -- translator: full L1 fragment coverage (vericodegen precondition)
 * CUDA side, legacy 100-kernel corpus: 100/100 EMIT and 100/100 ELABORATE
   (wf sweep, prove_correct stripped, zero errors). New classes admitted:
   recursive ptr-alias resolution with last-use-bounded stability (conv
   kernels declare aliases inside loop nests), chained aliases via fixpoint
   var-rewriting, dim3/cast-aware dynamic shared-size reduction (+ prose
   launch-comment fallback), alpha-renaming instead of refusal for
   shadow-capture early exits, bitwise-and admitted only as the power-of-two
   mask idiom (x & (2^k-1) -> x % 2^k), bare-pointer atomics
   (ATOMIC_SEQ_ORDER), full-mask __shfl_down_sync via shared-memory
   round-trips at lockstep points with stable-guard distribution
   (WARP_SHUFFLE_LOCKSTEP; guards limited to warp-0 forms).
 * Repaired a latent emitter bug the sweep exposed: `if c then <empty> else
   <mutating>` (continue/ret-guard shapes) emitted `pure ()` against a
   state-passing branch and could not elaborate; 21 prior emissions were
   latently broken and are re-emitted in the negated single-branch form.
   __shared__ arrdecls now hoist to kernel top (function-scope in CUDA),
   fixing mutable-shadowing under distributed exit guards (33/34/35/99).
 * Python side, static fxir extraction across ALL KernelBench levels
   (vendored refs: L1 100, L2 100, L3 50, L4 20): L1 99/100 (33 ok + 66
   shape_partial), L2 22/100, L3 11/50, L4 0/20 -- the static extractor is
   L1-shaped; L2 gaps are const-env misses ('height'/'depth' ctor args),
   L3/L4 need the torch-traced path on a torch box. Reports committed under
   vericodegen/reports/.

2026-08-25 -- python-side coverage push + torchlean seam
 * fxir_extract.py extended for Level-2 idioms: tuple/multi-target const
   assigns (height, width = 256, 256; height = width = 256), nn.Parameter
   attrs -> fx get_attr nodes with shapes, torch.tensor(c, device=..) ->
   scalar const, .values/.indices -> getitem, forward-body shape unpacking
   (b,c,d,h,w = x.shape), Tensor.view/reshape with -1 inference, and module
   output-shape rules (Conv/ConvTranspose/Pool 1-3d, Linear, elementwise/norm
   classes). Extraction coverage: L1 99/100 (77 fully shaped), L2 100/100
   (63 fully shaped), L3 13/50, L4 0/20 (traced-path/torchlean items).
 * vericodegen/vcg/spec_provider.py: pluggable python-side translator
   interface (SpecBundle: lean module, ensures, assumption entries,
   provenance). fxir-static implemented; torchlean stub documents the
   integration contract for the collaborator. Ledger records spec.provider.

2026-08-25 -- L2 generation probe (translator-coverage, arm l2probe)
 * 12 stratified L2 problems x {fable-5, opus-5}, zero-shot P0 prompt, no
   fragment constraints; artifacts in vericodegen/runs/, report in
   vericodegen/reports/l2_probe.json.
 * Suite-level: fable-5 7/12 full-emit + 1 partial; opus-5 0/12 full-emit +
   4 partial (+1 empty transcript). Kernel-level refusal classes:
   float4/float2 vectorized IO 9, ptr-local edges (memory-reading offsets,
   reassignment) 5, user __device__ helper calls (gelu_exact,
   warp_reduce_max) 5, multi-dim __shared__ tile stores 4, lane ^ 1,
   unary & 1, CallExpr stmt 1.
 * Finding: the heavier model reaches for performance idioms outside the
   verified fragment (vector loads, warp butterflies, factored helpers) --
   the verified-vs-fast tension is now measured, not hypothesized.
   Translator roadmap by frequency: float4 lowering; pure device-helper
   inlining; multi-dim shared flattening; shfl_xor + xor-mask ops;
   incremental ptr reassignment via offset locals.

2026-08-25 -- fragment iteration to full L2-probe coverage (regression-locked)
 * Loop protocol per class: implement -> re-translate 24 probe suites ->
   L1 goldens byte-diff (100/100 identical every round) + L3 re-emit
   (MLP 2/2, ViT 8/8) -> next class. End state: EVERY generated kernel from
   both models translates -- fable-5 12/12 suites, opus-5 11/11 (12th is an
   empty transcript, a generation non-event).
 * New fragment classes: float4/float2 vector IO (decls, reassignment via
   struct operator=, member lanes, make_floatN, cast-pointer subscripts,
   vec-ptr locals with scaled lanes, lane-member compound assigns);
   N-D shared-tile flattening (generalized from the 2-D special case);
   user __device__ helper inlining (Tier A expression-bodied anywhere,
   Tier B statement-bodied at decl/assign/store via temps + value-CPS with
   early-return absorption, Tier C void helpers with pointer args bound
   through _peel_ptr, reference params via lane renaming, vector-returning
   operators per-lane); nested-call hoisting (statement-bodied helpers and
   value-used atomics extracted to temps); __shfl_xor_sync butterflies
   (snapshot round-trip, xor source lanes); xor/mask ops with const-folded
   mask operands; walking-pointer elimination (p += e -> running integer
   offset local); read-only-window relaxation for memory-reading alias
   offsets (no stores to the read arrays between def and last use);
   scope-aware loop-counter override in the shuffle taint gate; per-thread
   promotion turned into a fixpoint (pass-2 shortfall extends the set and
   re-emits, cap 4); atomic returns keep the side effect and yield the
   pre-update value.
 * Parse robustness: -idirafter shim stubs for cuda headers; libc/libstdc++
   defanged via pre-defined include guards in the force-included shim
   (pinned container = pinned guard names); make_floatN/atomicCAS/casting
   intrinsics declared; CUDART_* and M_* macro surface; -ferror-limit=0;
   comment-normalization retry for the generated banner /*arg*/ bug
   (comment-region-only rewrite, adopted only if it strictly reduces
   errors). ViT k_patchify recovery depends on it.
 * Elaboration status: the 51 L2 kernel emissions are in a wf sweep
   (results land in the ledger next); L1 wf 100/100 unchanged
   (byte-identical emissions).

2026-08-25 -- Level-2 CLOSED: 51/51 probe emissions elaborate, zero errors
 * Elaboration wave on the L2-probe corpus (17 failing -> 0), all fixes
   regression-locked against the L1 goldens (byte-identical; G40 LayerNorm
   re-baselined: it is shuffle-flagged, so the new frontend uniquification
   renames a colliding local -- wf-verified) and L3 (MLP 2/2, ViT 8/8).
 * Emitter/frontend classes closed: elem-aware local arrays (int index
   tables -> Array Int); hoisted-array re-declaration inside loops ->
   assign-reset (loop-fresh); hoist/scalar name collisions -> targeted
   array rename; __ldg = a LOAD through the pointer expr (the old
   passthrough leaked pointer values into arithmetic -- latent since ever);
   value-params assigned inside helpers now rename (mutation targets);
   ReturnStmt of an atomic keeps the side effect and returns the pre-update
   value; ExprWithCleanups unwrap; cast-pointer subscript lanes peel parens;
   distributed/uniform decls join the declared registry (nested re-decls
   rename instead of shadowing); nested emit_region inherits the enclosing
   declared set (sibling isolation via restore).
 * Type-inference alignment (the deep class): Lean solves literal-typed
   counters to Z through mixed uses (annotated-Int decl contexts drag their
   RHS vars). The emitter now runs, for new-fragment or signed-indexed
   kernels only (historical emissions byte-identical by construction):
   frontend scoped uniquification (per-name analyses = per-variable);
   a static-int closure (forward through decl RHS, reverse through signed
   targets minus firm-Nat-anchored vars, to a joint fixpoint) exported to
   the index-wrap machinery (Int.toNat insertion); and Nat pins for
   literal-anchored counters (param-derived anchors excluded via a
   uniform-seeded closure).
 * Scoreboard: fable-5 12/12 L2 suites full-emit + elaborate; opus-5 11/11
   generated suites full-emit + elaborate; 51/51 kernel emissions elaborate.
