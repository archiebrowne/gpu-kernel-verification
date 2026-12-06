# The CUDA-to-Lean Translator: Architecture and Specification

How `clang_to_kernel.py` + `clang_to_velvet.py` + `type_solver.py` turn an
LLM-generated CUDA kernel into a Velvet `method` whose Lean denotation is the
object of equivalence proofs. Companion documents:

- `CUDA-FRAGMENT.md` — the *input language*: every construct the translator
  accepts, how it is modeled, and the named refusals. This file covers the
  *machinery*; that file covers the *fragment*.
- `ARCHITECTURE.md` — the L1-campaign pipeline the translator feeds
  (spec wiring, invariant proofs, refutations, verdict taxonomy). Paths in it
  predate the 2026-08 restructure; the translator description that supersedes
  its §2.1 is this document.
- `../../vericodegen/README.md` — the S1–S5 harness with a worked example.

Status at head: **605** `.cu` inputs under `velvet433/kernels/`, **863**
emitted Lean modules under `velvet433/vericodegen/emissions/`, **862**
elaboration-clean (99.9%). The single failure is a named ticket, documented in
§10 below and in `vericodegen/reports/elaboration_status.txt`.

---

## 1. Contract and design principles

The translator's output is the **kernel-side artifact of a proof**: a Velvet
`method` whose loops, guards, literals, and coercion points reproduce the CUDA
kernel exactly, sequentialized under the launch model described in
`CUDA-FRAGMENT.md` §11. Three principles, each learned the hard way:

1. **Refusal over silence.** Anything outside the declared fragment raises
   `OutOfFragment` with the offending construct named. Silent partial
   translation is the failure mode that makes a verification pipeline
   worthless, so it is impossible by construction. The one time a fallback
   produced a placeholder (`/- TODO expr -/ 0` for an unmatched shuffle
   pattern), three emissions elaborated cleanly and were *wrong*; the
   fallback is now a hard refusal (§8).
2. **One authority per judgement.** Wherever two analyses could answer the
   same question (is this variable signed? is this expression uniform?), one
   of them eventually contradicted the other in the middle of a 863-file
   tree. The type solver (§6) exists because per-site heuristics
   demonstrably traded failures instead of removing them.
3. **Byte-determinism.** Same input, same bytes, every run. The emissions
   tree is the regression oracle (§9); determinism is what makes a whole-tree
   byte-diff meaningful.

## 2. Shape: two stages and a solver

```
kernel.cu
   │  docker silkeh/clang:17  -Xclang -ast-dump=json  (+ cuda_shim.h)
   ▼
clang_to_kernel.py   (~2000 loc)  FRONTEND: clang AST → kernel IR
   │  dict-shaped IR: params, body, extents, helper env
   ▼
clang_to_velvet.py   (~4300 loc)  EMITTER: IR → Velvet method text
   │  consults type_solver.py (~170 loc) for every variable's Lean type
   ▼
K.lean  (one module per __global__ kernel; multi-kernel files emit
         K__<kernelname>-suffixed siblings)
```

The frontend owns *what the kernel says* (parsing, desugaring, inlining,
naming); the emitter owns *what the Lean model means* (sequentialization,
barrier phases, per-thread state, types, rendering). The split point is a
deliberately boring IR (§3.3): plain dicts, no classes, printable with
`json.dumps` — every soundness incident so far was diagnosed by reading IR
dumps next to emitted Lean.

## 3. Stage 1: frontend (`clang_to_kernel.py`)

### 3.1 Parsing

`clang_ast()` runs clang 17 in docker with a shim header (`shim-clang/
cuda_shim.h`) that declares just enough CUDA surface to parse: builtins
(`threadIdx` et al. as typed structs), intrinsics (`__expf`, `__shfl_sync`,
`normcdff`, `__fdividef`, min/max overload sets), and vector types. Clang
gives breadth (it parsed 5/5 kernels VerCors rejected) and hands back the
*instantiated* AST, so template monomorphization is free
(`SubstNonTypeTemplateParmExpr` nodes unwrap to their concrete values).

Robustness guards in this stage (each from a real incident):

- The AST callee must literally appear in the source text — clang's "typo
  correction" once rewrote a misspelled `log1pf` into a *different* callee,
  which would have verified the wrong program.
- `own_decls()` filters to declarations from the input file, so shim/header
  declarations can never be mistaken for kernel code.
- Nested block comments are normalized before clang sees them.

### 3.2 Desugaring passes

In rough order inside `convert_kernel()` (clang_to_kernel.py:1800):

| Pass | What it does |
|---|---|
| helper collection | `__device__` functions indexed by name; three call tiers (CUDA-FRAGMENT.md §8): expression-inline for pure single-return helpers, statement-inline with return-CPS (`_ret_cps`) otherwise, including helper-calls-helper composition (`mishf(mishf(x))`) |
| reference params | `T&` helper parameters bind to caller *array cells* via a cell environment (`_cell_subst`); helper locals are renamed **before** ref-param substitution so a helper local shadowing a caller name cannot capture |
| `__device__` globals | module-scope device arrays become implicit parameters with extent `require`s (`_DEVICE_GLOBALS`) |
| pointer arithmetic | type-directed scaling (`_peel_ptr`): `float4*` arithmetic scales by 4 lanes; row-pointer decay (`float *row = &A[r*W]`) folds into flat indexing; `(&A[e])[i]` folds to `A[e+i]` |
| vector lanes | `float4` loads/stores decompose into 4 scalar lane ops (`_lane_load`, `_vec_rhs_lane`); vector-element shared arrays flatten |
| min/max | `::min`/`::max`/`fminf` overload sets fold into selection expressions with the operand types decided later by the solver |
| misc | comma statements split; `(void)` discards drop; `warpSize` → 32; `bias != 0` on pointers → `has_bias` flag parameters |
| **uniquification** | `_uniquify_locals` (clang_to_kernel.py:1849) α-renames every local so **one name = one variable** across the whole body. Universal (every kernel, not just the ones that "need" it) — this is the precondition that makes the type solver's total map sound |

### 3.3 The IR

Statements: `seq, decl, assign, store, arrdecl, ite, for, barrier, break,
continue, ret, skip`. Expressions: `var, lit_i, lit_f, lit_b, bin, un, sel,
load, pure` (opaque intrinsic call), `builtin` (thread/block index), `i2f`,
`shfl_down / shfl_xor / shfl_idx`, `nullptr`. Everything is a dict with an
`"s"` or `"e"` tag. Extents, helper environments, and device-global
requirements ride alongside in the kernel dict.

## 4. Stage 2: emitter (`clang_to_velvet.py`)

`_emit_method_once()` (clang_to_velvet.py:2663) applies, in order:

1. **Warp-shuffle rewrite** (`_rewrite_warp_shuffles`): shuffle expressions
   become reads of sibling per-thread state under the lockstep assumption
   (`WARP_SHUFFLE_LOCKSTEP` in the assumption register). Handles value
   positions in stores, vector lanes, and array-cell operands; anything else
   refuses (no fallback — see §8).
2. **Shared-decl hoist**: `__shared__` declarations lift to block scope.
3. **Pointer-alias resolution** (`_resolve_ptr_aliases`): local pointer
   variables into parameter arrays resolve to (array, offset) descriptors,
   including ternary-selected aliases.
4. **Loop-exit elimination** (`_elim_loop_exits`): `break`/`continue` become
   fresh boolean loop flags (structural CPS, before analysis, so the flags
   participate in typing like any local).
5. **Return elimination**: `return` = thread exit, CPS-transformed over the
   whole body *before* barrier splitting, so a guard-return ahead of barriers
   becomes an ite that carries the barriers. A `ret` inside a loop has a
   continuation crossing an iteration boundary: refused. Never dropped.
6. **Barrier-ite distribution** (`_split_barrier_ites`): `if (uniform) {...
   __syncthreads() ...}` splits so barriers sit at phase boundaries;
   thread-divergent barrier guards refuse (they are UB in CUDA itself).
7. **Analysis** (`analyse`): builtins used, canonical-gid detection,
   reassignment sets, scalar/int array classification, extern-shared layout.
8. **Traversal-mode selection** (§5).
9. **Type solve** (§6) over the uniquified body.
10. **Rendering** (`emit_s`/`emit_e`): Velvet `method` text with `requires`
    (extents, size equalities), per-thread promotion, distributed loops,
    invariant skeletons (`invariant True` holes for the prover), and the
    spec-wiring surface (`--spec-import`, `--spec-indexed`, `--spec-bind`,
    `--bound`) described in ARCHITECTURE.md §2.1.

## 5. Traversal models

Selected per kernel, strongest constraint wins:

- **Flat canonical loop**: pure elementwise kernels whose only thread
  dependence is the canonical `blockIdx.x*blockDim.x+threadIdx.x` — one loop
  over `gid`. Demoted if the canonical variable is *reassigned* (`idx /= OW`
  mutation would alias the loop counter) or if raw builtins appear beyond the
  folded declaration.
- **Nested block/thread loops**: kernels using `blockIdx.x`/`threadIdx.x`
  non-canonically but with no per-block state.
- **Block-scoped**: forced by barriers, shared or local arrays, or any
  `.y`/`.z` index use. The outer loop runs blocks; inner loops run threads;
  shared and promoted state live per block. This is not an optimization
  choice but a soundness one: the flat model once hoisted a `__shared__`
  buffer to method scope — one buffer for *all* blocks — and G4 (matvec)
  elaborated fine while writing the last row's sum everywhere.

## 6. Barrier phases and per-thread state

Inside block scope, `__syncthreads()` splits the body into **phases**; each
phase runs as its own loop over threads. State that crosses a phase boundary
cannot live in a per-iteration local, so:

- **Per-thread promotion**: a scalar local live across a barrier becomes an
  `Array` indexed by thread id (`x` → `x_pt : Array Int/Nat/Scalar/Bool`,
  element type from the solver). Loads/stores rewrite in place.
- **Distributed loops**: a `for` whose body contains barriers is split so the
  loop *header* (init, guard, step) evaluates per phase. Every variable the
  header mentions must be available at header scope, which forces:
- **Header hoisting**: block-uniform declarations that header expressions
  need are hoisted out of the phase body. The hoist follows transitive
  chains (`more → nIter → kLen`), computes the needed-set closure **globally
  per segment** (chains cross phase runs), and can hoist *statement slices*:
  a decl, uniform reassignments of it, and clamp-ites whose branches only
  reassign already-hoisted names. Eligibility is strict — no memory reads,
  no thread builtins, variables within the uniform-by-construction set —
  because each of these guards caught a real miscompile during development
  (a phase-local `numTiles`, a reassigned tile counter).

Warp shuffles ride on the same machinery: sibling lanes' promoted state is
read directly, under the lockstep assumption, with the warp base kept
`Nat`-typed via a solver tag (§6.1).

## 6.1 The type solver (`type_solver.py`)

One constraint pass assigns every variable exactly one Lean type:

```
Scalar  float32/float64 values (doubles model at binary32, CUDA-FRAGMENT §2)
Int     integers that can go negative
Nat     counters, extents, indexes
Bool    assigned boolexprs (render as Prop lets)
```

Precondition: uniquified body (§3.2). Two fixpoint rules — **forward** (a
variable takes its assigned expression's type; Scalar/Bool win over Int, Int
over Nat) and **backward** (a variable in subtraction position becomes Int
unless literal-anchored or tagged `natsafe`, the tag the shuffle rewrite puts
on machinery-synthesized warp-base subtractions like `tid - tid % 32`). The
solution is a *total map*: every decl and assign target is seeded, so the
emitter never falls back to a heuristic for an unseen name.

The emitter renders **from the solution alone**:

- every local decl annotated (`let mut k : Int := ...`), with `Int.ofNat`
  lifts when an Int variable is fed a Nat expression — the lift must be in
  the *term*, not just the annotation, because the expected type has to
  propagate into `HDiv`/`HMul` instance search;
- `Int.toNat (expr : Int)` at every Nat-required position (array index,
  `set!`, `Array.replicate`) whose expression solves Int — the ascription
  gives binop elaboration a concrete target under Loom's `method` binders,
  where bare coercion search fails;
- explicit coercions at mixed Nat/Int joins (`(Int.ofNat x) - y`), literals
  excluded (OfNat polymorphism handles them);
- ternaries with branches solving to different integer types get **both**
  branches pinned (`(if c then (a : Int) else (Int.ofNat b))`) so elaboration
  order cannot matter;
- per-thread promotion element types (`Array Int` vs `Array Nat`) come from
  the solver, which retired the legacy `signed_ints` analysis — the last
  case of two authorities answering one question.

History, for the record: before the solver, integer typing was per-site
heuristics accreted over the campaign. Three scoped repair experiments
(ofNat-wrapping stores, bitwise demotion, subtraction-side lifts) each fixed
their targets and broke bystanders — measured, then reverted. The solver
replaced ~6 heuristics, closed the entire 21-file deep-tiled conv/gemm
failure family in one arc, and left one file open (§10).

## 7. Numerics (summary; full treatment in CUDA-FRAGMENT.md)

Bit-exact literals (`Float32.ofBits` / exact decimals — G42's `-3.0e38` seed
stays distinct from `-FLT_MAX`); libm-class transcendentals as shared opaque
symbols in `KernelEq433/Intrinsics.lean` (same symbol both sides of a proof,
no float axioms); fast-math variants (`__expf`) as *deliberately distinct*
opaques so a fast-math kernel cannot silently prove equal to a libm spec;
`fmaxf`/`fminf` as defined IEEE `maxNum`/`minNum`; double-precision math
calls aliased to binary32 models under the declared `DOUBLE_MATH_AS_F32`
assumption.

## 8. Refusal policy

`OutOfFragment` names the construct and the reason. Current named refusals
(CUDA-FRAGMENT.md §14/§16): pointer-alignment probes (`((uintptr_t)(p+off)
& 15) == 0` — an opus fast-path idiom; the probe's result is not modelable
over flat arrays), thread-divergent barrier guards (UB in CUDA), `return`
inside a loop, do-while/goto, lambdas, kernel launches / dynamic parallelism,
half precision, partial warp masks, CAS loops, unmatched shuffle patterns.

The policy has teeth because of an incident: the shuffle rewrite once fell
back to `/- TODO expr -/ 0` for patterns it did not recognize. Three
level-2 emissions carried that zero, *elaborated cleanly*, and counted as
translated in a probe census ("51/51" was really 48 sound + 3 miscompiled).
Elaboration is a well-formedness check, not a soundness check; every unknown
construct is now a loud refusal, and the census was corrected.

## 9. Verification discipline

- **Tree-as-golden**: `vericodegen/emissions/` mirrors `kernels/` and is
  regenerated wholesale by `vericodegen/tools/emit_all.sh`. A translator
  change is legitimate exactly when the reviewed emissions diff lands in the
  same commit.
- **Byte-diff before meaning**: `tools/reg.sh` emits to a temp tree and
  byte-compares against the committed one. This is the *load-bearing* check —
  it catches valid-Lean-wrong-model regressions that elaboration cannot
  (§8's incident, a pointer mis-scale, and two lift bugs were caught
  exactly here).
- **Elaboration sweep**: each changed-or-failing file is checked with proofs
  stripped (`prove_correct`/`loom_solve` removed), memory-capped
  (`systemd-run MemoryMax=5G`), counting `error` lines (matching `error`
  not `error:` — Lean 4.33 emits `error(lean.code):` variants).
- **Cycle protocol** (used for every fix wave): emit-all → whole-tree diff →
  sweep(changed ∪ failing) → classify every delta as cured / regressed /
  unchanged against `reports/elaboration_status.txt` → commit translator +
  tree + status together. Zero-regression is the acceptance bar; three
  experiments that failed it were reverted rather than negotiated with.
- `reports/elaboration_status.txt` is the per-file ledger (863 files, header
  documents the current residual).

## 10. The remaining case (1 of 863)

`kernels/opus-5/level1/6_Matmul_with_large_K_dimension_/r0.cu`, split-K
kernel — emission `...r0__matmul_splitk_kernel.lean`, 1 error:
`Unknown identifier 'more'`.

The kernel's shape:

```c
// phase body, nested UNDER another conditional:
int kLen = k_chunk;
if (kBegin + kLen > K) kLen = K - kBegin;   // uniform clamp reassignment
int nIter = kLen / 8;
...
// distributed loop spanning barrier phases; header needs `more`:
for (...; more; ...) { ... bool more = (it + 1) < nIter; ... }
```

The distributed-loop header needs `more`, whose uniform chain
(`more → nIter → kLen`) the hoister follows — including the clamp-ite, which
the statement-slice hoist (§6) handles *at phase-body top level*. Here the
`kLen` slice sits **nested under another conditional** inside the phase.
Hoisting from under a guard requires **guarded statement-lift** semantics:

1. establish the enclosing guard is block-uniform (same
   uniform-by-construction discipline as the header hoist);
2. lift the slice with the guard conjoined onto each lifted statement
   (`if g then kLen := ...`), preserving "only assigned when the guard
   held";
3. keep initialization order: the lifted decl must still dominate every
   use, including the not-taken-guard path (decl lifts unconditionally,
   assignments lift guarded).

This is real transformation machinery with a correctness argument, in
benefit of exactly one file in the tree. Consistent with §1's history —
heuristic special-casing is how the 21-file family happened — it is
**ticketed, not patched**: the design above is the implementation plan if a
second kernel ever hits the pattern, and the file stays a counted failure in
`elaboration_status.txt` until then.

Honesty note on denominators: 863 counts *emissions*. Kernels refused by
policy (§8) never enter the tree; whole-fragment coverage is the census
number (~92% of level-2 suites full-emit at last census), while 862/863 is
elaboration health of what the translator does emit.

## 11. CLI surface

```
clang_to_velvet.py FILE.cu [--ieee] [--out FILE.lean]
                   [--spec-import MOD] [--spec-indexed "EXPR"] [--bound NAME]
                   [--spec-bind NAME=TERM] [--ast AST.json] ...
```

`--out` names a *file*; multi-kernel sources emit `__<kernel>`-suffixed
siblings next to it. `--ieee` selects bit-exact literal rendering (the
campaign default). Spec-wiring flags are documented in ARCHITECTURE.md §2.1
and exercised by `vericodegen/vcg/runner.py` (stage S3).

Regeneration: `vericodegen/tools/emit_all.sh <outdir>`; regression:
`vericodegen/tools/reg.sh`.
