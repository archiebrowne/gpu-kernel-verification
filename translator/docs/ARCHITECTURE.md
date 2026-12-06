# KernelEq433: Machine-Checked Equivalence of LLM-Generated CUDA Kernels

Architecture report and verdict-taxonomy playbook. Corpus: KernelBench Level-1
(100 problems), each an LLM-generated CUDA kernel claiming to implement a
PyTorch op. Toolchain: Lean 4.33, Loom + Velvet, core `Float32` as the shared
scalar. Everything below runs without a GPU and without importing torch.

> Dated 2026-08-12 (L1 campaign era). Paths predate the repo restructure:
> `cuda/kernels` is now `velvet433/kernels/<model>/level<N>/`, `Generated/`
> emissions now live in `velvet433/vericodegen/emissions/`, and campaign
> artifacts in `velvet433/vericodegen/contracts/l1-campaign/`. §2.1's
> translator sketch is superseded by `TRANSLATOR.md` (current architecture,
> type solver, verification discipline, open cases); the verdict taxonomy
> (§3) and playbook (§4) remain current.

---

## 1. The claim being checked

For each problem we want a machine-checked answer to:

> Does the CUDA kernel compute the same `Float32` values as the PyTorch op it
> claims to implement — bit-for-bit, over ALL inputs (including NaN, infinities,
> and fully-padded windows)?

"All inputs" is policy, not convenience: verdicts are never gated on a `valid`
predicate that excludes the awkward floats. Divergences on NaN are real
divergences — several kernels in this corpus are accepted by test suites that
never probe them.

## 2. Architecture: four layers and a split

```
CUDA source (cuda/kernels/*.cu, frozen)
   │  clang AST (docker silkeh/clang:17)
   ▼
[1] TRANSLATION   python/clang_to_velvet.py → Generated/G*.lean   (124 files, 123 wf)
   │                 Velvet method, mut arrays, while/invariant skeletons
   ▼
[2] SPECIFICATION fxir/*.fxir.json (static extractor, 99/100)
   │                 + python/fxir_to_spec.py / window_wire.py
   │                 → KernelEq433/Spec/S*.lean  (mirror-order contracts)
   ▼
[3] PROOF         python/invariant_pipeline.py (LLM proposes invariants,
   │                 lake env lean judges, #print axioms audits)
   │                 → FxDerived/*.lean : kernel = mirror   (wp, partial corr.)
   ▼
[4] JUDGEMENT     mirror vs torch, decided at the SPEC level:
                     KernelEq433/Refutations*.lean (`decide`, kernel-checked)
                     python/dig_*.py (`#eval!` executable witnesses)
                     refutations.json + scoreboard.py → scoreboard.md
```

**The split that makes this tractable.** The pipeline only ever proves

    kernel = mirror

where *mirror* is the kernel's own order-fixed fold — the fold you get by
transcribing the kernel's loops exactly (same iteration order, same seed, same
guards, same coercion points). This statement is always true of a well-formed
kernel and needs only loop invariants, so it is automatable. Whether the mirror
matches *torch semantics* is a separate, spec-level question:

    mirror ?= torch

decided by `decide` theorems on concrete witnesses (refutation), by shared
opaque symbols (same-symbol equality for libm-class ops), or left to difftest.
Elementwise ops collapse the two sides (the mirror *is* the torch spec);
loops separate them, and that separation is exactly where the interesting
divergences live.

### 2.1 Translation layer

`clang_to_velvet.py` parses the CUDA via clang's AST and emits a Velvet
`method` per kernel. Key properties:

- **Bit-exact literals**: float constants become `Float32.ofBits` /
  full-precision decimal literals (`-3.402823466e+38f` survives as the exact
  seed the kernel uses — G42 seeds `-3.0e38`, a *different* constant, and the
  translation preserves that difference).
- **Intrinsics discipline** (`KernelEq433/Intrinsics.lean`): libm-class calls
  (`expf`, `logf`, `tanhf`, `erff`, …) become shared *opaque* constants — the
  same symbol on kernel and spec side, so same-symbol equality holds without
  axiomatizing float transcendentals. Fast-math variants (`__expf`, `__logf`)
  are *deliberately distinct* opaques: a kernel that uses `__expf` cannot be
  proved equal to a spec using `expf` — that gap is a finding (G25 Swish), not
  an inconvenience. `fmaxf`/`fminf` map to DEFINED `maxNum`/`minNum` (IEEE
  semantics are specified, so no opacity needed).
- **Soundness guards** learned from real bugs: the AST callee must literally
  appear in the source (a clang "typo correction" once rewrote `log1pf` into a
  different callee); multi-kernel files emit `__<kernelname>`-suffixed modules
  (last-wins overwrite once silently dropped 24 kernels).
- **Spec wiring flags**: `--spec-import`, `--spec-indexed "EXPR"` (emits
  `ensures out[i]! = EXPR i` and the matching loop invariant),
  `--spec-bind NAME=TERM` (emits `require NAME = TERM`; the LHS must be a
  *parameter* — `require` over a non-parameter silently auto-binds a fresh
  implicit and the hypothesis is useless), `--bound NAME` (overrides the
  first-nat-scalar loop-bound heuristic; G67's bound is `total`, not the batch
  size `N` the heuristic picked).

One kernel (G69) is a translator FAIL (filed): an `Int` shared-weight index
missing `toNat`. 123/124 well-formed, byte-deterministic across runs.

### 2.2 Specification layer

`fxir/` holds statically-extracted graphs of the *reference* PyTorch module
(`provenance: static-ast`; 99/100 extracted, problem 92 missing). An op table
maps graph nodes to Lean specs for the elementwise family; an
expression-graph walker handles composed elementwise bodies (swish, softsign,
newgelu). For loop ops (reductions, windows, convs) the specs are
*mirror-order folds* authored per structural family and emitted by
`window_wire.py`:

- Reduce family (S47/S48/S49/S51/S52/S53): serial fold, `fold_succ'` step
  equations in k−1 form when the kernel counts from 1.
- Window family (S41/S44): `fold` over the window with skip-form
  out-of-bounds guards, exact seed.
- Conv family (S67/S82): nested folds — inner taps with zero-pad *skip*
  (not add-0), outer channels; bias placed exactly where the kernel puts it
  (seed for G67's pre-loop `if has_bias`, trailing add for G82's
  unconditional post-loop `acc + b[c]`), since `Float32` addition is
  non-associative and placement is observable.

Each spec file lives in its own `Spec` namespace under
`KernelEq433/Spec/S<id>_<name>.lean` and carries a *tier note* documenting
what the mirror does and doesn't capture relative to torch.

### 2.3 Proof layer

`invariant_pipeline.py MODULE --wired FILE --rounds N`:

1. Takes the wired `Generated/` file (ensures + `require` binds in place, all
   `invariant True` holes open).
2. Prompts an LLM (subprocess `opencode run`) with the file, the spec module,
   and two exemplars (`SumFold.lean`, `MaxReduce.lean`) showing the invariant
   idiom: partial-progress equalities like `acc = Spec.fold … k` plus the
   bookkeeping conjuncts (`out.size` preservation, index ranges).
3. Judges with `lake env lean`; on failure, feeds errors back for the next
   round; on success, audits `#print axioms` — a proof only counts if the
   axiom set is exactly `[propext, Classical.choice, Quot.sound]`.
4. Logs every round to `experiments/invariants/<module>/` and the outcome to
   `wire_log.json`.

Proved files land in `FxDerived/`. Nested loops need one invariant per hole
(inner invariant references the outer fold's partial value — G67:
`acc = foldK … (foldC … c) … k`); the pipeline cleared two-nested-hole
kernels (G67, G82) in round 1 once the specs were faithful.

### 2.4 Judgement layer

- `dig_reductions.py` / `dig_windows.py`: `#eval!` probes of mirror vs
  doc-authored torch semantics on adversarial inputs (NaN placement, ties,
  fully-padded windows). Output: `dig_report.json` with raw value dumps.
  This is the *screening* rung — fast, executable, not kernel-checked.
- `KernelEq433/Refutations*.lean`: the same divergences as kernel-checked
  `decide` theorems, e.g. `Spec.fold w 0 1 3 ≠ torchMax w 3`. Mirror folds
  are structural recursions, so the kernel can reduce them; deep window folds
  need `set_option maxRecDepth 8192`. One file per spec module family —
  every S* module declares `Spec.fold`, and importing two into one file
  collides.
- `refutations.json` records witness + theorem name; `scoreboard.py` composes
  verdicts: FxPipeline wired + mirror proved → `EQUIVALENT (pipeline)`; plus a
  refutations entry → `NOT_EQUIVALENT (composed)`.

The DivM divergence monad (`partial_fixpoint`) does **not** kernel-reduce, so
raw translated kernels cannot be `decide`d — executable `#eval!` witnesses on
the kernel itself sit one rung below `decide` in trust. This is why
refutations are stated against the *mirror* (structural, reducible) after the
pipeline has proved kernel = mirror.

---

## 3. The verdict taxonomy in practice

Every problem gets exactly one row in `scoreboard.md`. Tiers, strongest first:

| Verdict | Evidence | Trust base |
|---|---|---|
| `EQUIVALENT` | Single wp proof `kernel = spec_torch`, axiom-clean | Lean kernel |
| `EQUIVALENT (pipeline)` | wp proof `kernel = mirror` (partial correctness) + tier note on mirror-vs-torch status | Lean kernel + spec-level argument |
| `NOT_EQUIVALENT` | Kernel-checked `decide` witness directly against the kernel-side artifact | Lean kernel |
| `NOT_EQUIVALENT (composed)` | wp proof `kernel = mirror` **and** `decide` proof `mirror ≠ torch` at a witness | Lean kernel, two theorems |
| divergence witness | `#eval!` disagreement (executable, not kernel-checked) | trusted evaluator |
| `UNRESOLVED` + diagnostic | Anything short of the above — **never exoneration** | — |
| no-spec-yet | Spec authorship hasn't reached this problem | — |

Current tallies (2026-08-12): 10 / 3 / 1 / 5 / — / 3 / 78.

### 3.1 `EQUIVALENT` — elementwise collapse

For elementwise kernels the mirror *is* the torch spec (no ordering freedom),
so one proof settles everything. Example: G19 ReLU against the
torch-faithful spec (`BridgeReLU`, `relu_kernel_total`). The NaN behaviour is
part of the spec (`relu_nan_divergence` documents where a naive spec would
differ), and libm-class ops ride on same-symbol opaques.

### 3.2 `EQUIVALENT (pipeline)` — mirror proved, torch gap argued

G44 AvgPool1D, G67 conv1d, G82 depthwise. The wp proof nails the kernel to
its mirror fold. What remains vs torch is (a) fold *order* (torch reduces in
its own order; float + is non-associative) and (b) *skip-vs-add-0* on padding
(adding 0.0 is not the identity when the operand is -0.0 or NaN). Those gaps
are Statement-2 material: same-symbol structure where possible, difftest
otherwise. The tier note in the spec file says precisely which gaps remain.
This verdict is honest about being weaker than `EQUIVALENT`.

### 3.3 `NOT_EQUIVALENT` (direct)

A `decide` witness against the kernel-side artifact itself, no composition
needed. Rare — requires the artifact to kernel-reduce.

### 3.4 `NOT_EQUIVALENT (composed)` — the workhorse negative

Five so far: max (G49), min (G53), argmax (G51), argmin (G52), maxpool1d
(G41). Recipe:

1. Pipeline proves `kernel = mirror` (the mirror faithfully reproduces the
   kernel's `v > best` update, its seed, its guards).
2. `Refutations*.lean` proves `mirror ≠ torch` by `decide` at a concrete
   witness, plus a values theorem pinning *what* each side returns
   (e.g. `Spec.spec xn … = 1.5 ∧ (torchPool xn …).isNaN = true`).

The five all trace to two root causes, both invisible to happy-path testing:
- **NaN-skip**: strict `v > best` / `v < best` updates never fire on NaN, so
  the kernel silently drops NaNs that torch propagates (max/min/pool) or
  ranks first (argmax/argmin: torch treats NaN as maximal AND minimal —
  first-NaN-wins in both).
- **Seed leak**: `-FLT_MAX` seeds escape when a pool window is fully padding
  (torch: `-inf`). G42 seeds `-3.0e38` — a third constant, so even the
  "kernels all use -FLT_MAX" generalisation is false in this corpus.

`torch*` reference folds in the refutation files are doc-authored (from
PyTorch documentation semantics), clearly marked as such. The residual trust
leg — validating doc-authored semantics against a live torch — is the
difftest run (external dependency, torch box).

### 3.5 Divergence witness (`#eval!`) — one rung down

Used when the kernel-side can't `decide` (DivM doesn't kernel-reduce) or as
cheap screening before spec work (dig reports). `dig_report.json` holds the
raw dumps; the scoreboard shows these only when nothing stronger exists.

### 3.6 `UNRESOLVED` — with diagnosis, never acquittal

A failed proof attempt is *evidence of nothing*. The row records what was
tried and the best current hypothesis (e.g. G88 MinGPTNewGelu: cubic
reassociation means the mirror ≠ doc spec; the kernel may still equal its own
mirror — pipeline not yet run). UNRESOLVED rows are the queue, not a verdict.

### 3.7 The frontier inside "no-spec-yet"

78 problems. Structurally bucketed: flat conv2d/3d (session-B shapes, now
unlocked by the G67/G82 recipe), 2D/3D pools (clamped `count_include_pad`
divisors — intricate but same machinery), block-barrier kernels (G89/G90
scans, tiled matmuls: need block-phase invariants — bucket D), multi-kernel
compositions (softmax, norms, losses: need a composition layer gluing
per-kernel triples), and the hard tail (einsum, SDPA, Triplet).

---

## 4. Agent playbook

What an agent (human or LLM) does in each scenario, distilled from the
episodes that actually happened.

### 4.1 Wiring a new problem

1. Read the generated kernel body (`Generated/G*.lean`) — *the whole body*,
   including everything after the loops. G82's unconditional `acc + b[c]!`
   after the loop nest is exactly the line a lazy read misses, and it cost a
   4-round pipeline failure.
2. Identify the structural family (reduce / window / conv / scan / block).
   Reuse the family's spec template; check three things against the kernel:
   - **Seed**: exact literal (`-FLT_MAX` vs `-3.0e38` vs `0`), and whether
     bias/init is seeded before the loop or added after.
   - **Guards**: skip-form vs add-0; strict vs non-strict comparison.
   - **Index expressions**: reproduce the kernel's *exact shape*, including
     where `Int.toNat` sits. `x[toNat ((base + ih*W) + iw)]` is ONE toNat
     over the whole Int sum; a spec that nests two toNats is semantically
     equal but grind stalls on the Int/Nat bridging (G82, recipe class 9).
3. Bind sizes via *parameters only* (`--spec-bind total=out.size`); check the
   signature — if the required equation isn't expressible over parameters,
   restructure the spec, don't `require` a fresh name.
4. Check the loop-bound heuristic (`--bound total` when the first nat scalar
   isn't the bound).
5. Run the pipeline. Round-1 success is the norm when the spec is faithful
   (121–254s for these families); repeated failure means the SPEC is wrong,
   not the prover — go back to step 1.

### 4.2 Reading a pipeline failure

Order of suspicion, from observed base rates:
1. Spec/kernel mismatch (missing term, wrong seed placement, index shape) —
   the dominant cause. Diagnostic: the LLM's invariants keep inserting
   something your spec lacks (G82's rounds kept adding `b` — the kernel had
   bias, the spec didn't).
2. Loop-counting form: loops from 1 need k−1-form step equations
   (`fold_succ'` proved by `cases k` + `Nat.add_sub_cancel`).
3. Missing grind attributes: `Nat.div_add_mod`, `MProd.mk.injEq` for
   div/mod decode chains and pair-state loops.
4. Auto-bound `require` (silently useless hypothesis).
Only after these: consider the prover genuinely stuck (bucket-D shapes).

### 4.3 Establishing a negative

1. Screen with a dig script (`#eval!` probes: NaN in every position, ties,
   fully-padded windows, ±0.0). Free and fast; write witnesses to
   `dig_report.json`.
2. Prove the mirror (pipeline) if not already proved.
3. Port the dig witness to a `decide` theorem against the *mirror spec* in a
   fresh `Refutations<id>.lean` (namespace collision: every S* module
   declares `Spec.fold`). Expect `maxRecDepth` bumps for deep folds. State
   both the `≠` theorem and a values theorem (pins the actual outputs; far
   more informative in review).
4. Audit axioms, register in `refutations.json`, regenerate the scoreboard.

### 4.4 When the spec side is the suspect

TorchLean's op specs are an *oracle, not an authority* (its `softplusSpec`
lacks torch's threshold branch). Doc-authored `torch*` folds in refutation
files are labelled as such. Any mirror-vs-torch claim that hinges on a
subtle torch behaviour goes on the difftest list for validation on a live
torch box. Never silently upgrade doc-authored semantics to ground truth.

### 4.5 When translation itself is in doubt

File it, don't patch around it (G69's missing `toNat` is a filed translator
FAIL, its row stays failed until the translator is fixed and the sweep
re-run). Translator changes require re-running the deterministic sweep —
byte-identical regeneration is the regression test.

### 4.6 Scope discipline

Kernels that need block-phase reasoning (shared-memory barrier scans,
tiled matmuls) are *recognised and deferred*, not half-attempted: check for
`__shared__` arrays and barrier-split per-thread state (`*_pt` arrays in the
translation) before writing any spec. G89 looked like "cumsum, easy serial
fold" until the body showed a Hillis–Steele block scan.

---

## 5. Known gaps (open trust legs)

1. **Glued end-to-end theorem**: `kernel = mirror` is a partial-correctness
   triple; composing it with `mirror ≠ torch` into ONE
   `∃ input, kernel(input) ≠ torch(input)` theorem needs the
   total-correctness extraction (`VelvetM.extract_spec` is TotalCorrectness;
   the translator emits partial). The two theorems are individually
   kernel-checked; the glue is documented, not mechanised.
2. **Doc-authored torch semantics**: no live-torch difftest has validated the
   op table or the `torch*` reference folds yet (external torch box).
3. **fxir 92** missing; **G69** translator FAIL; hard tail (einsum, SDPA,
   Triplet) unspecced.
4. **Composition layer** for multi-kernel problems (softmax/norms/losses):
   per-kernel triples exist or are reachable; the sequential-glue lemma
   (output array of kernel 1 = input of kernel 2) is designed but not built.

## 6. Reproduction

```
# translate + sweep            python/run_compile.py, python/sweep.py
# wire + prove a family        python/window_wire.py wire_<family>.json
# single problem, more rounds  python/invariant_pipeline.py G<id>_<name> --wired <file> --rounds N
# refute                       add Refutations<id>.lean; lake env lean it; update refutations.json
# regenerate the deliverable   python/scoreboard.py   → scoreboard.md
```

All proofs audit to `[propext, Classical.choice, Quot.sound]`. Anything with
`sorryAx` in its certificate does not count, anywhere, for any tier.
