# The CUDA Fragment: what the translator accepts, how it is modeled, and what it refuses

This is the reference for `python/clang_to_kernel.py` (clang AST -> kernel IR)
and `python/clang_to_velvet.py` (kernel IR -> Velvet `method`). It covers the
INPUT LANGUAGE; the machinery itself (pipeline stages, barrier phases, the
per-variable type solver, verification discipline, and the one open case) is
documented in `TRANSLATOR.md`. The fragment
is a deliberately bounded subset of CUDA C++: everything inside it translates
to a fully specified sequential model; everything outside it is refused with
a named reason, never silently dropped. "Accepted" below means the construct
EMITS and the emission ELABORATES in the kerneleq433 Lean project (both are
regression-gated; see Verification status at the end).

Pinned front end: clang 17 (`silkeh/clang:17` docker image), `-x cuda
--cuda-host-only -nocudainc -nocudalib -std=c++17`, forced include of
`python/shim-clang/cuda_shim.h`, `-idirafter` the shim directory,
`-ferror-limit=0`. The determinism claim is against this toolchain.

---

## 1. Compilation contract (what a verdict is ABOUT)

The translation models the SOURCE under a declared semantics:

* IEEE-754 binary32 for `float`, via Lean 4.33's core `Float32` bit-level
  model (`--ieee` mode, the default for all current work). Rounding is
  deterministic; equality against an operation-order-faithful spec is exact.
* NO floating-point contraction: `a*b+c` is multiply-then-add (two
  roundings). Real nvcc contracts to FMA by default; verdicts are about the
  unfused source (`NO_CONTRACTION` in the assumption register). `fmaf` used
  EXPLICITLY stays a single-rounding opaque symbol.
* Race-freedom is assumed, not checked (`RACE_FREE`): the sequential model
  is faithful only for kernels whose shared-memory phases are race-free.
* Atomics execute in ascending sequentialized thread order
  (`ATOMIC_SEQ_ORDER`); for float accumulation this pins one of many real
  interleavings -- the order axis stays a differential-testing obligation.
* Warp shuffles assume lockstep full-mask execution (`WARP_SHUFFLE_LOCKSTEP`).

The register lives in `vericodegen/config/assumptions.json`; wired contracts
carry the subset they use.

## 2. Types

| C type | Model | Notes |
|---|---|---|
| `float` | `Scalar := Float32` (core, bit-level) | the primary scalar |
| `double` | **modeled as `Scalar` (binary32)** | KNOWN LIMITATION: accepted for translation, but f64 kernels do NOT get a bit-fidelity claim until a Float64 model is wired; treat any double-typed kernel's verdict as fragment-admission only |
| `int`, `unsigned`, `long`, `long long`, `size_t`, `int32_t`, `int64_t` | `Nat` by default; `Int` where signedness is demanded | see Integer typing below |
| `bool`, `_Bool` | `Bool` / `Prop` via truthiness | C truthiness (`!= 0`) inserted in condition positions |
| `float2/3/4` | desugared to per-lane scalars `v__0..v__3` | no vector values exist in the model |
| `float4*` (and casts to it) | pointer over floats with lane-scaled subscripts | `p[i].y -> base[off + 4*i + 1]` |
| `half`, `__half`, bf16 | **refused** (`type`) | no half-precision model |
| structs/classes (other than the vector types) | **refused** (`type` / `struct field access`) | |

Integer typing. Locals default to `Nat`. A local is typed `Int` when the
signedness analysis demands it (subtraction-shaped initialisers, negative
sentinels); `Int`-typed values are wrapped `Int.toNat` in every array-index
position (negative truncates to 0 -- no worse than the C UB it replaces, and
kernels guard with their own bounds checks). C `int` division/modulo on
`Int` matches Lean's T-division (toward zero). `Nat` subtraction truncates
at zero, so size expressions that subtract are refused rather than
under-approximated. For kernels in the extended fragment (see 10), a
type-inference alignment pass mirrors Lean's metavariable solving: a static
Int closure (forward through initialisers, reverse through Int-annotated
contexts) feeds the index wrapper, and literal-anchored counters that would
drift to `Int` through mixed uses are pinned `: Nat`.

## 3. Literals and constants

Float literals are bit-pinned: the decimal in the source is parsed by clang
to its binary32 value and emitted as `Float32.ofBits 0x...` (or small
integer literals where exact). Negative constants render as negated
positive-bit constants. `INFINITY`, `CUDART_INF_F`, `NAN`, `M_PI`-family and
`FLT_*` come from the shim with fixed values; `__builtin_inff()` is the
0x7F800000 literal. `NULL`/`nullptr`/GNU `__null` are meaningful only in
pointer-parameter guards (see 7).

## 4. Expressions

* Arithmetic `+ - * /` on floats -> core `Float32` ops (exact model).
  On integers -> `Nat`/`Int` ops.
* `%` -> `%`.
* Comparisons `< <= > >= == !=`; float equality is IEEE (`NaN == NaN` false).
* `&& || !` with C truthiness; ternary `?:` -> `if then else`.
* Shifts: `x >> k` -> `x / 2^k`, `x << k` -> `x * 2^k` (extents are
  non-negative; solver-friendly).
* `&` ONLY in the power-of-two mask idiom `x & (2^k - 1)` -> `x % 2^k`; the
  mask may be a constant expression (folded). Any other `&` is refused.
* `^` -> `^^^` (used by butterfly shuffle lane arithmetic).
* Casts: implicit, C-style, `static_cast`, functional casts are transparent
  for value types; `reinterpret_cast`/C-style POINTER casts are meaningful
  only as vector-IO markers (section 6) or peeled when value-neutral.
  `IntegralToFloating` casts convert.
* Member access: only `.x/.y/.z/.w` on vector lanes and the CUDA builtin
  structs; anything else is `struct field access` (refused).

## 5. Math calls

Two-tier binding, fixed by table:

* IEEE-defined, fully modeled (bit-exact in the model):
  `sqrtf/sqrt -> Float32.sqrt`, `fabsf/fabs -> Float32.abs`,
  `fmaxf -> KIntrinsics.maxNum`, `fminf -> KIntrinsics.minNum` (IEEE-754
  maxNum/minNum semantics: quiet-NaN operand yields the other operand --
  faithful to CUDA's fmaxf/fminf, NOT to torch's NaN-propagating max).
* Opaque uninterpreted symbols shared with the spec side (same-symbol
  convention; accuracy is a device question):
  `expf, logf, tanhf, erff, rsqrtf, log1pf, expm1f, powf, fmaf,
  __expf, __logf` -> `KIntrinsics.<name>_spec`. `fmaf` stays a single
  opaque (single rounding), never lowered to mul+add.
* `__ldg(p)` is a plain LOAD through the pointer expression (read-only cache
  hint has no semantic content).
* Integer `max/min/fmax/fmin` fold to selection.
* Any other call: refused (`call (<name>)`) unless it is a user helper
  (section 8).

## 6. Vector IO (float4/float2/float3)

Accepted forms, all desugared to scalar lanes at the front end:

* `float4 v = *reinterpret_cast<const float4*>(P);` and reassignment
  `v = *reinterpret_cast<...>(P);` (struct assignment arrives as
  `operator=` and is handled).
* `*reinterpret_cast<float4*>(P) = v / make_float4(...) / vector-expr;`
* `((const float4*)X)[i]` (C-style cast subscripts), `p[i]` and `p[i].x`
  where `p` is a `float4*` local, `out4[i] = v`.
* `make_float2/3/4`, brace/value initialisation (`float4 v{};`), copy
  construction, `MaterializeTemporaryExpr` wrappers.
* Lane writes `v.x = e`, `v.x += e`, and compound assignment on whole
  vectors via user `operator+=` (inlined per lane).
* `P` may be: a pointer parameter, `ptr + e`, `&arr[i]...` (N-D), a pointer
  local, or casts thereof.

Alignment is a runtime property outside the model (no UB modeling): the
value semantics of a vector load equal the four scalar loads.

## 7. Pointers

The model has NO pointer values. Every pointer expression must resolve to
(base array, integer offset):

* Pointer-typed locals are eliminated by substitution: initialisers of the
  form `A`, `A + e`, `&A[i]...` (N-D chains, casts peeled), ternary or
  if/else selection between two such aliases, and CHAINED aliases across
  nested scopes (fixpoint). Loads/stores through the alias rewrite to the
  base; a selected (conditional) alias admits loads only.
* Soundness gates (each a named refusal): the alias has one definition
  shape; selector/offset expressions read no memory -- EXCEPT reads of
  arrays that are not stored anywhere between the definition and the last
  use (read-only-window rule, e.g. precomputed index tables); offset
  variables are not reassigned inside the definition..last-use window
  (loop-counter increments after the last use are fine); shadowing
  declarations poison offsets.
* WALKING pointers (`p += stride` in a loop) are eliminated via a running
  integer offset local when every reassignment has the shape `p = p + e`
  and `p` never escapes as a bare value.
* Pointer parameters compared against `NULL`/`nullptr` (optional-bias
  convolutions) become `has_<param> : Bool` method parameters; any other
  use of null is refused.
* Arrays of pointers, pointer-to-pointer, function pointers: refused.

## 8. User `__device__` helper functions

Helpers defined in the same file are INLINED (the fragment has no function
values). Registered helpers exclude `make_float*` and `__*` intrinsics.

* Tier A -- expression-bodied (single `return e;`): inlined as a pure
  expression anywhere, including nested positions. Argument expressions
  substitute directly (duplication is sound: expressions are effect-free).
* Tier B -- statement-bodied returning a value: inlined at declaration,
  assignment, and store positions via fresh parameter bindings + body +
  value-CPS of `return` (early returns absorb the continuation into both
  branches of their `if`; a `return` inside a loop is refused). Calls
  nested inside larger expressions are HOISTED to fresh temporaries first,
  as are value-used atomics.
* Tier C -- `void` helpers at statement position (tile loaders): pointer
  arguments bind through the standard pointer resolution (base + offset
  applied to every access of that parameter); scalar reference (`T&`)
  params rename to the caller's variable; vector params bind per lane
  (by value or by reference); value params that the body reassigns are
  renamed to fresh locals.
* Vector-RETURNING single-return helpers (e.g. `float4 operator+`) are
  inlined per lane.
* Guards: inline depth <= 6 (recursion refused), `return atomicAdd(p,v);`
  keeps the store and returns the pre-update value. Barriers inside helper
  bodies are not exercised by the corpus and should be treated as
  unsupported.

## 9. Statements and control flow

* Declarations (with the scoping rules of section 2/12), assignment,
  compound assignment (scalars, N-D array cells, vector lanes).
* `if`/`else` including empty-then with mutating else (emitted as the
  negated single-branch form).
* `for` loops with any of init/cond/step missing handled; the initialiser
  is emitted before the loop (C scoping); a second `for (int k ...)`
  re-declaring a name renames (`k_r2`) with scope-correct restoration.
* `continue`/`break`: structurally eliminated (continuation absorbed into
  branch arms; `break` becomes a fresh loop flag conjoined into the
  condition). A `return` is a THREAD EXIT: CPS'd over the whole body before
  barrier splitting; declarations shadowed by an exit branch are
  alpha-renamed rather than refused.
* `while`/`do-while`/`goto`: refused (`unbounded while loop`,
  `do-while loop`, `goto`). Loops must be `for`-shaped.
* `__syncthreads()`, `__syncwarp()`, `__barrier_sync()`: sequentialisation
  boundaries (see 11). Barriers under thread-divergent conditions are
  refused (`divergent barriers are UB`); block-uniform conditions carrying
  barriers are allowed (condition evaluated once per block).
* Atomics `atomicAdd/Sub/Exch/Min/Max` (float and int; `atomicCAS`
  declared for parsing but its do-while retry loops are out of fragment):
  sequentialised read-modify-write at the target cell. Targets `&A[i]`, a
  bare pointer (`== &p[0]`), or `p + e`. Value-used forms (`old =
  atomicAdd(...)`, `return atomicAdd(...)`) hoist the pre-update load.
* Warp shuffles: `__shfl_down_sync` and `__shfl_xor_sync`, FULL mask
  (`0xffffffff`) and default width 32 only. Rewritten to shared-memory
  round-trips at a lockstep point: `A[tid] = v; barrier; v = f(v, A[src])`
  with `src = tid + off` (down) or `warp_base + (lane ^ mask)` (xor);
  out-of-segment and ragged-tail sources fall back to the lane's own value.
  Stable thread-guards enclosing the shuffle are distributed across the
  inserted barrier; accepted guard shapes resolve (through pure
  tid-arithmetic aliases) to `threadIdx.x < K` (K <= 32) or
  `threadIdx.x >> 5 == 0` / `threadIdx.x / 32 == 0`. Loop conditions on
  the path must be thread-independent (a scope-aware override exempts the
  loop's own literal-anchored counters from same-name taint). Other
  shuffles (`up`, `sync`, ballots, partial masks, non-default widths):
  refused.
* Kernel launches from device code, dynamic parallelism, memory fences,
  printf-in-kernel, asserts with effects: refused (named `call`/statement
  reasons).

## 10. Arrays and shared memory

* Local fixed-size arrays, any rank: flattened row-major
  (`a[i][j][k] -> a[(i*D1 + j)*D2 + k]`); `float` elem -> `Array Scalar`,
  int elem -> `Array Int` (loads join the Int-index machinery). A local
  array declared INSIDE a loop is hoisted for cross-phase visibility and
  its in-loop declaration becomes a zero-fill reset (per-iteration
  freshness; the C local was uninitialised, the model zero-fills, corpus
  kernels fully overwrite before reading). Name collisions between a
  hoisted array and unrelated scalars are resolved by renaming the array's
  accesses.
* `__shared__` arrays (static size): one block-scope mutable array,
  hoisted to the top of the kernel body wherever declared (function-scope
  semantics); duplicate `__shared__` names refuse.
* `extern __shared__ float s[]`: the size is recovered from the documented
  launch (`<<<grid, block, BYTES>>>` in the launch comment): launcher-local
  definitions are inlined to a kernel-parameter expression, `dim3`
  components resolve positionally, integer casts are stripped, and a prose
  fallback line ("Shared memory size at launch: <expr>") is honoured.
  Sizes that subtract (Nat truncation) or do not reduce to kernel
  parameters refuse (`DYNSHARED_SIZE_PIN` assumption).
* Negative or non-reducible indexing is handled by the `Int.toNat`
  machinery (section 2).

## 11. Thread/launch model and sequentialisation

Builtins `threadIdx/blockIdx/blockDim/gridDim` (`.x/.y/.z`) are method
parameters (`blockDimX`, ...) or derived loop variables. The kernel body is
sequentialised:

* Block-scoped kernels (any `__shared__` or promoted state): an outer loop
  over blocks; within a block, the body splits at barriers into PHASES,
  each phase a loop over the block's threads (this is exactly the
  `__syncthreads` guarantee under race-freedom). Thread-locals that are
  live across a barrier are PROMOTED to per-thread arrays (`v_pt`,
  `Array Scalar/Int/Nat` indexed by the thread variable), discovered by a
  two-pass liveness analysis that extends itself to a fixpoint; local
  arrays crossing phases promote to per-thread slices (`arr_pt[t*SIZE+i]`).
* Elementwise kernels: a single loop over the launched thread space, with
  the canonical `blockIdx.x*blockDim.x + threadIdx.x` folded into the loop
  variable when it is the kernel's sole use of the builtins.
* Grid-stride loops, multi-dimensional grids/blocks (x/y/z), and
  distributed loops (barrier-carrying loops pushed inside the thread loop)
  are supported shapes.
* The documented launch configuration (a comment convention in the
  generated source) supplies pins: grid/block sizes, dynamic shared bytes,
  and argument shapes (`LAUNCH_PIN`).

## 12. Scoping and naming

C block scoping is reproduced under Lean's stricter shadowing rules:
re-declarations rename (`_r2`, ...) with restoration at scope exit;
declarations under distributed guards hoist (unguarded default + guarded
initialising assignment); uniform (param-only) declarations emit once at
block level. Kernels in the EXTENDED fragment (any vector IO, shuffles,
helper inlining, int local arrays -- plus kernels whose local arrays are
indexed through signed locals) additionally run a frontend scope-aware
uniquification so per-name analyses coincide with per-variable typing.
Everything else keeps historical byte-identical emissions -- this gate is
load-bearing for the regression protocol.

## 13. Parse robustness (front-end hygiene)

The shim provides: CUDA builtins and vector structs, dim3, launch-config
macros, the math declarations above, atomic declarations, minimal host-API
surface (`cudaError_t`, `cudaMalloc/Memcpy/...`, `printf`) so host harness
code parses, `math_constants.h`/`cuda_runtime.h`/`cuda_fp16.h`/... stub
headers (via `-idirafter`), and pre-defined include guards that defang the
container's libc/libstdc++ headers (pinned container = pinned guard names).
Generated banner comments containing inline `/*arg*/` annotations close the
comment early and eat declarations under error recovery; a comment-region-
only normalisation retry fixes this, adopted only when it strictly reduces
clang error counts.

## 14. Explicitly out of fragment (v1)

Named refusals, by design: warp intrinsics beyond the two shuffles
(ballot/any/all/match, `shfl_up`, partial masks, widths != 32), tensor-core
APIs (wmma/mma), half/bf16 precision, cooperative groups, textures and
surfaces, `atomicCAS` retry loops, dynamic parallelism, memory fences,
recursion and function pointers, `while`/`do-while`/`goto`, structs beyond
vector types, grid-level cooperative sync, unbounded/dynamic shared sizes
not reducible to parameters, device-side printf/assert effects, volatile
semantics, and any construct not listed above (the refusal message names
the AST node).

## 15. Verification status and regression protocol

Three ascending gates, all tracked:

1. EMIT -- the translator accepts and produces a Velvet method.
2. ELABORATE -- the emission type-checks in the Lean project with the spec
   hole open (`sorry` spec, `prove_correct` stripped). EMIT does not imply
   ELABORATE; both are swept.
3. PROVED -- a wired contract closes axiom-clean against a spec.

Regression assets (versioned): `vericodegen/emissions/level1_golden/` (100
L1 emissions, byte-diffed on every translator change),
`vericodegen/emissions/level2_probe/` (51 L2-probe emissions, elaboration-
swept to zero errors), `vericodegen/tools/reg.sh` and `tools/wf_sweep.sh`.
Current status: L1 100/100 emit + elaborate; L2 probe 51/51 emit +
elaborate; L3 MLP 2/2 + ViT 8/8 emit (10 wired ViT contracts proved).
The wired-and-proved corpus lives in `L3Lean/`, `FxDerived/`,
`FxPipeline/`, with specs in `KernelEq433/Spec/`.

## 16. Fragment closure wave (L2 zeroshot census)

Additions driven by the 147-suite L2 generation census (every item below has
a motivating kernel in `vericodegen/runs/`; regression: L1 goldens
byte-identical throughout).

* Double-named math: `sqrt/exp/log/tanh/erf/pow/log1p/expm1/fma/rsqrt` and
  double `fmax/fmin` are admitted and ALIASED to the f32 symbols
  (`sqrt -> Float32.sqrt`, `exp -> expf_spec`, ...). Models routinely compute
  norm statistics in double; the whole fragment models double at binary32,
  so these carry `DOUBLE_MATH_AS_F32` (register entry added with this wave).
* New intrinsics: `normcdff` (shared opaque `normcdff_spec` -- the exact-GELU
  building block), `__fdividef` (PER-FILE opaque: fast division is genuinely
  not the IEEE `/`), `__shfl_sync` (absolute-lane form; lockstep rewrite with
  `src = warp_base + (idx % 32)`).
* Vector layer: native `float4*`/`float2*` PARAMETERS; declared arrays with
  vector elements (`__shared__ float4 sw[N]` -> flat float array, lane-scaled
  subscripts); ext-vector arithmetic (`vec (+|-|*|/) vec` and scalar
  broadcast, per lane); vector ternaries with scalar conditions; PURE_MATH
  applied to vectors lane-wise (`fminf(fmaxf(v, lo), hi)` clamps);
  `__ldg(&vec[i])` as lane loads; warp shuffles OF vector values (lane-wise
  scalar shuffles); `float*` views of vector arrays
  (`reinterpret_cast<float*>(sw)`, unit-true).
* TYPE-DIRECTED pointer scaling: pointer `+` advances in the units of the
  + node's OWN pointer type, compositionally: `(cast4(out) + e1) + e2`
  scales both offsets by 4; `cast4(y + b) + i` scales only `i`. The previous
  cast-strip rule silently mis-scaled one probe emission (caught by golden
  re-baseline diff, fixed, emission re-baselined).
* Pointer locals: partial-rank row decay (`const float* wk = s_w[ci];` over
  an (R, C) shared array = `s_w + ci*C`), `(&A[e])[i]` base folding.
* Helper composition: nested helper calls hoist to temps before the outer
  call's parameters bind (`mishf(mishf(acc))`), including inside helper
  BODIES (`mish(v) = v * tanhf(softplus(v))` with stmt-bodied softplus) and
  in return values; expression-bodied helpers whose in-place inline fails
  fall back to hoisting (byte-safe: only previously-refused shapes).
* Statements: comma operator at statement position (multi-update for-steps),
  `(void)expr;` discard as no-op.
* Template-instantiated kernels: `SubstNonTypeTemplateParmExpr` unwraps to
  the substituted VALUE (clang has already instantiated; tile-size template
  args are literals by the time we see them).
* SOUNDNESS FIXES surfaced by this wave: (1) the shuffle rewrite's
  substitution matched only `shfl_down`, so `shfl_xor` nodes fell through to
  a `/- TODO expr -/ 0` placeholder -- three L2-probe emissions had silently
  WRONG models (adding 0 instead of the shuffled value). The earlier
  "51/51 elaborate" claim therefore over-counted sound models by 3; the
  fixed emissions are re-baselined. (2) That placeholder fallback is now a
  hard refusal: unknown IR renders as a named reject, never as a value.

## 17. Elaboration wave (post-closure)

Driven by the full-tree elaboration sweep (every emission must type-check,
not just emit); L1 goldens byte-identical throughout, except where noted as
reviewed golden updates.

* Atomic targets through pointer arithmetic (`atomicAdd(dst + c0, v)`,
  including via pointer locals) resolve through the shared pointer
  machinery.
* Warp shuffles in STORE statements and of ARRAY-CELL values
  (`mean[i] += __shfl_xor_sync(..., mean[i], off)`): the staged value is the
  loaded cell; the round-trip array is named after the base.
* `|` lowers to Nat `|||` (exact lor, like `^` -> `^^^`; bit-packing
  `(dd << 1) | hh` needs no disjointness side-condition).
* Helper reference params bind to ARRAY CELLS
  (`tap_range(..., ylo[k], yhi[k])` with `int& lo`): reads become loads,
  writes become stores at the call-time index.
* BLOCK-UNIFORM DECLS INSIDE DISTRIBUTED LOOPS
  (`const bool more = (t+1) < nsteps;` consumed by a later phase's guard)
  lift to the loop-body block level. Liftable = uniform init AND never
  reassigned in the body -- a per-thread accumulator with a uniform init
  (`float sum = 0;`) must NOT lift (it would merge every thread's partials;
  caught by golden byte-diff before landing).
* Type-inference alignment hardening: the deep-mix scan collects vars nested
  in compound operands of Int-typed sums (`(ci*128)*128 + <Int terms>`);
  scope-renamed (`_r2`) decls with statically-Nat inits get explicit `: Nat`
  pins (per-name analyses cannot be trusted across same-named siblings);
  the nat-pin formula protects subtraction-left vars specifically instead of
  excluding all param-anchored vars; the alignment-layer gate widens to any
  kernel where ANY array (param arrays included) is indexed through a
  signed-tainted expression. Per-thread promotion covers `bool` locals
  (`Array Bool`).

## 18. Legacy mode

`--fp32` (without `--ieee`) targets the vendored 4.24 `FP32.*` executable
model (`FP32.add/sub/mul/div`, `FP32.fabs`, comparison functions). It is
retained for the early corpus only; all current work uses `--ieee` core
`Float32`.
