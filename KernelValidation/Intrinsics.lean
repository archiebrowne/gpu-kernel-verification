/-
  SHARED CUDA math intrinsics over core Lean `Float32` (4.33 port of
  KernelEq/Intrinsics.lean).

  Two kinds of symbol live here:

  1. UNINTERPRETED transcendentals (`expf_spec`, ...). Same-symbol rule: an
     equality proved over an opaque symbol holds for EVERY interpretation, but
     only connects the two sides if kernel and spec name the SAME constant, so
     the shared module provides it. DELIBERATELY not mapped to core's
     `Float32.exp` etc.: those are `@[extern]` bindings to the HOST's libm,
     while NVIDIA's device implementations have their own documented ULP
     budgets, and IEEE 754 only *recommends* correct rounding for
     transcendentals (cl. 9.2). Mapping one to the other would assert a
     bit-level falsehood about the kernel. The honest relation to mathematics
     is Statement 2 (spec side): a ULP hypothesis against `Real.exp`, never an
     axiom. (Unchanged from 4.24.)

  2. DEFINED selection operations (`maxNum`, `minNum`). IEEE 754 fully
     specifies these, and at core `Float32` the ingredients (`isNaN`, `<`,
     `toBits`) are themselves fully specified in the kernel — so what had to be
     an opaque-backed vendored implementation at 4.24 (`IEEE32Exec.maxNum`) is
     now a 6-line DEFINITION, checkable by `decide`. Semantics: IEEE 754-2019
     `maximumNumber`/`minimumNumber` — quiet-NaN-dropping, zero ties resolve to
     `+0` for max and `-0` for min (TorchLean's `maximum`/`minimum`
     convention, kept for continuity). The 4.24 sNaN-quieting clauses are
     vacuous here: core `Float32.ofBits` canonicalises every NaN, so sNaN is
     unrepresentable.

  `sqrtf`/`fabsf` are NOT here: correctly-rounded sqrt is *required* by
  IEEE 754 (and CUDA's `sqrtf` complies), so the translator maps them to core
  `Float32.sqrt`/`Float32.abs` directly.
-/

namespace KIntrinsics

opaque expf_spec   : Float32 → Float32
opaque logf_spec   : Float32 → Float32
opaque tanhf_spec  : Float32 → Float32
opaque erff_spec   : Float32 → Float32

/-- CUDA `normcdff` (standard normal CDF; the exact-GELU building block).
    Same status as the other device transcendentals: opaque, shared symbol. -/
opaque normcdff_spec : Float32 → Float32

opaque rsqrtf_spec : Float32 → Float32
opaque log1pf_spec : Float32 → Float32
opaque expm1f_spec : Float32 → Float32
opaque powf_spec   : Float32 → Float32 → Float32

/- CUDA FAST-MATH intrinsics (`--use_fast_math`-independent `__`-forms). These are
DELIBERATELY DISTINCT symbols from `expf_spec`/`logf_spec`: NVIDIA documents them as
reduced-precision approximations, so identifying them with the libm-class symbols
would assert a falsehood. A kernel using `__expf` can only be proved equivalent to a
spec that names `__expf_spec` -- i.e., against fast-math semantics, never against
`torch.exp`'s. That asymmetry is a FEATURE: it surfaces fast-math usage as an
UNRESOLVED verdict with a diagnostic instead of a fake pass. -/
opaque __expf_spec : Float32 → Float32
opaque __logf_spec : Float32 → Float32

/-- IEEE 754-2019 `maximumNumber` (CUDA `fmaxf`): NaN-dropping max; zero tie
prefers `+0`. -/
def maxNum (a b : Float32) : Float32 :=
  if a.isNaN then b
  else if b.isNaN then a
  else if a < b then b
  else if b < a then a
  else if a.toBits == 0x80000000 then b else a

/-- IEEE 754-2019 `minimumNumber` (CUDA `fminf`): NaN-dropping min; zero tie
prefers `-0`. -/
def minNum (a b : Float32) : Float32 :=
  if a.isNaN then b
  else if b.isNaN then a
  else if a < b then a
  else if b < a then b
  else if a.toBits == 0 then b else a

-- Semantics spot-checks, decided by the kernel against core Float32:
example : maxNum (Float32.ofBits 0x7FC00000) 3.5 = 3.5 := by decide  -- NaN drops
example : maxNum 3.5 (Float32.ofBits 0x7FC00000) = 3.5 := by decide
example : (maxNum (Float32.ofBits 0x7FC00000) (Float32.ofBits 0x7FC00000)).isNaN = true := by decide
example : (maxNum (-0.0) 0.0).toBits = 0 := by decide                -- +0 wins
example : (maxNum 0.0 (-0.0)).toBits = 0 := by decide
example : (minNum (-0.0) 0.0).toBits = 0x80000000 := by decide      -- -0 wins
example : (minNum 0.0 (-0.0)).toBits = 0x80000000 := by decide
example : maxNum (-1.5) 2.5 = 2.5 := by decide
example : minNum (-1.5) 2.5 = -1.5 := by decide

end KIntrinsics
