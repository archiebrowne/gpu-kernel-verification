/-
  `Context Float32` — the scalar backend that lets imported PyTorch fx graphs
  be denoted at the kernel's actual dtype (CUDA `float` = IEEE binary32 = core
  `Float32`).

  ## What is mapped where

  TorchLean's `Context α` bundles arithmetic, ordering, and transcendentals.
  For `Float32` the arithmetic/ordering half is already fully specified in
  core Lean 4.33 (`Add/Sub/Mul/Div/Neg/LT/LE/BEq/Max/Min` plus decidable
  comparisons — all bit-level, `decide`-friendly), so this file only supplies
  the three dictionaries core does not have (`MathFunctions`, `Numbers`,
  `Coe Nat`) and assembles the `Context`.

  Transcendentals follow the shared-symbol doctrine of
  `KernelValidation/Intrinsics.lean`: a graph-side spec and a kernel-side
  contract only *connect* if both name the SAME constant, and mapping a spec
  transcendental to core's `Float32.exp` (an `@[extern]` binding to the
  HOST's libm) would assert a bit-level falsehood about the DEVICE's libm
  (NVIDIA documents per-function ULP budgets; IEEE 754 only recommends
  correct rounding for transcendentals). So:

  - `exp/log/tanh`  ↦ `KIntrinsics.expf_spec/logf_spec/tanhf_spec` (shared opaques);
  - `pow`           ↦ `KIntrinsics.powf_spec` (shared opaque). NOTE: core already
    has `Pow Float32 Float32 := ⟨Float32.pow⟩` (host libm) via `HomogeneousPow`,
    so `Context.toPow ≠` core's instance — a deliberate diamond. All TorchLean
    graph/spec code elaborates `^` through the `Context`, so graph denotations
    name `powf_spec`; concrete `x ^ y` written OUTSIDE a `[Context α]` binder
    still means host `Float32.pow`. (The fx importer currently never emits a
    pow op — integer powers unroll to `mul_elem` chains — so this is
    future-proofing, not a live seam.)
  - `sqrt/abs`      ↦ core `Float32.sqrt/Float32.abs`: correctly-rounded sqrt and
    abs are REQUIRED by IEEE 754 (and CUDA's `sqrtf`/`fabsf` comply), so core is
    the truth here, and `decide` works on them;
  - `cos/sin/sinh/cosh` and the transcendental *constants* (`pi`, `ln 10`,
    `ln 10000`) have no symbol in `KernelValidation/Intrinsics.lean` yet
    (no imported problem has needed them); they get NEW opaques below, in the
    same `KIntrinsics` namespace and under the same doctrine, rather than core
    host-libm bindings. In particular `pi`: any single `Float32` value for π
    is a rounding choice; a kernel bakes it in as some literal, and the honest
    connection is a per-kernel hypothesis naming `pi_spec`, not a baked-in
    equality to one literal.

  Exact decimal literals (`0.5`, `-1`, `0.1`, `1e-6`, ...) in `Numbers` are
  fine as literals: `OfScientific Float32` gives each a definite (correctly
  rounded) bit pattern — these are defined values, not transcendentals.

  ## Max/Min and NaN (the decision, spelled out)

  `Context` extends `Max α`/`Min α` and we deliberately KEEP core's instances

      `Max Float32 := maxOfLe`   (max a b = if a ≤ b then b else a)
      `Min Float32 := minOfLe`   (min a b = if a ≤ b then a else b)

  rather than overriding with `KIntrinsics.maxNum/minNum` (= IEEE-754
  maximumNumber/minimumNumber = CUDA `fmaxf`/`fminf`, which DROP NaN).
  Rationale:

  - TorchLean's relu is `Activation.Math.reluSpec x = Max.max x 0` — input on
    the LEFT. Under `maxOfLe`: `max NaN 0 = NaN` (since `NaN ≤ 0` is false,
    the left argument survives), which is exactly `torch.relu`'s NaN
    propagation; and `max (-0.0) 0.0 = +0.0` (`-0.0 ≤ 0.0` holds), matching
    the convention documented in the original hand-authored SpecReLUTorch.
    With `maxNum` instead, `relu NaN = 0` — NOT torch semantics.
  - So graph-level theorems about relu need NO validity hypothesis; the
    honest kernel/torch divergence (CUDA `fmaxf`-style kernels map NaN to 0)
    is carried on the KERNEL side as the `valid x := ¬x.isNaN` hypothesis of
    the generated contract, exactly as before.
  - Caveat to record: `maxOfLe` is left-leaning, so for the BINARY
    `torch.maximum(a, b)` op a NaN in the SECOND operand is dropped
    (`max a NaN = a`) whereas torch propagates it. Spec theorems about
    `maximum/minimum` graphs are therefore torch-faithful only on NaN-free
    second operands — carry that as a `valid` hypothesis when such a problem
    arrives. No single `Max` instance matches both `torch.relu` and
    two-sided `torch.maximum` NaN behavior; we optimize for the unary
    activations, which dominate KernelBench level 1.
-/
import NN.Spec.Core.Context
import KernelValidation.Intrinsics

/-! ## Additional opaque device transcendentals

Same status as the symbols in `KernelValidation/Intrinsics.lean`: opaque,
shared, deliberately NOT core's host-libm externs. They live here (not there)
only because no kernel problem has exercised them yet; if the kernel-side
generator starts emitting them, they are already the shared symbols. -/

namespace KIntrinsics

opaque cosf_spec  : Float32 → Float32
opaque sinf_spec  : Float32 → Float32
opaque sinhf_spec : Float32 → Float32
opaque coshf_spec : Float32 → Float32

/-- π as an uninterpreted `Float32` spec constant. Any concrete `Float32` for π
is a rounding choice a kernel may or may not share; a kernel proof relates its
baked-in literal to this symbol by hypothesis. -/
opaque pi_spec : Float32

/-- `ln 10` as an uninterpreted `Float32` spec constant (the `Numbers.lnTen`
field — natural log of 10, per the class documentation). -/
opaque ln10_spec : Float32

/-- `ln 10000` as an uninterpreted `Float32` spec constant (`Numbers.lnTenThousand`). -/
opaque ln10000_spec : Float32

end KIntrinsics

/-! ## The dictionaries -/

/-- Scalar transcendentals for `Float32`: shared `KIntrinsics` opaques for the
libm-class functions, core for the IEEE-required (`sqrt`, `abs`) operations. -/
instance (priority := high) : MathFunctions Float32 where
  exp  := KIntrinsics.expf_spec
  tanh := KIntrinsics.tanhf_spec
  cosh := KIntrinsics.coshf_spec
  sqrt := Float32.sqrt
  abs  := Float32.abs
  log  := KIntrinsics.logf_spec
  pi   := KIntrinsics.pi_spec
  cos  := KIntrinsics.cosf_spec
  sin  := KIntrinsics.sinf_spec
  sinh := KIntrinsics.sinhf_spec

/-- Constants for `Float32`: exact-by-rounding decimal literals, opaque
symbols for the transcendental constants. -/
instance (priority := high) : Numbers Float32 where
  negHalf := -0.5
  negOne := -1
  oneTenth := 0.1
  half := 0.5
  zero := 0
  one := 1
  two := 2
  three := 3
  four := 4
  five := 5
  ten := 10
  lnTen := KIntrinsics.ln10_spec
  lnTenThousand := KIntrinsics.ln10000_spec
  epsilon := 1e-6

/-- Coerce naturals into `Float32` (mirrors the `Float` instance in TorchLean). -/
instance : Coe Nat Float32 where
  coe := Float32.ofNat

/-- Full `Context` instance for core `Float32` (kernel-dtype backend).
All parents except `pow` come from core instances — see the header for why
`pow` is overridden and why `Max/Min` are NOT. -/
instance (priority := high) : Context Float32 where
  pow := KIntrinsics.powf_spec
  decidableGT := inferInstance

/-! Spot-checks of the NaN/signed-zero semantics documented above, decided by
the kernel (core `Float32` comparison/ordering is fully specified). -/

-- relu's `max x 0` propagates a LEFT NaN (torch.relu-faithful) …
example : (Max.max (Float32.ofBits 0x7FC00000) (0 : Float32)).isNaN = true := by decide
-- … sends `-0.0` to `+0.0` …
example : (Max.max (-0.0 : Float32) (0 : Float32)).toBits = 0 := by decide
-- … but the binary op DROPS a right NaN (the documented `torch.maximum` caveat):
example : Max.max (3.5 : Float32) (Float32.ofBits 0x7FC00000) = 3.5 := by decide
-- and differs from CUDA `fmaxf` (`KIntrinsics.maxNum`) exactly on left-NaN:
example : KIntrinsics.maxNum (Float32.ofBits 0x7FC00000) (0 : Float32) = 0 := by decide
