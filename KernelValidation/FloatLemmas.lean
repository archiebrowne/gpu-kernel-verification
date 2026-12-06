/-
  Tier-1 Float32 facts, proved by case analysis on the 4.33 core float model
  (`Init.Data.Float.Model.*`). No float axioms; every proof bottoms out in
  `Sign`/`Nat`/`Int` commutativity or an empty pattern-match case.

  Ported from the validated velvet433 campaign module
  (velvet433/kerneleq433/KernelEq433/FloatLemmas.lean on origin/main) so the
  GENERATED per-problem spec modules (scripts/generate-spec-module.py) can
  cite these facts from their `@[grind]` kernel-bridge lemmas.

  Why these exist: grind's theory data for Float32 is a kernel-gated lemma
  pool. Two true facts were measured missing this campaign:
    - `mul_comm`   : parked Fable G20 (LeakyReLU writes `x * alpha`, spec
                     writes `alpha * x`);
    - order consistency `0 < x -> ¬(x <= 0)` : left the ReLU case tree stuck
                     on the EMPTY branch `0 < x ∧ x <= 0` (documented in
                     docs/agnosticism-note.pdf, "stuck-on-empty" table).
  Both are provable because Lean 4.33's `Float32` is logically its model:
  `Float32.mul` unfolds to `pack (UnpackedFloat.mul binary32 ...)`, whose
  every case is symmetric; model NaNs are canonical, so the usual IEEE
  NaN-payload asymmetry of `mul` does not exist at this type.

  Tagging discipline:
    - the commutation is exported UNTAGGED (`Float32.mul_comm` shape is
      permutative; wire it by `rw`/explicit cite at the use site);
    - the order fact is exported as a grind-safe implication
      (`zero_lt_imp_not_le_zero`), which cannot loop.
-/
import Velvet.Std

namespace FloatLemmas

open Float.Model (UnpackedFloat Format)
open Float.Model.UnpackedFloat (Sign)

/-- Sign multiplication is commutative. -/
theorem sign_mul_comm (a b : Sign) : a * b = b * a := by
  cases a <;> cases b <;> rfl

/-- The model's unpacked multiplication is commutative: every case of the
    definition is symmetric up to `Sign`/`Nat`/`Int` commutativity. -/
theorem unpacked_mul_comm (spec : Format) (a b : UnpackedFloat) :
    UnpackedFloat.mul spec a b = UnpackedFloat.mul spec b a := by
  cases a <;> cases b <;>
    simp [UnpackedFloat.mul, sign_mul_comm, Nat.mul_comm, Int.add_comm]

/-- `Float32.Model` multiplication is commutative. -/
theorem model_mul_comm (a b : Float32.Model) : a * b = b * a := by
  show Float32.Model.mul a b = Float32.Model.mul b a
  unfold Float32.Model.mul
  rw [unpacked_mul_comm]

/-- `Float32` multiplication is commutative — bit-exact, NaN included
    (model NaNs are canonical, so no payload asymmetry exists). Untagged:
    permutative shape; cite explicitly at the use site. -/
theorem float32_mul_comm (a b : Float32) : a * b = b * a := by
  show Float32.mul a b = Float32.mul b a
  unfold Float32.mul
  rw [model_mul_comm]

/-- `0 : Float32` unpacks to positive zero (kernel-computable). -/
theorem zero_unpack : (0 : Float32).toModel.unpack = .zero .positive := by
  rfl

/-- Order consistency: no Float32 is simultaneously strictly positive and
    `≤ 0`. This is the lemma whose absence left the ReLU case split stuck on
    an empty case. Conjunction form; see `zero_lt_imp_not_le_zero` for the
    grind-safe orientation. -/
theorem not_zero_lt_and_le_zero (x : Float32) : ¬((0 : Float32) < x ∧ x ≤ 0) := by
  rintro ⟨hlt, hle⟩
  have hlt' : Float32.lt 0 x = true := hlt
  have hle' : Float32.le x 0 = true := hle
  have hltu : ((0:Float32).toModel.unpack.lt x.toModel.unpack) = true :=
    of_decide_eq_true hlt'
  have hleu : (x.toModel.unpack.le (0:Float32).toModel.unpack) = true :=
    of_decide_eq_true hle'
  rw [zero_unpack] at hltu hleu
  cases hu : x.toModel.unpack <;> rw [hu] at hltu hleu
  case infinity s =>
    cases s <;> simp [UnpackedFloat.lt, UnpackedFloat.le, UnpackedFloat.compare] at hltu hleu
  case notANumber =>
    simp [UnpackedFloat.lt, UnpackedFloat.compare] at hltu
  case zero s =>
    simp [UnpackedFloat.lt, UnpackedFloat.compare] at hltu
  case finite s m e hm =>
    cases s <;> simp [UnpackedFloat.lt, UnpackedFloat.le, UnpackedFloat.compare] at hltu hleu

/-- Grind-safe orientation of order consistency (implication cannot loop). -/
@[grind]
theorem zero_lt_imp_not_le_zero (x : Float32) : (0 : Float32) < x → ¬(x ≤ 0) :=
  fun hlt hle => not_zero_lt_and_le_zero x ⟨hlt, hle⟩

/-- IEEE strict-less implies non-strict, at the Bool level
    (`compare = some .lt` makes `isLE` true). -/
theorem lt_imp_le_bool (a b : Float32) (h : Float32.lt a b = true) :
    Float32.le a b = true := by
  have h' : a.toModel.unpack.lt b.toModel.unpack = true := of_decide_eq_true h
  show decide (Float32.Model.le a.toModel b.toModel = true) = true
  apply decide_eq_true
  show a.toModel.unpack.le b.toModel.unpack = true
  unfold UnpackedFloat.lt at h'
  unfold UnpackedFloat.le
  cases hc : a.toModel.unpack.compare b.toModel.unpack <;> rw [hc] at h' <;> simp_all

/-- Zero classification: a Float32 that unpacks to a zero is bitwise ±0.
    Proof: invert `unpack` (the `.zero` branch forces mantissa and exponent
    fields to 0), convert the two extracts to `toNat` arithmetic, and let
    omega pin the bit pattern to {0x00000000, 0x80000000}. -/
theorem zero_classify (v : Float32) (s : Sign) (h : v.toModel.unpack = .zero s) :
    v = Float32.ofBits 0x00000000 ∨ v = Float32.ofBits 0x80000000 := by
  obtain ⟨m⟩ := v
  obtain ⟨bits, hvalid⟩ := m
  obtain ⟨bv⟩ := bits
  have h' : UnpackedFloat.unpack Format.binary32 bv = .zero s := h
  unfold UnpackedFloat.unpack at h'
  simp only [] at h'
  split at h'
  · split at h' <;> nomatch h'
  · split at h'
    case isTrue hexp =>
      split at h'
      case isTrue hman =>
        have hm : bv.toNat % 2 ^ 23 = 0 := by
          have := congrArg BitVec.toNat hman
          simpa [UnpackedFloat.unpackMantissa, BitVec.extractLsb, BitVec.extractLsb',
                 Nat.shiftRight_eq_div_pow] using this
        have he : bv.toNat / 2 ^ 23 % 2 ^ 8 = 0 := by
          have := congrArg BitVec.toNat hexp
          simpa [UnpackedFloat.unpackExponent, BitVec.extractLsb, BitVec.extractLsb',
                 Nat.shiftRight_eq_div_pow] using this
        have hlt : bv.toNat < 2 ^ 32 := bv.isLt
        have : bv.toNat = 0 ∨ bv.toNat = 2147483648 := by omega
        rcases this with h0 | h0
        · left
          have : bv = 0x00000000#32 := by
            apply BitVec.eq_of_toNat_eq; simpa using h0
          subst this; rfl
        · right
          have : bv = 0x80000000#32 := by
            apply BitVec.eq_of_toNat_eq; simpa using h0
          subst this; rfl
      case isFalse hman => nomatch h'
    case isFalse hexp => nomatch h'

/-- A value that is IEEE-unequal to itself (i.e. NaN; core `isNaN` is
    unpack-level) is not `<= 0`. Needed by the NaN-aware activation bridge. -/
theorem bne_self_imp_not_le_zero (v : Float32) (h : (v != v) = true) : ¬(v ≤ 0) := by
  intro hle
  have hle' : Float32.le v 0 = true := hle
  have hleu : (v.toModel.unpack.le (0:Float32).toModel.unpack) = true :=
    of_decide_eq_true hle'
  have hbeq : (v == v) = false := by simpa [bne] using h
  have hbequ : (v.toModel.unpack.beq v.toModel.unpack) = false := hbeq
  rw [FloatLemmas.zero_unpack] at hleu
  cases hu : v.toModel.unpack <;> rw [hu] at hleu hbequ
  case notANumber =>
    simp [UnpackedFloat.le, UnpackedFloat.compare] at hleu
  case infinity s =>
    cases s <;> simp [UnpackedFloat.beq, UnpackedFloat.compare] at hbequ <;>
      exact hbequ (by decide)
  case zero s =>
    simp [UnpackedFloat.beq, UnpackedFloat.compare] at hbequ
  case finite s m e hm =>
    cases s <;>
      simp [UnpackedFloat.beq, UnpackedFloat.compare, Std.ReflCmp.compare_self,
            Ordering.then, Ordering.swap] at hbequ

/-- Order totality below zero for non-NaN values: IEEE-equal to itself and
    not `> 0` implies `<= 0`. Needed by the NaN-aware activation bridge. -/
theorem le_zero_of_not_gt_of_beq_self (v : Float32)
    (hg : ¬((0 : Float32) < v)) (hn : (v != v) = false) : v ≤ 0 := by
  have hlt : Float32.lt 0 v = false := by
    cases hlt : Float32.lt 0 v
    · rfl
    · exact absurd hlt hg
  have hltu : ((0:Float32).toModel.unpack.lt v.toModel.unpack) = false := by
    have h' : decide (Float32.Model.lt (0:Float32).toModel v.toModel = true) = false := hlt
    have h'' : Float32.Model.lt (0:Float32).toModel v.toModel = false := by simpa using h'
    exact h''
  have hbeq : (v == v) = true := by
    have := congrArg (fun b => !b) hn
    simpa [bne] using this
  have hbequ : (v.toModel.unpack.beq v.toModel.unpack) = true := hbeq
  show Float32.le v 0 = true
  show decide (Float32.Model.le v.toModel (0:Float32).toModel = true) = true
  apply decide_eq_true
  show v.toModel.unpack.le (0:Float32).toModel.unpack = true
  rw [zero_unpack] at hltu ⊢
  generalize hu : v.toModel.unpack = u at hltu hbequ ⊢
  cases u with
  | notANumber =>
      simp [UnpackedFloat.beq, UnpackedFloat.compare] at hbequ
  | infinity s =>
      cases s <;>
        simp [UnpackedFloat.le, UnpackedFloat.lt, UnpackedFloat.compare] at hltu ⊢
  | zero s =>
      simp [UnpackedFloat.le, UnpackedFloat.compare]
  | finite s m e hm =>
      cases s <;>
        simp [UnpackedFloat.le, UnpackedFloat.lt, UnpackedFloat.compare] at hltu ⊢

end FloatLemmas
