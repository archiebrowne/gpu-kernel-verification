import Velvet.Std
import CaseStudies.TestingUtil

set_option loom.semantics.termination "total"
set_option loom.semantics.choice "demonic"
set_option loom.solver "cvc5"
set_option loom.solver.smt.timeout 4

--this will ne our answer type
structure SubstringResult where
  l : Nat
  r : Nat
  flag: Bool
deriving Repr, Inhabited

--predicate for substring all characters of which satisfy the predicate

@[loomAbstractionSimp]
def lrBounds (s : Array Char) (l r : Nat) : Prop :=
  l ≤ r ∧ r < s.size

@[grind, loomAbstractionSimp]
def CorrectSubstring (s : Array Char) (p : Char -> Bool) (l r : Nat) : Prop :=
  ( lrBounds s l r ) ∧
  (∀ i, l ≤ i ∧ i ≤ r → p s[i]!)

--actual method
--  if there are no substrings,
--  flag is false and all characters do not satisfy the predicate
method SubstringSearch (s: Array Char) (p: Char -> Bool) return (res: SubstringResult)
--postconditions, don't need any preconditions.
ensures (res.l ≤ res.r)
ensures 0 < s.size → res.r < s.size
ensures res.flag → CorrectSubstring s p res.l res.r
ensures res.flag →
  (∀ l₁ r₁, CorrectSubstring s p l₁ r₁ →
    r₁ - l₁ + 1 = res.r - res.l + 1 ∧ res.r ≤ r₁ ∨
    r₁ - l₁ + 1 < res.r - res.l + 1)
ensures ¬res.flag → ∀ i < s.size, ¬p s[i]!
do
    if s.size = 0 then
      --basic case with an empty string
      return ⟨0, 0, false⟩
    let mut cnt := 0
    let mut pnt := 0
    let mut ans := 0
    let mut l_ans := 0
    let mut r_ans := 0
    while pnt < s.size
    --loop invariants
    invariant 0 ≤ cnt
    invariant cnt ≤ pnt
    invariant pnt ≤ s.size
    invariant l_ans ≤ r_ans
    invariant r_ans < s.size
    invariant cnt ≤ ans
    invariant r_ans ≤ pnt
    invariant ∀ j, pnt - cnt ≤ j ∧ j < pnt → p s[j]!
    invariant ans > 0 →
        ans = r_ans - l_ans + 1 ∧
        CorrectSubstring s p l_ans r_ans
    invariant ans = 0 → (∀ i, i < pnt → ¬p s[i]!)
    invariant cnt < pnt → ¬p s[pnt - cnt - 1]!
    invariant ∀ l₁ r₁,
        CorrectSubstring s p l₁ r₁ ∧ r₁ < pnt →
        r₁ - l₁ + 1 = ans ∧ r_ans ≤ r₁ ∨ r₁ - l₁ + 1 < ans
    --value decreases by 1 with each iteration,
    --therefore time complexity is O(size s), as other parts
    --take constant time
    decreasing s.size - pnt
    do
      --loop body
      if p s[pnt]! then
        cnt := cnt + 1
        if ans < cnt then
          l_ans := pnt + 1 - cnt
          r_ans := pnt
          ans := cnt
      else
        cnt := 0
      pnt := pnt + 1
    return ⟨l_ans, r_ans, ans > 0⟩

extract_program_for SubstringSearch
prove_precondition_decidable_for SubstringSearch

-- NOTE: Without a proper scoring mechanism, this can take up to 2 min;
-- however, that might be actually due to some bug in Lean, since the error
-- reports "heartbeats exceeded" instead of synthesis failing.
#time
set_option maxHeartbeats 10000000 in
prove_postcondition_decidable_for SubstringSearch

derive_tester_for SubstringSearch

run_elab do
  let g : Plausible.Gen (_ × Bool) := do
    let arr ← Plausible.SampleableExt.interpSample (Array Char)
    let res := SubstringSearchTester arr (fun c => c.isDigit)
    pure (arr, res)
  for _ in [1: 50] do
    let res ← Plausible.Gen.run g 100
    unless res.2 do
      IO.println s!"postcondition violated for input {res.1}"
      break

#time
prove_correct SubstringSearch by
  loom_solve_async
  -- 4.33: the solver no longer closes the five maximality VCs; they are proved
  -- manually below (extend-run / keep-best / run-broken / guard-false / ensures).
  · -- p s[pnt]! and ans < cnt + 1: the window [pnt - cnt, pnt] is the new best
    intro l r hcs hr
    obtain ⟨⟨hlr, hrs⟩, hall⟩ := hcs
    rcases Nat.lt_succ_iff_lt_or_eq.mp hr with hr' | hr'
    · rcases invariant_12 l r ⟨⟨hlr, hrs⟩, hall⟩ hr' with ⟨heq, _⟩ | hlt
      · exact Or.inr (by omega)
      · exact Or.inr (by omega)
    · have hl : pnt - cnt ≤ l := by
        by_contra hl
        rw [not_le] at hl
        exact invariant_11 (by omega) (hall (pnt - cnt - 1) ⟨by omega, by omega⟩)
      rcases eq_or_lt_of_le (show r - l + 1 ≤ cnt + 1 by omega) with heq | hlt
      · exact Or.inl ⟨heq, by omega⟩
      · exact Or.inr hlt
  · -- p s[pnt]! and ¬ans < cnt + 1: the previous best stays maximal
    intro l r hcs hr
    obtain ⟨⟨hlr, hrs⟩, hall⟩ := hcs
    rcases Nat.lt_succ_iff_lt_or_eq.mp hr with hr' | hr'
    · exact invariant_12 l r ⟨⟨hlr, hrs⟩, hall⟩ hr'
    · have hl : pnt - cnt ≤ l := by
        by_contra hl
        rw [not_le] at hl
        exact invariant_11 (by omega) (hall (pnt - cnt - 1) ⟨by omega, by omega⟩)
      rcases eq_or_lt_of_le (show r - l + 1 ≤ ans by omega) with heq | hlt
      · exact Or.inl ⟨heq, by omega⟩
      · exact Or.inr hlt
  · -- ¬p s[pnt]!: no correct substring can end at pnt
    intro l r hcs hr
    obtain ⟨⟨hlr, hrs⟩, hall⟩ := hcs
    rcases Nat.lt_succ_iff_lt_or_eq.mp hr with hr' | hr'
    · exact invariant_12 l r ⟨⟨hlr, hrs⟩, hall⟩ hr'
    · exact absurd (hall pnt ⟨by omega, by omega⟩) if_neg_1
  · -- guard false: the invariant re-establishes itself verbatim
    exact invariant_12
  · -- ensures: at pnt = s.size every correct substring ends below pnt
    injection i_4 with h1 h4; injection h4 with h2 h4; injection h4 with h3 h4
    injection h4 with h4 h5
    subst h1; subst h2; subst h3; subst h4; subst h5
    intro hdec l r hcs
    have hans : ans > 0 := of_decide_eq_true hdec
    obtain ⟨hlen, -⟩ := invariant_9 hans
    have hrs : r < s.size := hcs.1.2
    rcases invariant_12 l r hcs (by omega) with ⟨heq, hle⟩ | hlt
    · exact Or.inl ⟨by omega, hle⟩
    · exact Or.inr (by omega)

--prove theorem not about the monadic computation but the actual
--extract result
theorem finalCorrectnessTheorem (s : Array Char) (p : Char → Bool) :
  let res := SubstringSearch s p |>.extract
  (res.flag = false → ∀ i < s.size, p s[i]! = false) ∧
  (res.flag = true →
    (∀ l₁ r₁, CorrectSubstring s p l₁ r₁ →
  r₁ - l₁ + 1 = res.r - res.l + 1 ∧ res.r ≤ r₁ ∨
  r₁ - l₁ + 1 < res.r - res.l + 1)) ∧
  (res.flag = true → CorrectSubstring s p res.l res.r) ∧
  (0 < s.size → res.r < s.size) ∧
  (res.l ≤ res.r) := by
    grind [VelvetM.extract_spec, SubstringSearch_correct]
