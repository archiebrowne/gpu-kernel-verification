import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Ring.Int.Defs

import Velvet.Std
import CaseStudies.TestingUtil

set_option loom.semantics.termination "partial"
set_option loom.semantics.choice "demonic"

section insertionSort

/-

Dafny code below for reference

method insertionSort(arr: array<int>)
  modifies arr
  ensures forall i, j :: 0 <= i < j < arr.Length ==> arr[i] <= arr[j]
  ensures multiset(arr[..]) == old(multiset(arr[..]))
{
  if arr.Length <= 1 {
    return;
  }
  var n := 1;
  while n != arr.Length
  invariant 0 <= n <= arr.Length
  invariant forall i, j :: 0 <= i < j <= n - 1 ==> arr[i] <= arr[j]
  invariant multiset(arr[..]) == old(multiset(arr[..]))
  {
    var mind := n;
    while mind != 0
    invariant 0 <= mind <= n
    invariant multiset(arr[..]) == old(multiset(arr[..]))
    invariant forall i, j :: 0 <= i < j <= n && (j != mind)==> arr[i] <= arr[j]
    {
      if arr[mind] <= arr[mind - 1] {
        arr[mind], arr[mind - 1] := arr[mind - 1], arr[mind];
      }
      mind := mind - 1;
    }
    n := n + 1;
  }
}
-/

-- set_option trace.profiler true
attribute [grind] Array.multiset_swap

--partial correctness version of insertionSort
method insertionSort
  (mut arr: Array Int) return (u: Unit)
  require 1 ≤ arr.size
  ensures forall i j, 0 ≤ i ∧ i ≤ j ∧ j < arr.size → arr[i]! ≤ arr[j]!
  ensures arr.toMultiset = arrOld.toMultiset
  do
    let mut n := 1
    while n ≠ arr.size
    invariant arr.size = arrOld.size
    invariant 1 ≤ n ∧ n ≤ arr.size
    invariant forall i j, 0 ≤ i ∧ i < j ∧ j <= n - 1 → arr[i]! ≤ arr[j]!
    invariant arr.toMultiset = arrOld.toMultiset
    done_with n = arr.size
    do
      let mut mind := n
      while mind ≠ 0
      invariant arr.size = arrOld.size
      invariant mind ≤ n
      invariant forall i j, 0 ≤ i ∧ i < j ∧ j ≤ n ∧ j ≠ mind → arr[i]! ≤ arr[j]!
      invariant arr.toMultiset = arrOld.toMultiset
      done_with mind = 0
      do
        if arr[mind]! < arr[mind - 1]! then
          swap! arr[mind - 1]! arr[mind]!
        mind := mind - 1
      n := n + 1
    return

extract_program_for insertionSort
prove_precondition_decidable_for insertionSort
prove_postcondition_decidable_for insertionSort
derive_tester_for insertionSort

-- doing simple testing
run_elab do
  let g : Plausible.Gen (_ × Bool) := do
    let arr ← Plausible.SampleableExt.interpSample (Array Int)
    let res := insertionSortTester arr
    pure (arr, res)
  for _ in [1: 500] do
    let res ← Plausible.Gen.run g 10
    unless res.2 do
      IO.println s!"postcondition violated for input {res.1}"
      break

set_option maxHeartbeats 1000000

/--
info: DivM.res ((), #[1, 2, 3])
-/
#guard_msgs in
#eval (insertionSort #[3,2,1]).run

prove_correct insertionSort by
  loom_solve
  -- 4.33: three VCs are no longer closed by the solver: the two inner-loop
  -- invariant-preservation branches (swap / no-swap) and the final ensures.
  · -- swap branch: case analysis on the indices against the swapped pair
    intro i j h0 hij hjn hjm1
    have hms : mind < arr_1.size := by omega
    have hm1s : mind - 1 < arr_1.size := by omega
    set A := (arr_1.set! (mind - 1) arr_1[mind]!).set! mind arr_1[mind - 1]! with hA
    have hAm : A[mind]! = arr_1[mind - 1]! :=
      Array.getElem!_set!_self _ _ _ (by simpa [Array.size_set!] using hms)
    have hAm1 : A[mind - 1]! = arr_1[mind]! := by
      rw [hA, Array.getElem!_set!_ne _ _ _ _ (by omega : mind ≠ mind - 1),
          Array.getElem!_set!_self _ _ _ hm1s]
    have hAother : ∀ k, k ≠ mind - 1 → k ≠ mind → A[k]! = arr_1[k]! := fun k h1 h2 => by
      rw [hA, Array.getElem!_set!_ne _ _ _ _ (Ne.symm h2), Array.getElem!_set!_ne _ _ _ _ (Ne.symm h1)]
    rcases eq_or_ne j mind with hjm | hjm
    · rw [hjm, hAm]
      rcases eq_or_ne i (mind - 1) with him1 | him1
      · rw [him1, hAm1]; exact le_of_lt if_pos_2
      · rw [hAother i him1 (by omega)]
        exact invariant_7 i (mind - 1) (by omega) (by omega) (by omega) (by omega)
    · rw [hAother j hjm1 hjm]
      rcases eq_or_ne i (mind - 1) with him1 | him1
      · rw [him1, hAm1]
        exact invariant_7 mind j (by omega) (by omega) (by omega) hjm
      · rcases eq_or_ne i mind with him | him
        · rw [him, hAm]
          exact invariant_7 (mind - 1) j (by omega) (by omega) (by omega) hjm
        · rw [hAother i him1 him]
          exact invariant_7 i j h0 hij hjn hjm
  · -- no-swap branch: arr_1[mind - 1]! ≤ arr_1[mind]!, so the hole moves left
    intro i j h0 hij hjn hjm1
    rcases eq_or_ne j mind with hjm | hjm
    · have hle : arr_1[mind - 1]! ≤ arr_1[mind]! := not_lt.mp if_neg
      rcases eq_or_ne i (mind - 1) with him1 | him1
      · rw [him1, hjm]; exact hle
      · rw [hjm]
        exact le_trans (invariant_7 i (mind - 1) (by omega) (by omega) (by omega) (by omega)) hle
    · exact invariant_7 i j h0 hij hjn hjm
  · -- ensures: the prefix invariant at n = arr.size is full sortedness
    injection i_1 with h1 h2; subst h1; subst h2
    intro k l hk0 hkl hl
    rcases eq_or_ne k l with hkl' | hkl'
    · rw [hkl']
    · exact invariant_3 k l hk0 (by omega) (by omega)

end insertionSort

section squareRoot

--partial correctness version of square root
method sqrt (x: ℕ) return (res: ℕ)
  require x > 8
  ensures res * res ≤ x
  ensures ∀ i, i ≤ res → i * i ≤ x
  ensures ∀ i, i * i ≤ x → i ≤ res
  do
    if x = 0 then
      return 0
    let mut i := 0
    while i * i ≤ x
    invariant ∀ j, j < i → j * j ≤ x
    done_with x < i * i
    do
      i := i + 1
    return i - 1

prove_correct sqrt by
  loom_solve <;> loom_smt [*]

/--
info: DivM.res 10
-/
#guard_msgs in
#eval (sqrt 100).run

end squareRoot
