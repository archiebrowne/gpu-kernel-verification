----------------------------------------------------
-- Example 1: Velvet basics
----------------------------------------------------

import Velvet.Std
import CaseStudies.TestingUtil

-- (2) Insertion sort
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

attribute [grind] Array.multiset_swap


set_option loom.semantics.termination "partial"
-- set_option loom.semantics.termination "total"
set_option loom.semantics.choice "demonic"

--partial correctness version of insertionSort
-- uncomment termination measures for total correctness
method insertionSort
  (mut arr: Array Int) return (u: Unit)
  require 1 ≤ arr.size
  ensures ∀ i j, 0 ≤ i ∧ i ≤ j ∧ j < arr.size → arr[i]! ≤ arr[j]!
  ensures arr.toMultiset = arrOld.toMultiset
  do
    let mut n := 1
    while n ≠ arr.size
    invariant arr.size = arrOld.size
    invariant 1 ≤ n ∧ n ≤ arr.size
    invariant ∀ i j, 0 ≤ i ∧ i < j ∧ j ≤ n - 1 → arr[i]! ≤ arr[j]!
    invariant arr.toMultiset = arrOld.toMultiset
    -- decreasing arr.size - n
    do
      let mut mind := n
      while mind ≠ 0
      invariant arr.size = arrOld.size
      invariant mind ≤ n
      invariant ∀ i j, 0 ≤ i ∧ i < j ∧ j ≤ n ∧ j ≠ mind → arr[i]! ≤ arr[j]!
      invariant arr.toMultiset = arrOld.toMultiset
      -- decreasing mind
      do
        if arr[mind]! < arr[mind - 1]! then
          swap! arr[mind - 1]! arr[mind]!
        mind := mind - 1
      n := n + 1 -- try commenting this out for termination
    return

-- Let's test this stuff
extract_program_for insertionSort

-- Determinising the execution
-- #print insertionSortExec

-- Prove decidability as we need to check them
prove_precondition_decidable_for insertionSort
-- #print insertionSortPreDecidable
prove_postcondition_decidable_for insertionSort
derive_tester_for insertionSort

-- (2.1) Doing simple testing
-- See here where the postcondition is violated

run_elab do
  -- Generate random arrays
  let g : Plausible.Gen (_ × Bool) := do
    let arr ← Plausible.SampleableExt.interpSample (Array Int)
    let res := insertionSortTester arr
    pure (arr, res)
  for _ in [1: 500] do
    let res ← Plausible.Gen.run g 10
    unless res.2 do
      IO.println s!"postcondition violated for input {res.1}"
      break

-- (2.2) This just works

set_option maxHeartbeats 1000000

prove_correct insertionSort by
  -- 4.33: `loom_solve_async!` errors on assertions it cannot close, so use the
  -- non-strict variant and prove the leftovers below.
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
