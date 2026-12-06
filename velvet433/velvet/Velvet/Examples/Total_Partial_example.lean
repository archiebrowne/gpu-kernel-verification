import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Ring.Int.Defs

import Velvet.Std

attribute [grind] Array.multiset_swap

section

set_option loom.semantics.termination "partial"
set_option loom.semantics.choice "demonic"
set_option loom.solver.grind.splits 40

method insertionSort_part
  (mut arr: Array Int) return (u: Unit)
  ensures forall i j, 0 ≤ i ∧ i ≤ j ∧ j < arr.size → arr[i]! ≤ arr[j]!
  ensures arr.toMultiset = arrOld.toMultiset
  do
    let arr₀ := arr
    let arr_size := arr.size
    if arr_size ≤ 1
    then
      return
    else
      let mut n := 1
      while n ≠ arr.size
      invariant arr.size = arr_size
      invariant n ≤ arr.size
      invariant forall i j, 0 ≤ i ∧ i < j ∧ j <= n - 1 → arr[i]! ≤ arr[j]!
      invariant arr.toMultiset = arr₀.toMultiset
      do
        let mut mind := n
        while mind ≠ 0
        invariant arr.size = arr_size
        invariant mind ≤ n
        invariant forall i j, 0 ≤ i ∧ i < j ∧ j ≤ n ∧ j ≠ mind → arr[i]! ≤ arr[j]!
        invariant arr.toMultiset = arr₀.toMultiset
        do
          if arr[mind]! < arr[mind - 1]! then
            swap! arr[mind]! arr[mind - 1]!
          mind := mind - 1
        n := n + 1
      return

set_option maxHeartbeats 1000000 in
prove_correct insertionSort_part by
  -- 4.33: `loom_solve!` errors on assertions it cannot close, so use the
  -- non-strict variant and prove the leftovers below.
  loom_solve
  -- 4.33: three VCs are no longer closed by the solver: the two inner-loop
  -- invariant-preservation branches (swap / no-swap) and the final ensures.
  · -- swap branch: case analysis on the indices against the swapped pair
    intro i j h0 hij hjn hjm1
    have hms : mind < arr_1.size := by omega
    have hm1s : mind - 1 < arr_1.size := by omega
    set A := (arr_1.set! mind arr_1[mind - 1]!).set! (mind - 1) arr_1[mind]! with hA
    have hAm1 : A[mind - 1]! = arr_1[mind]! :=
      Array.getElem!_set!_self _ _ _ (by simpa [Array.size_set!] using hm1s)
    have hAm : A[mind]! = arr_1[mind - 1]! := by
      rw [hA, Array.getElem!_set!_ne _ _ _ _ (by omega : mind - 1 ≠ mind),
          Array.getElem!_set!_self _ _ _ hms]
    have hAother : ∀ k, k ≠ mind - 1 → k ≠ mind → A[k]! = arr_1[k]! := fun k h1 h2 => by
      rw [hA, Array.getElem!_set!_ne _ _ _ _ (Ne.symm h1), Array.getElem!_set!_ne _ _ _ _ (Ne.symm h2)]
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
    · have hle : arr_1[mind - 1]! ≤ arr_1[mind]! := not_lt.mp if_neg_1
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

end

section

set_option loom.semantics.termination "total"
set_option loom.semantics.choice "demonic"

method insertionSort_termination
  (mut arr: Array Int) return (u: Unit)
  ensures True
  do
    let arr₀ := arr
    let arr_size := arr.size
    if arr_size ≤ 1
    then
      return
    else
      let mut n := 1
      while n ≠ arr.size
      invariant arr.size = arr_size
      invariant n ≤ arr.size
      decreasing arr.size - n
      do
        let mut mind := n
        while mind ≠ 0
        invariant arr.size = arr_size
        decreasing mind
        do
          if arr[mind]! < arr[mind - 1]! then
            swap! arr[mind]! arr[mind - 1]!
          mind := mind - 1
        n := n + 1
      return

prove_correct insertionSort_termination by
  loom_solve!
end

set_option loom.semantics.termination "total"
set_option loom.semantics.choice "demonic"

set_option loom.linter.errors false
set_option loom.linter.warnings false


method insertionSort_result
  (mut arr: Array Int) return (u: Unit)
  ensures forall i j, 0 ≤ i ∧ i ≤ j ∧ j < arr.size → arr[i]! ≤ arr[j]!
  ensures arr.toMultiset = arrOld.toMultiset
  do
    let arr₀ := arr
    let arr_size := arr.size
    if arr_size ≤ 1
    then
      return
    else
      let mut n := 1
      while n ≠ arr.size do
        let mut mind := n
        while mind ≠ 0 do
          if arr[mind]! < arr[mind - 1]! then
            swap! arr[mind]! arr[mind - 1]!
          mind := mind - 1
        n := n + 1
      return

prove_correct insertionSort_result by
  have triple_termination := insertionSort_termination_correct arrOld
  have triple_res := insertionSort_part_correct arrOld
  -- applying lemma about separation of termination proof and correctness proof
  exact VelvetM.total_decompose_triple
    (insertionSort_termination arrOld) (insertionSort_part arrOld) (insertionSort_result arrOld)
    (eqx := by rfl) (eqy := by rfl)
    triple_termination
    triple_res
