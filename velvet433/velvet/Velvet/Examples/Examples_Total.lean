import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Ring.Int.Defs

import Velvet.Std

set_option loom.semantics.termination "total"
set_option loom.semantics.choice "demonic"

attribute [grind] Array.multiset_swap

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

--insertion sort implemented in Velvet
method insertionSort_total
  (mut arr: Array Int) return (u: Unit)
  require 1 ≤ arr.size
  ensures forall i j, 0 ≤ i ∧ i ≤ j ∧ j < arr.size → arr[i]! ≤ arr[j]!
  ensures arrOld.toMultiset = arr.toMultiset
  do
    let arr₀ := arr
    let arr_size := arr.size
    let mut n := 1
    while n ≠ arr.size
    invariant arr.size = arr_size
    invariant 1 ≤ n ∧ n ≤ arr.size
    invariant forall i j, 0 ≤ i ∧ i < j ∧ j <= n - 1 → arr[i]! ≤ arr[j]!
    invariant arr.toMultiset = arr₀.toMultiset
    --explicit decreasing measure for loop termination is required in TotalCorrectness
    decreasing arr.size - n
    do
      let mut mind := n
      while mind ≠ 0
      invariant arr.size = arr_size
      invariant mind ≤ n
      invariant forall i j, 0 ≤ i ∧ i < j ∧ j ≤ n ∧ j ≠ mind → arr[i]! ≤ arr[j]!
      invariant arr.toMultiset = arr₀.toMultiset
      decreasing mind
      do
        if arr[mind]! < arr[mind - 1]! then
          swap! arr[mind - 1]! arr[mind]!
        mind := mind - 1
      -- comment out line below to check produced goals
      n := n + 1
    return
set_option maxHeartbeats 1000000 in
prove_correct insertionSort_total by
  -- 4.33: `loom_solve!` errors on assertions it cannot close, so use the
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

section squareRoot

set_option loom.solver.smt.timeout 4

--square root of a non-negative integer implemented in Velvet
method sqrt_total (x: ℕ) return (res: ℕ)
  ensures res * res ≤ x
  ensures ∀ i, i ≤ res → i * i ≤ x
  ensures ∀ i, i * i ≤ x → i ≤ res
  do
    if x = 0 then
      return 0
    else
      let mut i := 0
      while i * i ≤ x
      invariant ∀ j, j < i → j * j ≤ x
      decreasing x + 8 - i
      do
        i := i + 1
      return i - 1
prove_correct sqrt_total by
  loom_solve <;> loom_smt [*]

--root of power 3 for a non-negative integer implemented in Velvet
method cbrt (x: ℕ) return (res: ℕ)
  ensures res * res * res ≤ x
  ensures ∀ i, i ≤ res → i * i * i ≤ x
  ensures ∀ i, i * i * i ≤ x → i ≤ res
  do
    if x = 0 then
      return 0
    else
      let mut i := 0
      while i * i * i ≤ x
      invariant ∀ j, j < i → j * j * j ≤ x
      decreasing x + 8 - i
      do
        i := i + 1
      return i - 1
prove_correct cbrt by
  loom_solve <;> try loom_smt [*]


/-
Dafny code for reference below

method sqrt_bn (x: nat, bnd: nat) returns (res: nat)
  requires x < bnd * bnd
  ensures res * res <= x
  ensures forall i: nat :: i <= res ==> i * i <= x
  ensures forall i: nat :: i * i <= x ==> i <= res
{
  var l: nat := 0;
  var r: nat := bnd;
  assert forall i: nat :: i * i <= x ==> i * i < r * r;
  assert forall i: nat :: i * i < r * r ==> 0 < (r - i) * (r + i);
  while 1 < r - l
  invariant l * l <= x
  invariant x < r * r
  invariant forall i: nat :: i <= l ==> i * i <= x
  invariant forall i: nat :: i * i <= x ==> i < r
  {
    var m: nat := (r + l) / 2;
    if m * m <= x {
      l := m;
      assert l <= m < r;
    } else {
      r := m;
      assert l < m <= r;
    }
  }
  return l;
}
-/

--binary search for square root of a non-negative integer implemented in Velvet
method sqrt_bn (x: ℕ) (bnd: ℕ) return (res: ℕ)
  require x < bnd * bnd
  ensures res * res ≤ x
  ensures ∀ i, i ≤ res → i * i ≤ x
  ensures ∀ i, i * i ≤ x → i ≤ res
  do
    let mut l := 0
    let mut r := bnd
    while 1 < r - l
    invariant l * l ≤ x
    invariant x < r * r
    invariant ∀ i, i ≤ l → i * i ≤ x
    decreasing r - l
    do
      let m := (r + l) / 2
      if m * m ≤ x then
        l := m
      else
        r := m
    return l
prove_correct sqrt_bn by
  loom_solve <;> loom_smt [*]

end squareRoot
