/-
  IndexedSpecs: shared machinery for INDEXED (non-elementwise) kernel
  contracts — first family: rank-2 matmul.

  An elementwise contract needs no layout story: `out[i]! = spec (in[i]!)`.
  An indexed contract must identify the kernel's FLAT buffers with the spec's
  tensors. That identification lives HERE, once, in plain sight:

  - `toMatrix m n xs` : the row-major matrix view of a flat buffer — the ONLY
    bridge between a CUDA array and a `Spec.Tensor`. A generated matmul spec
    module defines `specAt a b i := at2 (Spec.matMulSpec (toMatrix ..a)
    (toMatrix ..b)) (i / N) (i % N)`, so the kernel contract's right-hand side
    names the SAME `Spec.matMulSpec` constant as the module's machine-checked
    graph theorem (`graph_denotes_reference`).

  - `dotAcc f g k` : the k-step left-fold dot accumulator, in the exact
    per-iteration order of `Spec.matMulSpec`'s inner fold — the loop
    invariant shape for a sequential accumulation loop (`acc = dotAcc f g k`).
    Float32 `+` is non-associative, so this ORDER is part of the spec.

  - `at2_matMulSpec` : the @[grind] bridge — a matmul entry IS the full
    `dotAcc` over row/column accessors — plus small @[grind] step lemmas
    (`dotAcc_succ`, `at2_toMatrix`), so `loom_solve`/`grind` can close a
    kernel's inner-loop step obligations against the spec.
-/
import NN.IR.Semantics

namespace KernelValidation.IndexedSpecs

open Spec
open Spec.Tensor

variable {α : Type}

/-- Row-major matrix view of a flat kernel buffer: entry `(i, j)` is
`xs[i*n + j]!`. The single, auditable identification of CUDA buffer layout
with spec tensors. -/
def toMatrix [Inhabited α] (m n : Nat) (xs : Array α) :
    Tensor α (.dim m (.dim n .scalar)) :=
  Tensor.dim fun i => Tensor.dim fun j => Tensor.scalar xs[i.val * n + j.val]!

/-- Total matrix accessor (`default` off the grid), `Nat`-indexed so kernel
contracts can use it without `Fin` bookkeeping. -/
def at2 [Inhabited α] {m n : Nat} (t : Tensor α (.dim m (.dim n .scalar)))
    (i j : Nat) : α :=
  if h : i < m ∧ j < n then Spec.get2 t ⟨i, h.1⟩ ⟨j, h.2⟩ else default

@[grind] theorem at2_toMatrix [Inhabited α] {m n : Nat} (xs : Array α)
    {i j : Nat} (hi : i < m) (hj : j < n) :
    at2 (toMatrix (α := α) m n xs) i j = xs[i * n + j]! := by
  simp [at2, toMatrix, Spec.get2, Spec.get_dim, hi, hj]

/-- `k`-step dot accumulator, associated exactly as a sequential kernel loop
accumulates (and exactly as `Spec.matMulSpec`'s inner left fold): the loop
invariant of a dot-product loop is `acc = dotAcc f g k`. -/
def dotAcc [Add α] [Mul α] [Zero α] (f g : Nat → α) : Nat → α
  | 0 => 0
  | k + 1 => dotAcc f g k + f k * g k

@[grind] theorem dotAcc_zero [Add α] [Mul α] [Zero α] (f g : Nat → α) :
    dotAcc f g 0 = 0 := rfl

@[grind] theorem dotAcc_succ [Add α] [Mul α] [Zero α] (f g : Nat → α) (k : Nat) :
    dotAcc f g (k + 1) = dotAcc f g k + f k * g k := rfl

/-- A left fold of `+ f k * g k` over `Fin`-indices is the `dotAcc`. -/
private theorem foldl_finRange_eq_dotAcc [Add α] [Mul α] [Zero α]
    (f g : Nat → α) (n : Nat) :
    (List.finRange n).foldl (fun acc k => acc + f k.val * g k.val) 0
      = dotAcc f g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [List.finRange_succ_last, List.foldl_append, List.foldl_map]
      simp only [Fin.val_castSucc, Fin.val_last, List.foldl_cons, List.foldl_nil]
      rw [ih]
      rfl

/-- **The matmul bridge**: an entry of `Spec.matMulSpec` is the full `dotAcc`
over the operands' row/column accessors. With `dotAcc_succ`/`at2_toMatrix`,
this lets `grind` close a sequential matmul kernel's loop obligations against
the same `Spec.matMulSpec` the graph theorem denotes. -/
@[grind] theorem at2_matMulSpec [Context α] {m n p : Nat}
    (A : Tensor α (.dim m (.dim n .scalar))) (B : Tensor α (.dim n (.dim p .scalar)))
    {i j : Nat} (hi : i < m) (hj : j < p) :
    at2 (Spec.matMulSpec A B) i j
      = dotAcc (fun k => at2 A i k) (fun k => at2 B k j) n := by
  cases A with
  | dim rowsA =>
      cases B with
      | dim rowsB =>
          rw [← foldl_finRange_eq_dotAcc]
          simp only [at2, hi, hj, and_true, true_and, dif_pos]
          simp only [Spec.matMulSpec, Spec.get2, Spec.get_dim]
          refine List.foldl_ext _ _ 0 (fun acc k _ => ?_)
          cases hA : rowsA ⟨i, hi⟩ with
          | dim colsA =>
              cases hB : rowsB k with
              | dim colsB =>
                  cases hAk : colsA k with
                  | scalar a =>
                      cases hBj : colsB ⟨j, hj⟩ with
                      | scalar b =>
                          simp [k.isLt, hA, hB, hAk, hBj]

/-- Pointwise congruence for `dotAcc` (only the first `k` getter values
matter). -/
theorem dotAcc_congr [Add α] [Mul α] [Zero α] {f f' g g' : Nat → α} {k : Nat}
    (hf : ∀ j < k, f j = f' j) (hg : ∀ j < k, g j = g' j) :
    dotAcc f g k = dotAcc f' g' k := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [dotAcc_succ, dotAcc_succ,
        ih (fun j hj => hf j (Nat.lt_succ_of_lt hj))
           (fun j hj => hg j (Nat.lt_succ_of_lt hj)),
        hf k (Nat.lt_succ_self k), hg k (Nat.lt_succ_self k)]

/-- The flat-index matmul spec a kernel contract quantifies:
`(M,K) @ (K,N)` at flat output cell `i` (row-major). Defined THROUGH
`Spec.matMulSpec`, so a contract stated with this names the same constant the
generated module's `graph_denotes_reference` theorem denotes. -/
def matmulSpecAt [Context α] (M K N : Nat) (a b : Array α) (i : Nat) : α :=
  at2 (Spec.matMulSpec (toMatrix M K a) (toMatrix K N b)) (i / N) (i % N)

/-- In-range unfolding of `matmulSpecAt` to the flat-buffer `dotAcc` — the
per-cell obligation shape of a sequential matmul kernel (`@[grind]` so
`loom_solve`/`grind` can land a loop's final accumulator on the spec). -/
@[grind] theorem matmulSpecAt_eq [Context α] {M K N : Nat} (a b : Array α)
    {i : Nat} (hi : i < M * N) (hN : 0 < N) :
    matmulSpecAt (α := α) M K N a b i
      = dotAcc (fun k => a[(i / N) * K + k]!) (fun k => b[k * N + i % N]!) K := by
  have hr : i / N < M := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)
  have hc : i % N < N := Nat.mod_lt _ hN
  rw [matmulSpecAt, at2_matMulSpec _ _ hr hc]
  exact dotAcc_congr
    (fun j hj => at2_toMatrix a hr hj)
    (fun j hj => at2_toMatrix b hj hc)

/-! ## Linear-head (gemm+epilogue) machinery

Contract shape for the level-2 `Gemm_*` family:
`out[i]! = epilogue(dot(x_row, W_row_c) + b[c], consts…[c])` at flat cell
`i = r*N + c`. As with matmul, the module's `specAt` is defined THROUGH the
tensor-level `reference` (same constant as the graph theorem); the lemmas
below unfold an entry of that reference down to flat-buffer arithmetic. -/

/-- Row-major VECTOR view of a flat kernel buffer. -/
def toVec [Inhabited α] (n : Nat) (xs : Array α) : Tensor α (.dim n .scalar) :=
  Tensor.dim fun i => Tensor.scalar xs[i.val]!

/-- Total vector accessor (`default` off the end), `Nat`-indexed. -/
def at1 [Inhabited α] {n : Nat} (t : Tensor α (.dim n .scalar)) (i : Nat) : α :=
  if h : i < n then Tensor.getScalar t ⟨i, h⟩ else default

@[grind] theorem at1_toVec [Inhabited α] {n : Nat} (xs : Array α) {i : Nat}
    (hi : i < n) : at1 (toVec (α := α) n xs) i = xs[i]! := by
  simp [at1, toVec, hi]

/-- Row access under `at2`: valid row index, any column. -/
theorem at2_dim [Inhabited α] {m n : Nat}
    (rows : Fin m → Tensor α (.dim n .scalar)) {i : Nat} (hi : i < m) (j : Nat) :
    at2 (Tensor.dim rows) i j = at1 (rows ⟨i, hi⟩) j := by
  by_cases hj : j < n
  · simp [at2, at1, hi, hj, Spec.get2, Tensor.getScalar]
    cases h : rows ⟨i, hi⟩ with
    | dim cols => cases hc : cols ⟨j, hj⟩ with
      | scalar v => simp [h, hc, Tensor.item]
  · simp [at2, at1, hj]

/-- A row-broadcast constant reads its column entry. -/
@[grind] theorem at2_rowBroadcast [Inhabited α] {m n : Nat}
    (t : Tensor α (.dim n .scalar)) {i : Nat} (hi : i < m) (j : Nat) :
    at2 (Tensor.dim (fun _ : Fin m => t)) i j = at1 t j :=
  at2_dim (fun _ => t) hi j

@[grind] theorem at2_fill [Inhabited α] {m n : Nat} (c : α) {i j : Nat}
    (hi : i < m) (hj : j < n) :
    at2 (Spec.fill c (.dim m (.dim n .scalar))) i j = c := by
  simp [at2, hi, hj, Spec.fill, Spec.get2, Tensor.getScalar, Tensor.item]

@[grind] theorem at1_map2Spec [Inhabited α] {n : Nat} (f : α → α → α)
    (a b : Tensor α (.dim n .scalar)) {j : Nat} (hj : j < n) :
    at1 (Tensor.map2Spec f a b) j = f (at1 a j) (at1 b j) := by
  cases a with | dim xa =>
  cases b with | dim xb =>
  simp only [at1, dif_pos hj]
  cases ha : xa ⟨j, hj⟩ with | scalar va =>
  cases hb : xb ⟨j, hj⟩ with | scalar vb =>
  simp [Tensor.getScalar, Tensor.map2Spec, ha, hb, Tensor.item]

@[grind] theorem at2_map2Spec [Inhabited α] {m n : Nat} (f : α → α → α)
    (a b : Tensor α (.dim m (.dim n .scalar))) {i j : Nat}
    (hi : i < m) (hj : j < n) :
    at2 (Tensor.map2Spec f a b) i j = f (at2 a i j) (at2 b i j) := by
  cases a with | dim xa =>
  cases b with | dim xb =>
  rw [show Tensor.map2Spec f (Tensor.dim xa) (Tensor.dim xb)
        = Tensor.dim (fun i => Tensor.map2Spec f (xa i) (xb i)) from rfl,
      at2_dim _ hi, at2_dim _ hi, at2_dim _ hi, at1_map2Spec f _ _ hj]

@[grind] theorem at1_mapSpec [Inhabited α] {n : Nat} (f : α → α)
    (a : Tensor α (.dim n .scalar)) {j : Nat} (hj : j < n) :
    at1 (Spec.Tensor.mapSpec f a) j = f (at1 a j) := by
  cases a with | dim xa =>
  simp only [at1, dif_pos hj]
  cases ha : xa ⟨j, hj⟩ with | scalar va =>
  simp [Tensor.getScalar, Spec.Tensor.mapSpec, Tensor.map, ha, Tensor.item]

@[grind] theorem at2_mapSpec [Inhabited α] {m n : Nat} (f : α → α)
    (a : Tensor α (.dim m (.dim n .scalar))) {i j : Nat}
    (hi : i < m) (hj : j < n) :
    at2 (Spec.Tensor.mapSpec f a) i j = f (at2 a i j) := by
  cases a with | dim xa =>
  rw [show Spec.Tensor.mapSpec f (Tensor.dim xa)
        = Tensor.dim (fun i => Spec.Tensor.mapSpec f (xa i)) from rfl,
      at2_dim _ hi, at2_dim _ hi, at1_mapSpec f _ hj]

/-- Scalar extraction commutes with a scalar-preserving fold: the step is a
UNIFICATION variable (constrained by `hstep`), so this applies to the goal's
own matcher no matter how it was compiled. -/
private theorem foldl_item [Inhabited α] {n : Nat}
    (l : List (Fin n)) (s0 : α)
    (step : Tensor α .scalar → Fin n → Tensor α .scalar)
    (step' : α → Fin n → α)
    (hstep : ∀ (s : α) (k : Fin n),
      step (Tensor.scalar s) k = Tensor.scalar (step' s k)) :
    (l.foldl step (Tensor.scalar s0)).item = l.foldl step' s0 := by
  induction l generalizing s0 with
  | nil => rfl
  | cons k tl ih =>
      rw [List.foldl_cons, hstep, List.foldl_cons]
      exact ih (step' s0 k)

/-- Entry of `matVecMulSpec` is the `dotAcc` of the selected weight row
against the vector. -/
theorem at1_matVecMulSpec [Context α] {m n : Nat}
    (A : Tensor α (.dim m (.dim n .scalar))) (v : Tensor α (.dim n .scalar))
    {i : Nat} (hi : i < m) :
    at1 (Spec.matVecMulSpec A v) i
      = dotAcc (fun k => at2 A i k) (fun k => at1 v k) n := by
  cases A with | dim rowsA =>
  cases v with | dim valuesV =>
  cases hA : rowsA ⟨i, hi⟩ with | dim colsA =>
  simp only [at1, dif_pos hi, Spec.matVecMulSpec, Tensor.getScalar_dim_entry, hA]
  rw [foldl_item _ _ _
        (fun s k => s + (colsA k).item * (valuesV k).item)
        (fun s k => by
          cases hf : colsA k with | scalar a =>
          cases hg : valuesV k with | scalar b =>
          simp [hf, hg, Tensor.item]),
      List.foldl_ext _
        (fun s (k : Fin n) =>
          s + at2 (Tensor.dim rowsA) i k.val * at1 (Tensor.dim valuesV) k.val) 0
        (fun s k _ => by
          have h1 : at2 (Tensor.dim rowsA) i k.val = (colsA k).item := by
            rw [at2_dim rowsA hi, hA]
            simp [at1, k.isLt]
          have h2 : at1 (Tensor.dim valuesV) k.val = (valuesV k).item := by
            simp [at1, k.isLt]
          rw [h1, h2]),
      foldl_finRange_eq_dotAcc]
  rfl

/-- The flat-buffer `nn.Linear` core a gemm+epilogue kernel contract builds
on: `y[r,c] = Σₖ W[c,k] * x[r,k] + b[c]` at flat cell `i = r*N + c`,
row-major buffers (`x : B×K`, `w : N×K` in the PyTorch `[out,in]` convention,
`b : N`). Defined THROUGH `Graph.linearLeading` — the same constant the
generated module's `graph_denotes_reference` denotes. -/
def linearSpecAt [Context α] (B K N : Nat) (x w b : Array α) (i : Nat) : α :=
  at2 (NN.IR.Graph.linearLeading (.dim B .scalar)
        (toMatrix N K w) (toVec N b) (toMatrix B K x)) (i / N) (i % N)

/-- **The gemm bridge**: an entry of `Graph.linearLeading` is the weight-row ·
input-row `dotAcc` plus the bias entry (`nn.Linear`: `y[r,c] = Σₖ W[c,k] *
x[r,k] + b[c]`, in the spec's fold and multiplication ORDER). -/
@[grind] theorem at2_linearLeading [Context α] {B K N : Nat}
    (W : Tensor α (.dim N (.dim K .scalar))) (b : Tensor α (.dim N .scalar))
    (x : Tensor α (.dim B (.dim K .scalar))) {i j : Nat}
    (hi : i < B) (hj : j < N) :
    at2 (NN.IR.Graph.linearLeading (.dim B .scalar) W b x) i j
      = dotAcc (fun k => at2 W j k) (fun k => at2 x i k) K + at1 b j := by
  cases x with | dim rows =>
  rw [show NN.IR.Graph.linearLeading (.dim B .scalar) W b (Tensor.dim rows)
        = Tensor.dim (fun r => Tensor.addSpec (Spec.matVecMulSpec W (rows r)) b)
      from rfl,
      at2_dim _ hi, Tensor.addSpec, at1_map2Spec _ _ _ hj,
      show at1 (Spec.matVecMulSpec W (rows ⟨i, hi⟩)) j
         = dotAcc (fun k => at2 W j k) (fun k => at1 (rows ⟨i, hi⟩) k) K
       from at1_matVecMulSpec W _ hj]
  congr 1
  exact dotAcc_congr (fun k _ => rfl)
    (fun k hk => (at2_dim rows hi k).symm)

/-- In-range unfolding of `linearSpecAt` to flat-buffer arithmetic — the
per-cell obligation shape of a sequential gemm kernel: accumulate
`W[c*K+k] * x[r*K+k]` for k = 0..K-1 (spec's fold AND multiplication order;
Float32 `*` is commutative — `FloatLemmas.float32_mul_comm` — but `+` order
is fixed), then add `b[c]`. -/
@[grind] theorem linearSpecAt_eq [Context α] {B K N : Nat} (x w b : Array α)
    {i : Nat} (hi : i < B * N) (hN : 0 < N) :
    linearSpecAt (α := α) B K N x w b i
      = dotAcc (fun k => w[(i % N) * K + k]!) (fun k => x[(i / N) * K + k]!) K
        + b[i % N]! := by
  have hr : i / N < B := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)
  have hc : i % N < N := Nat.mod_lt _ hN
  rw [linearSpecAt, at2_linearLeading _ _ _ hr hc, at1_toVec _ hc]
  congr 1
  exact dotAcc_congr (fun k hk => at2_toMatrix w hc hk)
                     (fun k hk => at2_toMatrix x hr hk)

/-! ## 4-D buffer↔tensor identification (reduction-family contracts)

Row-major identification of a flat CUDA buffer with a rank-4 spec tensor,
the `toMatrix`/`at2` analogue used by the `global_reduction` family
(e.g. Frobenius-norm normalize at shape 112×64×512×512). Definitional
wiring only: the fold-unfolding lemmas that make these provable by a
kernel loop invariant are future work. -/

/-- Rank-4 row-major view of a flat buffer:
entry `(i,j,k,l)` is `xs[((i*b + j)*c + k)*d + l]!`. -/
def toTensor4 [Inhabited α] (a b c d : Nat) (xs : Array α) :
    Tensor α (.dim a (.dim b (.dim c (.dim d .scalar)))) :=
  Tensor.dim fun i => Tensor.dim fun j => Tensor.dim fun k => Tensor.dim fun l =>
    Tensor.scalar xs[((i.val * b + j.val) * c + k.val) * d + l.val]!

/-- Total rank-4 accessor (`default` off the grid), `Nat`-indexed so kernel
contracts can use it without `Fin` bookkeeping. -/
def at4 [Inhabited α] {a b c d : Nat}
    (t : Tensor α (.dim a (.dim b (.dim c (.dim d .scalar)))))
    (i j k l : Nat) : α :=
  if h : i < a ∧ j < b ∧ k < c ∧ l < d then
    Tensor.item
      (Spec.get (Spec.get (Spec.get (Spec.get t ⟨i, h.1⟩) ⟨j, h.2.1⟩)
        ⟨k, h.2.2.1⟩) ⟨l, h.2.2.2⟩)
  else default

@[grind] theorem at4_toTensor4 [Inhabited α] {a b c d : Nat} (xs : Array α)
    {i j k l : Nat} (hi : i < a) (hj : j < b) (hk : k < c) (hl : l < d) :
    at4 (toTensor4 (α := α) a b c d xs) i j k l
      = xs[((i * b + j) * c + k) * d + l]! := by
  simp [at4, toTensor4, Spec.get_dim, hi, hj, hk, hl]

/-! ## Reduction-family machinery

Bridges from the tensor-level reduction specs (`Tensor.sumSpec`,
`Tensor.reduceSum/reduceMean`, stable softmax) down to sequential Nat-indexed
accumulators — the loop-invariant shapes of a reduction kernel. As with
`dotAcc`, Float32 `+`/`max` are order-sensitive, so the accumulator ORDER is
part of the spec: `accFold g init k` applies indices `0,1,…,k-1` with the
LAST index applied LAST, exactly as a counting-up kernel loop does. -/

/-- Generic k-step prefix fold: indices `[0, k)` in increasing order. -/
def accFold {β : Type} (g : β → Nat → β) (init : β) : Nat → β
  | 0 => init
  | k + 1 => g (accFold g init k) k

@[grind] theorem accFold_zero {β : Type} (g : β → Nat → β) (init : β) :
    accFold g init 0 = init := rfl

@[grind] theorem accFold_succ {β : Type} (g : β → Nat → β) (init : β) (k : Nat) :
    accFold g init (k + 1) = g (accFold g init k) k := rfl

theorem accFold_congr {β : Type} {g g' : β → Nat → β} {init : β} {k : Nat}
    (h : ∀ a j, j < k → g a j = g' a j) :
    accFold g init k = accFold g' init k := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [accFold_succ, accFold_succ,
        ih (fun a j hj => h a j (Nat.lt_succ_of_lt hj)),
        h _ k (Nat.lt_succ_self k)]

/-- Consuming the first step of a prefix fold. -/
theorem accFold_shift {β : Type} (g : β → Nat → β) (acc : β) (m : Nat) :
    accFold g acc (m + 1) = accFold (fun a k => g a (k + 1)) (g acc 0) m := by
  induction m with
  | zero => rfl
  | succ m ih => rw [accFold_succ, ih]; rfl

/-- Splitting a prefix fold: `[0, p+q)` is `[0, p)` then `[p, p+q)`. -/
theorem accFold_add {β : Type} (g : β → Nat → β) (init : β) (p q : Nat) :
    accFold g init (p + q)
      = accFold (fun a k => g a (p + k)) (accFold g init p) q := by
  induction q with
  | zero => rfl
  | succ q ih => rw [← Nat.add_assoc, accFold_succ, ih, accFold_succ]

/-- Row-major nesting: a fold over `[0, m*n)` is `m` nested folds of `n`. -/
theorem accFold_nest {β : Type} (g : β → Nat → β) (init : β) (m n : Nat) :
    accFold g init (m * n)
      = accFold (fun a i => accFold (fun b k => g b (i * n + k)) a n) init m := by
  induction m with
  | zero => rw [Nat.zero_mul]; rfl
  | succ m ih =>
      rw [Nat.succ_mul, accFold_add, ih, accFold_succ]

/-- Scalar-shaped fold step. -/
private theorem tensorFoldl_scalar {β : Type} [Inhabited α] (f : β → α → β)
    (acc : β) (t : Tensor α .scalar) :
    Tensor.tensorFoldlSpec f acc t = f acc t.item := by
  cases t with
  | scalar v => simp [Tensor.tensorFoldlSpec, Tensor.item]

/-- The counting-up `go` loop of `tensorFoldlSpec` is a prefix fold over the
suffix `[i, n)`. `u` is any total extension of the per-slice step. -/
private theorem tensorFoldl_go_eq {β : Type} (f : β → α → β) {n : Nat}
    {s : Shape} (values : Fin n → Tensor α s) (u : β → Nat → β)
    (hu : ∀ acc k (hk : k < n),
      u acc k = Tensor.tensorFoldlSpec f acc (values ⟨k, hk⟩)) :
    ∀ (d i : Nat), n ≤ i + d → ∀ acc,
      Tensor.tensorFoldlSpec.go f n s values i acc
        = accFold (fun a k => u a (i + k)) acc (n - i) := by
  intro d
  induction d with
  | zero =>
      intro i hi acc
      rw [Tensor.tensorFoldlSpec.go]
      rw [dif_neg (by omega), Nat.sub_eq_zero_of_le (by omega), accFold_zero]
  | succ d ih =>
      intro i hi acc
      rw [Tensor.tensorFoldlSpec.go]
      by_cases h : i < n
      · rw [dif_pos h, ih (i + 1) (by omega), ← hu acc i h]
        have hn : n - i = (n - (i + 1)) + 1 := by omega
        rw [hn, accFold_shift]
        exact (accFold_congr (fun a j _ => by
          rw [Nat.add_comm j 1, ← Nat.add_assoc])).symm
      · rw [dif_neg h, Nat.sub_eq_zero_of_le (by omega), accFold_zero]

/-- Full-tensor left fold over an outer dimension, as a prefix fold. -/
private theorem tensorFoldl_dim {β : Type} (f : β → α → β) (init : β)
    {n : Nat} {s : Shape} (values : Fin n → Tensor α s) (u : β → Nat → β)
    (hu : ∀ acc k (hk : k < n),
      u acc k = Tensor.tensorFoldlSpec f acc (values ⟨k, hk⟩)) :
    Tensor.tensorFoldlSpec f init (Tensor.dim values) = accFold u init n := by
  have harm : Tensor.tensorFoldlSpec f init (Tensor.dim values)
      = Tensor.tensorFoldlSpec.go f n s values 0 init := by
    simp [Tensor.tensorFoldlSpec]
  rw [harm, tensorFoldl_go_eq f values u hu n 0 (by omega) init, Nat.sub_zero]
  exact accFold_congr (fun a j _ => by rw [Nat.zero_add])

/-- k-step running-sum accumulator (a kernel's `acc = 0; acc += f k` loop):
NOTE the spec's fold genuinely starts at `0` and adds — `0 + f 0` is the
first value, exactly like the kernel's accumulator. -/
def sumAcc [Add α] [Zero α] (f : Nat → α) (k : Nat) : α :=
  accFold (fun a j => a + f j) 0 k

@[grind] theorem sumAcc_zero [Add α] [Zero α] (f : Nat → α) :
    sumAcc f 0 = 0 := rfl

@[grind] theorem sumAcc_succ [Add α] [Zero α] (f : Nat → α) (k : Nat) :
    sumAcc f (k + 1) = sumAcc f k + f k := rfl

theorem sumAcc_congr [Add α] [Zero α] {f f' : Nat → α} {k : Nat}
    (h : ∀ j < k, f j = f' j) : sumAcc f k = sumAcc f' k :=
  accFold_congr (fun a j hj => by rw [h j hj])

/-- k-step running-max accumulator seeded with `m0` (a kernel's
`m = m0; m = max(m, f k)` loop over `[0, k)`). -/
def maxAcc [Max α] (m0 : α) (f : Nat → α) (k : Nat) : α :=
  accFold (fun a j => max a (f j)) m0 k

@[grind] theorem maxAcc_zero [Max α] (m0 : α) (f : Nat → α) :
    maxAcc m0 f 0 = m0 := rfl

@[grind] theorem maxAcc_succ [Max α] (m0 : α) (f : Nat → α) (k : Nat) :
    maxAcc m0 f (k + 1) = max (maxAcc m0 f k) (f k) := rfl

theorem maxAcc_congr [Max α] {m0 : α} {f f' : Nat → α} {k : Nat}
    (h : ∀ j < k, f j = f' j) : maxAcc m0 f k = maxAcc m0 f' k :=
  accFold_congr (fun a j hj => by rw [h j hj])

/-- `sumSpec` of a vector is the sequential running sum of its entries. -/
theorem sumSpec_vec [Inhabited α] [Add α] [Zero α] {n : Nat}
    (t : Tensor α (.dim n .scalar)) :
    Tensor.sumSpec t = sumAcc (fun k => at1 t k) n := by
  cases t with
  | dim values =>
      show Tensor.tensorFoldlSpec (· + ·) 0 (Tensor.dim values) = _
      rw [tensorFoldl_dim (· + ·) 0 values
            (fun a k => a + at1 (Tensor.dim values) k)
            (fun acc k hk => by
              rw [tensorFoldl_scalar]
              simp [at1, hk, Tensor.getScalar_dim_entry])]
      rfl

/-- Reducing axis 1 of an `m×n` tensor with `sumSpec`: entry `r` is the
running sum of row `r`. -/
theorem at1_reduceSum1 [Inhabited α] [Add α] [Zero α] {m n : Nat}
    (t : Tensor α (.dim m (.dim n .scalar)))
    (h : Shape.NonemptyAxis 1 (.dim m (.dim n .scalar))) {r : Nat} (hr : r < m) :
    at1 (Tensor.reduceSum 1 t h) r = sumAcc (fun k => at2 t r k) n := by
  cases t with
  | dim rows =>
      show at1 (Tensor.Internal.reduceDimCore Tensor.sumSpec _ 1 (Tensor.dim rows)) r = _
      rw [Tensor.Internal.reduceDimCore_dim_succ]
      have hrow : ∀ idx : Fin m,
          Tensor.Internal.reduceDimCore Tensor.sumSpec (.dim n .scalar) 0 (rows idx)
            = Tensor.scalar (Tensor.sumSpec (rows idx)) := fun idx => by
        rw [Tensor.Internal.reduceDimCore_dim_zero,
            Tensor.Internal.reduceOuterAxis_vector]
      simp only [hrow, at1, dif_pos hr, Tensor.getScalar_dim_entry, Tensor.item]
      rw [sumSpec_vec]
      exact sumAcc_congr (fun j _ => (at2_dim rows hr j).symm)

/-- Reducing axis 1 with `reduceMean`: the running row sum divided by the
row length (in the spec's cast and division). -/
theorem at1_reduceMean1 [Context α] {m n : Nat}
    (t : Tensor α (.dim m (.dim n .scalar)))
    (h : Shape.NonemptyAxis 1 (.dim m (.dim n .scalar))) {r : Nat} (hr : r < m) :
    at1 (Tensor.reduceMean 1 t h) r
      = sumAcc (fun k => at2 t r k) n / (n : α) := by
  show at1 (Spec.Tensor.mapSpec _ (Tensor.reduceSum 1 t h)) r = _
  rw [at1_mapSpec _ _ hr, at1_reduceSum1 t h hr]
  simp [Shape.axisSize_succ, Shape.axisSize_zero]

/-- Entry of the row-major flatten of a vector. -/
private theorem get_flatten_vec [Inhabited α] {m : Nat}
    (values : Fin m → Tensor α .scalar) (i : Fin (Shape.size (.dim m .scalar)))
    (him : i.val < m) :
    Spec.get (Tensor.flattenSpec (Tensor.dim values)) i
      = values ⟨i.val, him⟩ := by
  cases hv : values ⟨i.val, him⟩ with
  | scalar v =>
      simp only [Tensor.flattenSpec]
      rw [Spec.get_dim]
      simp only [show Shape.size (.scalar) = 1 from rfl, Nat.div_one, Nat.mod_one]
      rw [dif_pos him, dif_pos Nat.zero_lt_one, hv]
      simp only [Tensor.flattenSpec]
      simp

/-- Canonical size witness for the `[m] → [m,1]` keepdim reshape. Module
references must pass THIS term (not a bare `rfl`, which elaborates at the
homogeneous type and then defeats syntactic rewriting with
`at2_reshape_col`). -/
theorem size_col (m : Nat) :
    Shape.size (.dim m .scalar) = Shape.size (.dim m (.dim 1 .scalar)) := rfl

/-- Transporting a flat vector along a length equality relabels the index. -/
private theorem get_cast {p q : Nat} (e : p = q) (T : Tensor α (.dim p .scalar))
    (i : Fin q) :
    Spec.get (e ▸ T : Tensor α (.dim q .scalar)) i
      = Spec.get T ⟨i.val, by omega⟩ := by
  subst e; rfl

/-- Entry `(r, c)` of a rank-2 tensor is flat entry `r*n + c` of its
row-major flatten. -/
private theorem get2_eq_get_flatten [Inhabited α] {m n : Nat}
    (rows : Fin m → Tensor α (.dim n .scalar))
    {r c : Nat} (hr : r < m) (hc : c < n)
    (hb : r * n + c < Shape.size (.dim m (.dim n .scalar))) :
    Spec.get2 (Tensor.dim rows) ⟨r, hr⟩ ⟨c, hc⟩
      = (Spec.get (Tensor.flattenSpec (Tensor.dim rows)) ⟨r * n + c, hb⟩).item := by
  have hsz : Shape.size (.dim n .scalar) = n * 1 := rfl
  have hdiv : (r * n + c) / Shape.size (.dim n .scalar) = r := by
    rw [hsz, Nat.mul_one]
    rw [Nat.mul_comm r n, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hc,
      Nat.add_zero]
  have hmod : (r * n + c) % Shape.size (.dim n .scalar) = c := by
    rw [hsz, Nat.mul_one, Nat.mul_comm r n, Nat.mul_add_mod]
    exact Nat.mod_eq_of_lt hc
  have hc' : c < Shape.size (.dim n .scalar) := by
    have hsz1 : Shape.size (.dim n .scalar) = n * 1 := rfl
    omega
  simp only [Tensor.flattenSpec]
  rw [Spec.get_dim]
  simp only [hdiv, hmod]
  rw [dif_pos hr]
  cases hfr : Tensor.flattenSpec (rows ⟨r, hr⟩) with
  | dim g =>
      simp only [dif_pos hc']
      have hentry : g ⟨c, hc'⟩
          = Spec.get (Tensor.flattenSpec (rows ⟨r, hr⟩)) ⟨c, hc'⟩ := by
        rw [hfr, Spec.get_dim]
      rw [hentry]
      cases hrow : rows ⟨r, hr⟩ with
      | dim cols =>
          rw [get_flatten_vec cols _ hc]
          simp only [Spec.get2, Spec.get_dim, hrow, Tensor.item]
          cases hcc : cols ⟨c, hc⟩ with
          | scalar v => simp [hcc]

/-- Entry `(r, 0)` of a `[m] → [m,1]` reshape is entry `r` of the vector. -/
theorem at2_reshape_col [Inhabited α] {m : Nat} (t : Tensor α (.dim m .scalar))
    (h : Shape.size (.dim m .scalar) = Shape.size (.dim m (.dim 1 .scalar)))
    {r : Nat} (hr : r < m) :
    at2 (Tensor.reshapeSpec (s₂ := .dim m (.dim 1 .scalar)) t h) r 0
      = at1 t r := by
  have h01 : (0 : Nat) < 1 := Nat.zero_lt_one
  have hb : r * 1 + 0 < Shape.size (.dim m (.dim 1 .scalar)) := by
    have hsz : Shape.size (.dim m (.dim 1 .scalar)) = m * (1 * 1) := rfl
    omega
  cases hR : Tensor.reshapeSpec (s₂ := .dim m (.dim 1 .scalar)) t h with
  | dim Rrows =>
      have hsplit : at2 (Tensor.dim Rrows) r 0
          = Spec.get2 (Tensor.dim Rrows) ⟨r, hr⟩ ⟨0, h01⟩ := by
        simp [at2, hr]
      rw [hsplit, get2_eq_get_flatten Rrows hr h01 hb, ← hR,
          Tensor.flatten_reshapeSpec t h]
      rw [get_cast h (Tensor.flattenSpec t) ⟨r * 1 + 0, by
        have hsz : Shape.size (.dim m (.dim 1 .scalar)) = m * (1 * 1) := rfl
        omega⟩]
      cases t with
      | dim values =>
          rw [get_flatten_vec values _ (by omega : (r * 1 + 0 : Nat) < m)]
          have hidx : (⟨r * 1 + 0, by omega⟩ : Fin m) = ⟨r, hr⟩ :=
            Fin.ext (by show r * 1 + 0 = r; omega)
          rw [hidx]
          simp [at1, hr]

/-- Broadcasting a length-1 vector along its only axis reads entry 0. -/
private theorem at1_broadcast1 [Inhabited α] {n : Nat}
    (cb : Shape.CanBroadcastTo (.dim 1 .scalar) (.dim n .scalar))
    (t : Tensor α (.dim 1 .scalar)) {c : Nat} (hc : c < n) :
    at1 (Tensor.broadcastTo cb t) c = at1 t 0 := by
  cases t with
  | dim values =>
      cases cb with
      | dim_eq tail =>
          cases tail
          simp only [Tensor.broadcastTo, at1, dif_pos hc, dif_pos Nat.zero_lt_one]
          rw [show (⟨c, hc⟩ : Fin 1) = 0 from Fin.ext (by omega)]
          rfl
      | dim_1_to_n tail =>
          cases tail
          simp [Tensor.broadcastTo, at1, hc]
      | expand_dims tail => cases tail

/-- Broadcasting an `m×1` column across `n` columns reads column 0. -/
theorem at2_broadcast_col [Inhabited α] {m n : Nat}
    (cb : Shape.CanBroadcastTo (.dim m (.dim 1 .scalar)) (.dim m (.dim n .scalar)))
    (t : Tensor α (.dim m (.dim 1 .scalar))) {r c : Nat} (hr : r < m) (hc : c < n) :
    at2 (Tensor.broadcastTo cb t) r c = at2 t r 0 := by
  cases t with
  | dim rows =>
      cases cb with
      | dim_eq tail =>
          simp only [Tensor.broadcastTo]
          rw [at2_dim _ hr, at2_dim rows hr, at1_broadcast1 tail _ hc]
      | dim_1_to_n tail =>
          simp only [Tensor.broadcastTo]
          rw [at2_dim _ hr, at2_dim rows hr]
          rw [show (⟨r, hr⟩ : Fin 1) = 0 from Fin.ext (by omega),
              at1_broadcast1 tail _ hc]
      | expand_dims tail =>
          cases tail with
          | dim_eq t2 => cases t2
          | dim_1_to_n t2 => cases t2
          | expand_dims t2 => cases t2

/-! ## Stable-softmax bridges (rowwise max + shifted-exp sum) -/

/-- A `Fin`-fold over `finRange` is the prefix fold of its Nat-step. -/
private theorem foldl_finRange_eq_accFold {β : Type} (g : β → Nat → β)
    (init : β) (n : Nat) :
    (List.finRange n).foldl (fun acc k => g acc k.val) init
      = accFold g init n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [List.finRange_succ_last, List.foldl_append, List.foldl_map]
      simp only [Fin.val_castSucc, Fin.val_last, List.foldl_cons, List.foldl_nil]
      rw [ih]
      rfl

/-- Entry of a replicated scalar. -/
theorem at1_replicate [Inhabited α] {n : Nat} (v : Tensor α .scalar)
    {k : Nat} (hk : k < n) :
    at1 (Spec.replicate (s := .dim n .scalar) v) k = v.item := by
  cases v with
  | scalar x =>
      simp [Spec.replicate, at1, hk, Tensor.getScalar_dim_entry, Tensor.item]

/-- The stable softmax's row max is the sequential running max seeded with
the row's FIRST entry — note the spec folds over ALL indices `0..n`, so the
first entry participates twice (`max t₀ t₀` first), exactly like a kernel's
`m = x[row]; for k: m = max(m, x[row+k])` loop. -/
theorem maxVec_item [Context α] {n : Nat} (t : Tensor α (.dim (n + 1) .scalar)) :
    (Activation.maxVecSpec t).item
      = maxAcc (at1 t 0) (fun k => at1 t k) (n + 1) := by
  cases t with
  | dim values =>
      simp only [Activation.maxVecSpec]
      have hitem : ∀ (a : α), (Tensor.scalar a).item = a := fun _ => rfl
      rw [hitem]
      rw [List.foldl_ext
            (fun acc (i : Fin (n + 1)) => max acc (Tensor.item (values i)))
            (fun acc (i : Fin (n + 1)) => max acc (at1 (Tensor.dim values) i.val))
            (H := fun acc i _ => by simp [at1, i.isLt]),
          foldl_finRange_eq_accFold
            (fun acc k => max acc (at1 (Tensor.dim values) k))]
      have h0 : Tensor.item (values ⟨0, Nat.succ_pos n⟩)
          = at1 (Tensor.dim values) 0 := by
        simp [at1, Nat.succ_pos n]
      rw [h0]
      rfl

/-- Rowwise unfolding of the stable softmax on a vector: entry `c` is
`exp (t_c − max) / Σ_k exp (t_k − max)`, with the sum in sequential order. -/
theorem at1_softmaxVec [Context α] {n : Nat} (t : Tensor α (.dim (n + 1) .scalar))
    {c : Nat} (hc : c < n + 1) :
    at1 (Activation.softmaxVecSpec t) c
      = MathFunctions.exp (at1 t c - (Activation.maxVecSpec t).item)
        / sumAcc (fun k =>
            MathFunctions.exp (at1 t k - (Activation.maxVecSpec t).item)) (n + 1) := by
  have hex : ∀ {k : Nat}, k < n + 1 →
      at1 (Activation.maxShiftedExpVecSpec t) k
        = MathFunctions.exp (at1 t k - (Activation.maxVecSpec t).item) := by
    intro k hk
    show at1 (Spec.Tensor.mapSpec MathFunctions.exp
      (Tensor.map2Spec (· - ·) t (Spec.replicate (Activation.maxVecSpec t)))) k = _
    rw [at1_mapSpec _ _ hk, at1_map2Spec _ _ _ hk, at1_replicate _ hk]
  show at1 (Tensor.map2Spec (· / ·) (Activation.maxShiftedExpVecSpec t)
      (Spec.replicate (Tensor.scalar (Tensor.sumSpec
        (Activation.maxShiftedExpVecSpec t))))) c = _
  rw [at1_map2Spec _ _ _ hc, at1_replicate _ hc, hex hc]
  show _ / (Tensor.scalar (Tensor.sumSpec (Activation.maxShiftedExpVecSpec t))).item = _
  rw [show (Tensor.scalar (Tensor.sumSpec (Activation.maxShiftedExpVecSpec t))).item
        = Tensor.sumSpec (Activation.maxShiftedExpVecSpec t) from rfl,
      sumSpec_vec]
  congr 1
  exact sumAcc_congr (fun k hk => hex hk)

/-- Rank-2 softmax along axis 1 is the innermost-axis softmax (the axis is
already innermost, so the permutation machinery is the identity). -/
theorem softmaxSpec_rank2 [Context α] {m n : Nat}
    (x : Tensor α (.dim m (.dim n .scalar))) :
    Activation.softmaxSpec (axis := 1) x
      = Activation.Internal.softmaxInnermostSpec x := rfl

/-- Entry `(r, c)` of the innermost-axis softmax of an `m×(n+1)` tensor is
the softmax-vector entry of row `r`. -/
theorem at2_softmaxInnermost [Context α] {m n : Nat}
    (rows : Fin m → Tensor α (.dim (n + 1) .scalar))
    {r c : Nat} (hr : r < m) (hc : c < n + 1) :
    at2 (Activation.Internal.softmaxInnermostSpec (Tensor.dim rows)) r c
      = at1 (Activation.softmaxVecSpec (rows ⟨r, hr⟩)) c := by
  show at2 (Tensor.dim (fun i => Activation.Internal.softmaxInnermostSpec (rows i))) r c = _
  rw [at2_dim _ hr]
  simp only [Activation.Internal.softmaxInnermostSpec]

/-- Fused rank-2 softmax bridge, stated over a PLAIN row length `n` (the
succ-form needed by the vector lemmas stays internal, where everything is
symbolic — applying succ-shaped lemmas at large literal lengths makes the
unifier evaluate the fold accumulators unarily). -/
theorem at2_softmax_rank2 [Context α] {m n : Nat} (hn : 0 < n)
    (rows : Fin m → Tensor α (.dim n .scalar)) {r c : Nat}
    (hr : r < m) (hc : c < n) :
    at2 (Activation.Internal.softmaxInnermostSpec (Tensor.dim rows)) r c
      = MathFunctions.exp (at1 (rows ⟨r, hr⟩) c
          - maxAcc (at1 (rows ⟨r, hr⟩) 0) (fun k => at1 (rows ⟨r, hr⟩) k) n)
        / sumAcc (fun k => MathFunctions.exp (at1 (rows ⟨r, hr⟩) k
            - maxAcc (at1 (rows ⟨r, hr⟩) 0)
                (fun j => at1 (rows ⟨r, hr⟩) j) n)) n := by
  obtain ⟨n', rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
  rw [at2_softmaxInnermost rows hr hc, at1_softmaxVec _ hc, maxVec_item]

/-! ## Global-reduction (rank-4) bridges -/

private theorem get_map2Spec {n : Nat} {s : Shape} (f : α → α → α)
    (t u : Tensor α (.dim n s)) (i : Fin n) :
    Spec.get (Tensor.map2Spec f t u) i
      = Tensor.map2Spec f (Spec.get t i) (Spec.get u i) := by
  cases t; cases u; rfl

private theorem item_map2Spec (f : α → α → α) (t u : Tensor α .scalar) :
    (Tensor.map2Spec f t u).item = f t.item u.item := by
  cases t; cases u; rfl

theorem item_mapSpec (f : α → α) (t : Tensor α .scalar) :
    (Spec.Tensor.mapSpec f t).item = f t.item := by
  cases t; rfl

theorem at4_map2Spec [Inhabited α] {a b c d : Nat} (f : α → α → α)
    (t u : Tensor α (.dim a (.dim b (.dim c (.dim d .scalar)))))
    {i j k l : Nat} (hi : i < a) (hj : j < b) (hk : k < c) (hl : l < d) :
    at4 (Tensor.map2Spec f t u) i j k l = f (at4 t i j k l) (at4 u i j k l) := by
  simp only [at4, dif_pos (⟨hi, hj, hk, hl⟩ : _ ∧ _ ∧ _ ∧ _)]
  rw [get_map2Spec, get_map2Spec, get_map2Spec, get_map2Spec, item_map2Spec]

theorem at4_broadcast_scalar [Inhabited α] {a b c d : Nat}
    (cb : Shape.CanBroadcastTo .scalar (.dim a (.dim b (.dim c (.dim d .scalar)))))
    (v : Tensor α .scalar) {i j k l : Nat}
    (hi : i < a) (hj : j < b) (hk : k < c) (hl : l < d) :
    at4 (Tensor.broadcastTo cb v) i j k l = v.item := by
  cases cb with
  | expand_dims t1 =>
    cases t1 with
    | expand_dims t2 =>
      cases t2 with
      | expand_dims t3 =>
        cases t3 with
        | expand_dims t4 =>
          cases t4 with
          | scalar =>
              cases v with
              | scalar w =>
                  simp [Tensor.broadcastTo, at4, hi, hj, hk, hl,
                    Spec.get_dim, Tensor.item]

/-- `sumSpec` of a rank-4 coordinatewise-generated tensor is the sequential
running sum over the row-major flat index — the loop-invariant shape of a
single global-reduction loop. -/
theorem sumSpec_gen4 [Inhabited α] [Add α] [Zero α]
    (g : Nat → α) (a b c d : Nat) :
    Tensor.sumSpec (Tensor.dim (fun i : Fin a => Tensor.dim (fun j : Fin b =>
        Tensor.dim (fun k : Fin c => Tensor.dim (fun l : Fin d =>
          Tensor.scalar (g (((i.val * b + j.val) * c + k.val) * d + l.val)))))))
      = sumAcc (fun p => g p) (a * b * c * d) := by
  have h4 : ∀ (p : Nat) (acc : α),
      Tensor.tensorFoldlSpec (· + ·) acc (Tensor.dim (fun l : Fin d =>
          Tensor.scalar (g (p * d + l.val))))
        = accFold (fun a' l => a' + g (p * d + l)) acc d := fun p acc => by
    exact tensorFoldl_dim _ _ _ _ (fun acc' l hl => by
      rw [tensorFoldl_scalar]; rfl)
  have h3 : ∀ (q : Nat) (acc : α),
      Tensor.tensorFoldlSpec (· + ·) acc (Tensor.dim (fun k : Fin c =>
          Tensor.dim (fun l : Fin d =>
            Tensor.scalar (g ((q * c + k.val) * d + l.val)))))
        = accFold (fun a' k =>
            accFold (fun a'' l => a'' + g ((q * c + k) * d + l)) a' d) acc c :=
    fun q acc => tensorFoldl_dim _ _ _ _ (fun acc' k hk => (h4 (q * c + k) acc').symm)
  have h2 : ∀ (r : Nat) (acc : α),
      Tensor.tensorFoldlSpec (· + ·) acc (Tensor.dim (fun j : Fin b =>
          Tensor.dim (fun k : Fin c => Tensor.dim (fun l : Fin d =>
            Tensor.scalar (g (((r * b + j.val) * c + k.val) * d + l.val))))))
        = accFold (fun a' j => accFold (fun a'' k =>
            accFold (fun a''' l => a''' + g (((r * b + j) * c + k) * d + l)) a'' d)
            a' c) acc b :=
    fun r acc => tensorFoldl_dim _ _ _ _ (fun acc' j hj => (h3 (r * b + j) acc').symm)
  have h1 : Tensor.sumSpec (Tensor.dim (fun i : Fin a => Tensor.dim (fun j : Fin b =>
        Tensor.dim (fun k : Fin c => Tensor.dim (fun l : Fin d =>
          Tensor.scalar (g (((i.val * b + j.val) * c + k.val) * d + l.val)))))))
      = accFold (fun a' i => accFold (fun a'' j => accFold (fun a''' k =>
          accFold (fun a'''' l => a'''' + g (((i * b + j) * c + k) * d + l)) a''' d)
          a'' c) a' b) 0 a :=
    tensorFoldl_dim _ _ _ _ (fun acc' i hi => (h2 i acc').symm)
  rw [h1, show sumAcc (fun p => g p) (a * b * c * d)
        = accFold (fun t p => t + g p) 0 (a * b * c * d) from rfl,
      accFold_nest _ _ (a * b * c) d,
      accFold_nest _ _ (a * b) c,
      accFold_nest _ _ a b]

end KernelValidation.IndexedSpecs
