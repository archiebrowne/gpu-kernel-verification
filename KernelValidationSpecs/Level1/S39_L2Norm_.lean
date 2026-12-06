/-
  [SPEC-MODULE: problem=39_L2Norm_ level=1 shape=32768x65535
   op-chain=mul_elem(x,x); reduce_sum(axis=1); sqrt; reshape; inv; broadcast; mul_elem]

  HAND-WRITTEN reduction-family spec module (the generator script has no
  reduction templates yet). Same obligations as generated modules:

  - `fxGraph`  : validated import of the problem's PyTorch fx graph
    (`x / ‖x‖₂ rowwise, keepdim`; the importer decomposes `torch.norm(p=2,
    dim=1)` into `mul_elem(x,x); reduce_sum; sqrt`, the keepdim into
    `reshape`, and the divide into `inv` + `mul_elem` — the reference
    mirrors the imported graph, node for node);
  - `Scalar`   : the kernel dtype (core `Float32`);
  - `reference`: the tensor-level semantics built from TorchLean's own
    `mulSpec`, `reduceSum`, `sqrtSpec`, `reshapeSpec`, `invSpec`,
    `broadcastTo`;
  - `graph_denotes_reference` : the machine-checked equivalence proof.

  RISKY SHAPE for the campaign: rowwise sum of squares (65535 elements/row)
  before a broadcast normalize — the two-pass/shared-memory reduction
  temptation. The rowwise fold order is part of the spec (Float32 addition
  is order-exact). The kernel contract is `out[i]! = specAt x i` (below); no fold-unfolding lemmas exist yet, so the Lean semantic axis is exploratory.
-/
import KernelValidation.FxImport
import KernelValidation.Float32Context
import KernelValidation.FloatLemmas
import KernelValidation.IndexedSpecs
import NN.IR.Semantics

namespace KVSpec.L1.S39_L2Norm_

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR

#import_fx_graph fxGraph from "KernelBenchIR/level1/39_L2Norm_.fxir.json"

/-- Kernel dtype. Fixed at core `Float32` for CUDA `float` kernels. -/
abbrev Scalar := Float32

/-- The traced input/output shape: 32768 rows of 65535 elements. -/
def ioShape : Shape := .dim 32768 (.dim 65535 .scalar)

/-- Axis 1 of the input has positive extent (65535 > 0): the evidence the
rowwise sum requires. The payload is a `Prop`, so proof irrelevance makes
any witness definitionally interchangeable. -/
def rowAxis : Shape.NonemptyAxis 1 (.dim 32768 (.dim 65535 .scalar)) :=
  ((Shape.nonemptyAxis? 1 (.dim 32768 (.dim 65535 .scalar))).get rfl).down

/-- Broadcast witness `[32768,1] → [32768,65535]`, from the same decision
procedure the evaluator uses. -/
def rowBroadcast :
    Shape.CanBroadcastTo (.dim 32768 (.dim 1 .scalar)) (.dim 32768 (.dim 65535 .scalar)) :=
  (OpContracts.mkCanBroadcastTo? (.dim 32768 (.dim 1 .scalar))
      (.dim 32768 (.dim 65535 .scalar))).get rfl

/-- Tensor-level PyTorch semantics of the imported graph, node for node:
`out = x * broadcast((sqrt (Σ_row x⊙x))⁻¹)`. The rowwise fold order and the
`inv`-then-`mul` factoring are part of the spec (Float32 arithmetic is
order-exact). -/
def reference (x : Tensor Scalar ioShape) : Tensor Scalar ioShape :=
  let sq : Tensor Scalar (.dim 32768 (.dim 65535 .scalar)) := Tensor.mulSpec x x
  let s : Tensor Scalar (.dim 32768 .scalar) := Tensor.reduceSum 1 sq rowAxis
  let n : Tensor Scalar (.dim 32768 .scalar) := Tensor.sqrtSpec s
  let r : Tensor Scalar (.dim 32768 (.dim 1 .scalar)) :=
    Tensor.reshapeSpec (s₁ := .dim 32768 .scalar) (s₂ := .dim 32768 (.dim 1 .scalar)) n (KernelValidation.IndexedSpecs.size_col 32768)
  let i : Tensor Scalar (.dim 32768 (.dim 1 .scalar)) := Tensor.invSpec r
  let b : Tensor Scalar (.dim 32768 (.dim 65535 .scalar)) :=
    Tensor.broadcastTo rowBroadcast i
  Tensor.mulSpec x b

/-- Flat-buffer INDEXED contract spec (row-major, THROUGH `reference` — the
same constant the graph theorem proves about): `specAt x i` is output cell
`i` (row `i / 65535`, column `i % 65535`) of the rowwise L2 normalize on the
buffer viewed as a 32768×65535 matrix. `specAt_eq` below unfolds this to the sequential folds a kernel loop
invariant lands on. -/
@[grind]
def specAt (x : Array Scalar) (i : Nat) : Scalar :=
  KernelValidation.IndexedSpecs.at2
    (reference (KernelValidation.IndexedSpecs.toMatrix 32768 65535 x))
    (i / 65535) (i % 65535)

set_option maxRecDepth 8192 in
open KernelValidation.IndexedSpecs in
/-- In-range unfolding of `specAt` to sequential flat-buffer arithmetic — the
loop-invariant landing shape of an L2-normalize kernel: run the row's
sum-of-squares (`acc = sumAcc … k` after `k` iterations of
`acc = acc + x[row*65535+k] * x[row*65535+k]`), take the spec's clamped sqrt
(`sqrt (max acc 0)`), and multiply the cell by the reciprocal. Fold order and
factoring are part of the spec (Float32 is order-exact). -/
@[grind] theorem specAt_eq (x : Array Scalar) {i : Nat} (hi : i < 32768 * 65535) :
    specAt x i
      = x[i]!
        * (1 / MathFunctions.sqrt (Max.max
            (sumAcc (fun k =>
              x[(i / 65535) * 65535 + k]! * x[(i / 65535) * 65535 + k]!) 65535)
            0)) := by
  have hN : (0 : Nat) < 65535 := by omega
  have hr : i / 65535 < 32768 :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)
  have hc : i % 65535 < 65535 := Nat.mod_lt _ hN
  show at2 (reference (toMatrix 32768 65535 x)) (i / 65535) (i % 65535) = _
  simp only [reference, ioShape, Tensor.mulSpec, Tensor.sqrtSpec, Tensor.invSpec]
  rw [at2_map2Spec _ _ _ hr hc, at2_toMatrix x hr hc,
      at2_broadcast_col _ _ hr hc,
      at2_mapSpec _ _ hr Nat.zero_lt_one,
      at2_reshape_col _ _ hr,
      at1_mapSpec _ _ hr,
      at1_reduceSum1 _ _ hr,
      Nat.div_add_mod']
  have hsum : sumAcc (fun k => at2
      (Tensor.map2Spec (· * ·) (toMatrix 32768 65535 x) (toMatrix 32768 65535 x))
      (i / 65535) k) 65535
      = sumAcc (fun k =>
          x[(i / 65535) * 65535 + k]! * x[(i / 65535) * 65535 + k]!) 65535 :=
    sumAcc_congr (fun k hk => by
      rw [at2_map2Spec _ _ _ hr hk, at2_toMatrix x hr hk])
  rw [hsum]

/-- **Key theorem**: the imported PyTorch graph denotes `reference` —
unconditionally, at the kernel dtype. -/
theorem graph_denotes_reference (x : Tensor Scalar ioShape) :
    fxGraph.graph.denote (α := Scalar) (payload := {})
        (input := DVal.mk (α := Scalar) ioShape x) (outputId := fxGraph.outputId)
      = .ok (DVal.mk (α := Scalar) ioShape (reference x)) := by
  have hwf : fxGraph.graph.wellFormed = true := by
    simp +decide [Graph.wellFormed, Node.hasValidArity, Node.parentsBelow,
      OpKind.metadata]
  simp only [fxGraph] at hwf
  simp +decide [hwf, fxGraph, ioShape, reference, rowAxis, rowBroadcast,
    Shape.nonemptyAxis?, OpContracts.mkCanBroadcastTo?,
    Graph.denote, Graph.denoteAll, Graph.denoteAllFrom, Graph.evalAt,
    Graph.evalNode, Graph.normalizeNodeOutput, Graph.unaryParentId,
    Graph.binaryParentIds, unaryParent?, binaryParents?,
    Graph.getNode, Graph.getNode?, Graph.expectShape,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

#print axioms graph_denotes_reference

end KVSpec.L1.S39_L2Norm_
