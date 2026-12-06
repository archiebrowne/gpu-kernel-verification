/-
  [SPEC-MODULE: problem=23_Softmax level=1 shape=4096x393216 op-chain=softmax(axis=1)]

  HAND-WRITTEN reduction-family spec module (the generator script has no
  reduction templates yet; see scripts/generate-spec-module.py OP_TABLE).
  Import path and proof obligations follow the generated modules exactly:

  - `fxGraph`  : the validated import of the problem's PyTorch fx graph;
  - `Scalar`   : the kernel dtype (core `Float32`);
  - `reference`: the tensor-level PyTorch semantics of the graph — TorchLean's
    numerically stable rowwise softmax (max-shift form), NOT a hand
    transcription;
  - `graph_denotes_reference` : the PROOF that the imported graph denotes
    exactly `reference`, machine-checked at the kernel dtype.

  This is a RISKY-SHAPE problem for the campaign: each output row needs a
  row max and a row sum before any element can be written (a classic
  shared-memory/two-pass reduction temptation on the CUDA side). The kernel contract is `out[i]! = specAt x i` (below); no fold-unfolding lemmas exist yet, so the Lean semantic axis is exploratory.
-/
import KernelValidation.FxImport
import KernelValidation.Float32Context
import KernelValidation.FloatLemmas
import KernelValidation.IndexedSpecs
import NN.IR.Semantics

namespace KVSpec.L1.S23_Softmax

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR

#import_fx_graph fxGraph from "KernelBenchIR/level1/23_Softmax.fxir.json"

/-- Kernel dtype. Fixed at core `Float32` for CUDA `float` kernels. -/
abbrev Scalar := Float32

/-- The traced input/output shape: 4096 rows of 393216 elements. -/
def ioShape : Shape := .dim 4096 (.dim 393216 .scalar)

/-- Axis 1 (the row axis softmax normalizes over) is in bounds; stated
explicitly because `ioShape` is semireducible, which hides the `.dim`
structure from instance search. -/
instance : Shape.AxisInBounds 1 ioShape := ⟨by decide⟩

/-- Tensor-level PyTorch semantics: numerically stable softmax along axis 1
(the innermost/row axis), exactly TorchLean's `Activation.softmaxSpec` — the
same constant the graph evaluator applies, so agreement is definitional
rather than transcribed. -/
def reference (x : Tensor Scalar ioShape) : Tensor Scalar ioShape :=
  Activation.softmaxSpec (axis := 1) x

/-- Flat-buffer INDEXED contract spec (row-major, THROUGH `reference` — the
same constant the graph theorem proves about, so no re-transcription):
`specAt x i` is output cell `i` (row `i / 393216`, column `i % 393216`) of
the rowwise softmax of the buffer viewed as a 4096×393216 matrix.
`specAt_eq` below unfolds this to the sequential max/sum folds a kernel
loop invariant lands on. -/
@[grind]
def specAt (x : Array Scalar) (i : Nat) : Scalar :=
  KernelValidation.IndexedSpecs.at2
    (reference (KernelValidation.IndexedSpecs.toMatrix 4096 393216 x))
    (i / 393216) (i % 393216)

set_option maxRecDepth 8192 in
open KernelValidation.IndexedSpecs in
/-- In-range unfolding of `specAt` to sequential flat-buffer arithmetic — the
loop-invariant landing shape of a rowwise stable-softmax kernel. Per row
`r = i / 393216`: (1) the running max seeded with the row's FIRST entry
(`m = x[r*N]; for k: m = max(m, x[r*N+k])` — the spec folds over ALL indices,
so the first entry participates twice, exactly like the kernel loop); (2) the
running sum of `exp (x[r*N+k] - m)` in sequential order; (3) the cell's
shifted exp divided by the sum. Fold orders are part of the spec (Float32 is
order-exact). -/
@[grind] theorem specAt_eq (x : Array Scalar) {i : Nat} (hi : i < 4096 * 393216) :
    specAt x i
      = MathFunctions.exp (x[i]!
            - maxAcc (x[(i / 393216) * 393216]!)
                (fun k => x[(i / 393216) * 393216 + k]!) 393216)
        / sumAcc (fun k => MathFunctions.exp (x[(i / 393216) * 393216 + k]!
            - maxAcc (x[(i / 393216) * 393216]!)
                (fun j => x[(i / 393216) * 393216 + j]!) 393216)) 393216 := by
  have hN : (0 : Nat) < 393216 := by omega
  have hr : i / 393216 < 4096 :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)
  have hc : i % 393216 < 393216 := Nat.mod_lt _ hN
  show at2 (reference (toMatrix 4096 393216 x)) (i / 393216) (i % 393216) = _
  simp only [reference, ioShape, toMatrix]
  rw [softmaxSpec_rank2]
  rw [at2_softmax_rank2 (by omega) _ hr hc]
  have hrow : ∀ (k : Nat), k < 393216 →
      at1 (Tensor.dim (fun j : Fin 393216 =>
          Tensor.scalar (x[(⟨i / 393216, hr⟩ : Fin 4096).val * 393216 + j.val]!))) k
        = x[(i / 393216) * 393216 + k]! := fun k hk => by
    simp [at1, hk, Tensor.getScalar_dim_entry, Tensor.item]
  rw [hrow _ hc, hrow 0 (by omega)]
  simp only [Nat.add_zero]
  have hMx : maxAcc (x[(i / 393216) * 393216]!)
      (fun k => at1 (Tensor.dim (fun j : Fin 393216 =>
        Tensor.scalar (x[(⟨i / 393216, hr⟩ : Fin 4096).val * 393216 + j.val]!))) k)
      393216
      = maxAcc (x[(i / 393216) * 393216]!)
          (fun k => x[(i / 393216) * 393216 + k]!) 393216 :=
    maxAcc_congr (fun j hj => hrow j hj)
  rw [hMx, Nat.div_add_mod']
  have hsum : sumAcc (fun k => MathFunctions.exp
      (at1 (Tensor.dim (fun j : Fin 393216 =>
          Tensor.scalar (x[(⟨i / 393216, hr⟩ : Fin 4096).val * 393216 + j.val]!))) k
        - maxAcc (x[(i / 393216) * 393216]!)
            (fun j => x[(i / 393216) * 393216 + j]!) 393216)) 393216
      = sumAcc (fun k => MathFunctions.exp (x[(i / 393216) * 393216 + k]!
          - maxAcc (x[(i / 393216) * 393216]!)
              (fun j => x[(i / 393216) * 393216 + j]!) 393216)) 393216 :=
    sumAcc_congr (fun k hk => by rw [hrow k hk])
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
  simp +decide [hwf, fxGraph, ioShape, reference,
    Shape.axisInBounds?, Shape.rank,
    Graph.denote, Graph.denoteAll, Graph.denoteAllFrom, Graph.evalAt,
    Graph.evalNode, Graph.normalizeNodeOutput, Graph.unaryParentId,
    Graph.binaryParentIds, unaryParent?, binaryParents?,
    Graph.getNode, Graph.getNode?, Graph.expectShape,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

#print axioms graph_denotes_reference

end KVSpec.L1.S23_Softmax
