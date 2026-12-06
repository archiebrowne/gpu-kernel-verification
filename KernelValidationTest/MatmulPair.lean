import KernelValidation.SpecFusion
import NN.IR.Semantics

/-!
# Test: PyTorch `torch.matmul(a, b)` ≡ `Spec.matMulSpec` — the multi-input path

This is the *multi-input* test (restored: it was removed when the TorchLean
upgrade dropped the n-ary `denoteWith` machinery, now reinstated in
`NN.IR.Semantics`). Every FX `placeholder` becomes an `.input` node, and
`Graph.denoteWith` feeds the k-th `.input` node (in id order) from
`inputs[k]` — the `FxGraph.inputIds` convention.

The shapes are deliberately asymmetric — `(3,4) @ (4,2)` — so a graph that
wired the two inputs into the wrong slots could not even typecheck as a
matmul, let alone denote the reference.

The proof uses the stepped-evaluation discipline of the generated spec
modules: one `rfl`-checked `Graph.evalAtWith` fact per node, folded with
`SpecFusion.denoteAllFromWith_step/_stop/denoteWith_of_denoteAllFrom` —
memory linear in graph size, and the `rfl`s also pin that the evaluator's
`matmul` node at empty leading shape IS `Spec.matMulSpec` definitionally.
-/

namespace KernelValidationTest.MatmulPair

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR
open KernelValidation.SpecFusion

#import_fx_graph mmFx from "KernelValidationTest/test-data/fxir/matmul_pair.fxir.json"

def sA : Shape := .dim 3 (.dim 4 .scalar)
def sB : Shape := .dim 4 (.dim 2 .scalar)
def sC : Shape := .dim 3 (.dim 2 .scalar)

/-- **Test**: the imported two-input PyTorch graph denotes `Spec.matMulSpec`,
for all inputs, in every scalar backend. -/
theorem mmFx_matches_reference {α : Type} [Context α]
    (a : Tensor α sA) (b : Tensor α sB) :
    mmFx.graph.denoteWith (α := α) (payload := {})
        (inputs := [DVal.mk (α := α) sA a, DVal.mk (α := α) sB b])
        (outputId := mmFx.outputId)
      = .ok (DVal.mk (α := α) sC (Spec.matMulSpec a b)) := by
  have hwf : mmFx.graph.wellFormed = true := by
    simp +decide [Graph.wellFormed, Node.hasValidArity, Node.parentsBelow]
  have h0 : mmFx.graph.evalAtWith (α := α) {}
      (mmFx.graph.inputLookup [DVal.mk (α := α) sA a, DVal.mk (α := α) sB b]) #[] 0
      = .ok (DVal.mk (α := α) sA a) := rfl
  have h1 : mmFx.graph.evalAtWith (α := α) {}
      (mmFx.graph.inputLookup [DVal.mk (α := α) sA a, DVal.mk (α := α) sB b])
      #[DVal.mk (α := α) sA a] 1
      = .ok (DVal.mk (α := α) sB b) := rfl
  have h2 : mmFx.graph.evalAtWith (α := α) {}
      (mmFx.graph.inputLookup [DVal.mk (α := α) sA a, DVal.mk (α := α) sB b])
      #[DVal.mk (α := α) sA a, DVal.mk (α := α) sB b] 2
      = .ok (DVal.mk (α := α) sC (Spec.matMulSpec a b)) := rfl
  have s0 := denoteAllFromWith_step (by decide) h0
  have s1 := denoteAllFromWith_step (by decide) h1
  have s2 := denoteAllFromWith_step (by decide) h2
  have s3 : mmFx.graph.denoteAllFromWith (α := α) {}
      (mmFx.graph.inputLookup [DVal.mk (α := α) sA a, DVal.mk (α := α) sB b]) 3
      #[DVal.mk (α := α) sA a, DVal.mk (α := α) sB b, DVal.mk (α := α) sC (Spec.matMulSpec a b)]
      = .ok #[DVal.mk (α := α) sA a, DVal.mk (α := α) sB b, DVal.mk (α := α) sC (Spec.matMulSpec a b)] :=
    denoteAllFromWith_stop (by decide)
  exact denoteWith_of_denoteAllFrom hwf (s0.trans (s1.trans (s2.trans s3))) rfl

end KernelValidationTest.MatmulPair
