import KernelValidation.FxImport
import NN.IR.Semantics

/-!
# Test: PyTorch ReLU ≡ TorchLean `Activation.reluSpec`

`KernelValidationTest/test-data/pytorch/relu.py` (genuine PyTorch) → `KernelValidationTest/test-data/fxir/relu.fxir.json`
(FX static analyzer) → `#import_fx_graph` (validated IR import) → proof that
the imported graph denotes TorchLean's reference ReLU on every input, in
every scalar backend. Elaborating this file *is* the test.
-/

namespace KernelValidationTest.ReLU

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR

#import_fx_graph reluFx from "KernelValidationTest/test-data/fxir/relu.fxir.json"

def ioShape : Shape := .dim 16 (.dim 256 .scalar)

/-- The TorchLean reference implementation of the kernel. -/
def reference {α : Type} [Context α] (x : Tensor α ioShape) : Tensor α ioShape :=
  Activation.reluSpec (α := α) x

/-- **Test**: the imported PyTorch graph is semantically equivalent to the
TorchLean reference. -/
theorem reluFx_matches_reference
    {α : Type} [Context α] [DecidableEq Shape] (x : Tensor α ioShape) :
    reluFx.graph.denote (α := α) (payload := {})
        (input := DVal.mk (α := α) ioShape x) (outputId := reluFx.outputId)
      = .ok (DVal.mk (α := α) ioShape (reference x)) := by
  -- `Array.all`'s loop is wf-recursion, so the kernel cannot decide
  -- `wellFormed` directly; simp over the literal graph does.
  have hwf : reluFx.graph.wellFormed = true := by
    simp +decide [Graph.wellFormed, Node.hasValidArity, Node.parentsBelow]
  simp only [reluFx] at hwf
  simp +decide [hwf, reluFx, ioShape, reference,
    Graph.normalizeNodeOutput,
    Graph.denote, Graph.denoteAll, Graph.denoteAllFrom, Graph.evalAt,
    Graph.evalNode, Graph.unaryParentId,
    unaryParent?, Graph.getNode, Graph.getNode?, Graph.expectShape,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

end KernelValidationTest.ReLU
