import KernelValidation.FxImport
import NN.IR.Semantics

/-!
# Test: PyTorch Softmax (dim=-1) ≡ TorchLean `Activation.softmaxSpec`

`KernelValidationTest/test-data/pytorch/softmax.py` uses `dim=-1`; the importer normalizes it to the
last axis, where the IR evaluator applies the spec softmax directly. The
proof shows the imported graph denotes the reference on every input, in
every scalar backend.
-/

namespace KernelValidationTest.Softmax

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR

#import_fx_graph softmaxFx from "KernelValidationTest/test-data/fxir/softmax.fxir.json"

abbrev ioShape : Shape := .dim 16 (.dim 256 .scalar)

/-- The TorchLean reference implementation of the kernel (last-axis softmax). -/
def reference {α : Type} [Context α] (x : Tensor α ioShape) : Tensor α ioShape :=
  Activation.softmaxSpec (α := α) 1 x

/-- **Test**: the imported PyTorch graph is semantically equivalent to the
TorchLean reference. -/
theorem softmaxFx_matches_reference
    {α : Type} [Context α] [DecidableEq Shape] (x : Tensor α ioShape) :
    softmaxFx.graph.denote (α := α) (payload := {})
        (input := DVal.mk (α := α) ioShape x) (outputId := softmaxFx.outputId)
      = .ok (DVal.mk (α := α) ioShape (reference x)) := by
  have hwf : softmaxFx.graph.wellFormed = true := by
    simp +decide [Graph.wellFormed, Node.hasValidArity, Node.parentsBelow]
  simp only [softmaxFx] at hwf
  simp +decide [hwf, Graph.normalizeNodeOutput, softmaxFx, ioShape, reference,
    Graph.denote, Graph.denoteAll, Graph.denoteAllFrom, Graph.evalAt,
    Graph.evalNode, Graph.unaryParentId, unaryParent?,
    Graph.getNode, Graph.getNode?, Graph.expectShape, Spec.Shape.axisInBounds?,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

end KernelValidationTest.Softmax
