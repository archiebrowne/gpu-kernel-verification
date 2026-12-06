import KernelValidation.FxImport
import NN.IR.Semantics

/-!
# Test: PyTorch `x.mean(dim=[1,2])` ≡ a chain of TorchLean axis means

`NN.IR` reduces one axis per node, so a multi-axis PyTorch reduction is a
*composite lowering*: `dim=[1,2]` becomes two `reduce_mean` nodes. The order
matters and is easy to get wrong — reducing axis 1 first renumbers axis 2, so
the chain must run in **descending** axis order. This test pins that: the
imported graph must denote `reduceMean 1 ∘ reduceMean 2`, not the reverse.

Input `(2,3,4)` has three distinct extents, so a mis-ordered chain is caught
either by `checkShapes` at import time or by this proof at the value level.

The graph is 3 IR nodes: input, `reduce_mean(axis=2)`, `reduce_mean(axis=1)`.
-/

namespace KernelValidationTest.MeanMultiAxis

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR

#import_fx_graph meanFx from "KernelValidationTest/test-data/fxir/mean_multi_axis.fxir.json"

def inShape : Shape := .dim 2 (.dim 3 (.dim 4 .scalar))
def midShape : Shape := .dim 2 (.dim 3 .scalar)
def outShape : Shape := .dim 2 .scalar

/-- Axis 2 addresses a positive dimension of the input shape. -/
theorem axis2_valid : Shape.NonemptyAxis 2 inShape := by
  unfold inShape; exact .succ (.succ .zero)

/-- Axis 1 addresses a positive dimension of the intermediate shape. -/
theorem axis1_valid : Shape.NonemptyAxis 1 midShape := by
  unfold midShape; exact .succ .zero

/-- The TorchLean reference: mean over the innermost axis, then over what was
axis 1 — the descending-order chain PyTorch's `dim=[1,2]` denotes. -/
def reference {α : Type} [Context α] (x : Tensor α inShape) : Tensor α outShape :=
  let inner : Tensor α midShape :=
    Tensor.reduceMean (α := α) (s := inShape) 2 x axis2_valid
  Tensor.reduceMean (α := α) (s := midShape) 1 inner axis1_valid

/-- **Test**: the imported PyTorch graph is semantically equivalent to the
TorchLean reference, for all inputs, in every scalar backend. -/
theorem meanFx_matches_reference
    {α : Type} [Context α] (x : Tensor α inShape) :
    meanFx.graph.denote (α := α) (payload := {})
        (input := DVal.mk (α := α) inShape x) (outputId := meanFx.outputId)
      = .ok (DVal.mk (α := α) outShape (reference x)) := by
  have hwf : meanFx.graph.wellFormed = true := by
    simp +decide [Graph.wellFormed, Node.hasValidArity, Node.parentsBelow]
  simp only [meanFx] at hwf
  simp +decide [hwf, Graph.normalizeNodeOutput, meanFx, inShape, midShape, outShape, reference,
    Graph.denote, Graph.denoteAll, Graph.denoteAllFrom, Graph.evalAt,
    Graph.evalNode, Graph.unaryParentId, unaryParent?,
    Graph.getNode, Graph.getNode?, Graph.expectShape, Spec.Shape.nonemptyAxis?,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

end KernelValidationTest.MeanMultiAxis
