import KernelValidation.FxImport
import NN.IR.Semantics

/-!
# Test: PyTorch Softsign `x / (1 + |x|)` ≡ the composed TorchLean reference

This is the *composite lowering* test. One line of PyTorch becomes six IR
nodes, and three importer behaviours are pinned by this proof:

- **Division is `inv` then `mul_elem`**, in that operand order — `NN.IR` has no
  division op, so `a / b` is lowered to `a * b⁻¹`.
- **A Python literal becomes a scalar `const` broadcast to the operand shape**,
  and its value travels out-of-band: the importer records it in
  `FxGraph.scalarConsts` (here `(2, "1")`) and the *evaluator* reads it from a
  `Payload` keyed by node id. This test builds that payload explicitly, which
  is exactly the boundary `scalarConsts` documents — so it also certifies that
  the recorded node id is the one the evaluator looks up.
- **Operand position is not assumed.** `1 + torch.abs(x)` traces with the
  literal in argument *position 0*, so the lowering must handle scalar-first
  operands; a tensor-first assumption would misread the graph.

The graph is 7 IR nodes: input, `abs`, `const`, `broadcastTo`, `add`, `inv`,
`mul_elem`.
-/

namespace KernelValidationTest.Softsign

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR

#import_fx_graph softsignFx from "KernelValidationTest/test-data/fxir/softsign.fxir.json"

def ioShape : Shape := .dim 4 (.dim 3 .scalar)

/-- The constant payload: node 2 holds the scalar `1`, as recorded in
`softsignFx.scalarConsts`. Constants live outside the graph (the IR keeps
structure and parameters separate, like ONNX initializers), so the evaluator
takes them from here. -/
def payload {α : Type} [Context α] : Payload α :=
  { const? := fun id =>
      if id = 2 then some { n := 1, v := Tensor.dim (fun _ => Tensor.scalar (1 : α)) }
      else none }

/-- The TorchLean reference implementation: `x * (1 + |x|)⁻¹`. -/
def reference {α : Type} [Context α] (x : Tensor α ioShape) : Tensor α ioShape :=
  let denom := Tensor.addSpec (α := α) (Spec.fill (1 : α) ioShape) (Tensor.absSpec (α := α) x)
  Tensor.mulSpec (α := α) x (Tensor.invSpec (α := α) denom)

/-- **Test**: the imported PyTorch graph is semantically equivalent to the
TorchLean reference, for all inputs, in every scalar backend. -/
theorem softsignFx_matches_reference
    {α : Type} [Context α] (x : Tensor α ioShape) :
    softsignFx.graph.denote (α := α) (payload := payload)
        (input := DVal.mk (α := α) ioShape x) (outputId := softsignFx.outputId)
      = .ok (DVal.mk (α := α) ioShape (reference x)) := by
  have hwf : softsignFx.graph.wellFormed = true := by
    simp +decide [Graph.wellFormed, Node.hasValidArity, Node.parentsBelow]
  simp only [softsignFx] at hwf
  simp +decide [hwf, Graph.normalizeNodeOutput, softsignFx, ioShape, reference, payload,
    Graph.denote, Graph.denoteAll, Graph.denoteAllFrom, Graph.evalAt,
    Graph.evalNode, Graph.unaryParentId, Graph.binaryParentIds,
    unaryParent?, binaryParents?,
    Graph.getNode, Graph.getNode?, Graph.expectShape, Graph.evalConst,
    OpContracts.mkCanBroadcastTo?, Tensor.broadcastTo, Spec.fill,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  -- What remains is the flat-constant boundary: a length-1 flat payload unflattened to
  -- scalar shape and replicated, which reduces to the filled tensor definitionally.
  rfl

end KernelValidationTest.Softsign
