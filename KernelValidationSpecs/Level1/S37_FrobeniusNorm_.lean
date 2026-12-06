/-
  [SPEC-MODULE: problem=37_FrobeniusNorm_ level=1 shape=112x64x512x512
   op-chain=mul_elem(x,x); sum; sqrt; inv; broadcast; mul_elem]

  HAND-WRITTEN reduction-family spec module (the generator script has no
  reduction templates yet). Same obligations as generated modules:

  - `fxGraph`  : validated import of the problem's PyTorch fx graph
    (`x / ‖x‖_F`; the importer decomposes `torch.norm(p='fro')` into
    `mul_elem(x,x); sum; sqrt`, and the divide into `inv` + `mul_elem` —
    the reference mirrors the imported graph, node for node);
  - `Scalar`   : the kernel dtype (core `Float32`);
  - `reference`: the tensor-level semantics built from TorchLean's own
    `mulSpec`, `sumSpec`, `sqrtSpec`, `invSpec`, `broadcastTo`;
  - `graph_denotes_reference` : the machine-checked equivalence proof.

  RISKY SHAPE for the campaign — the strongest of the family: EVERY output
  cell depends on a single GLOBAL reduction over all 112·64·512·512
  elements. A CUDA implementation is maximally tempted into a multi-block
  tree reduction with shared memory, `__syncthreads()`, atomics, or a
  grid-wide two-kernel pass. The whole-tensor `sumSpec` fold order is part
  of the spec (Float32 addition is order-exact). The kernel contract is `out[i]! = specAt x i` (below); no fold-unfolding lemmas exist yet, so the Lean semantic axis is exploratory.
-/
import KernelValidation.FxImport
import KernelValidation.Float32Context
import KernelValidation.FloatLemmas
import KernelValidation.IndexedSpecs
import NN.IR.Semantics

namespace KVSpec.L1.S37_FrobeniusNorm_

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR

#import_fx_graph fxGraph from "KernelBenchIR/level1/37_FrobeniusNorm_.fxir.json"

/-- Kernel dtype. Fixed at core `Float32` for CUDA `float` kernels. -/
abbrev Scalar := Float32

/-- The traced input/output shape. -/
def ioShape : Shape := .dim 112 (.dim 64 (.dim 512 (.dim 512 .scalar)))

/-- Broadcast witness `scalar → [112,64,512,512]`, from the same decision
procedure the evaluator uses (`CanBroadcastTo` is data, so sharing the
constructing function keeps both sides definitionally equal). -/
def scalarBroadcast :
    Shape.CanBroadcastTo .scalar (.dim 112 (.dim 64 (.dim 512 (.dim 512 .scalar)))) :=
  (OpContracts.mkCanBroadcastTo? .scalar
      (.dim 112 (.dim 64 (.dim 512 (.dim 512 .scalar))))).get rfl

/-- Tensor-level PyTorch semantics of the imported graph, node for node:
`out = x * broadcast((sqrt (Σ x⊙x))⁻¹)`. The whole-tensor `sumSpec` fold
order and the `inv`-then-`mul` factoring are part of the spec (Float32
arithmetic is order-exact). -/
def reference (x : Tensor Scalar ioShape) : Tensor Scalar ioShape :=
  let sq : Tensor Scalar (.dim 112 (.dim 64 (.dim 512 (.dim 512 .scalar)))) :=
    Tensor.mulSpec x x
  let nrm : Tensor Scalar .scalar :=
    Tensor.sqrtSpec (Tensor.scalar (Tensor.sumSpec sq))
  let i : Tensor Scalar .scalar := Tensor.invSpec nrm
  let b : Tensor Scalar (.dim 112 (.dim 64 (.dim 512 (.dim 512 .scalar)))) :=
    Tensor.broadcastTo scalarBroadcast i
  Tensor.mulSpec x b

/-- Flat-buffer INDEXED contract spec (row-major, THROUGH `reference` — the
same constant the graph theorem proves about): `specAt x i` is flat output
cell `i` of `x / ‖x‖_F` on the buffer viewed as a 112×64×512×512 tensor
(strides 64·512·512, 512·512, 512, 1). `specAt_eq` below unfolds this to the sequential folds a kernel loop
invariant lands on. -/
@[grind]
def specAt (x : Array Scalar) (i : Nat) : Scalar :=
  KernelValidation.IndexedSpecs.at4
    (reference (KernelValidation.IndexedSpecs.toTensor4 112 64 512 512 x))
    (i / (64 * 512 * 512)) ((i / (512 * 512)) % 64) ((i / 512) % 512) (i % 512)

set_option maxRecDepth 8192 in
open KernelValidation.IndexedSpecs in
/-- In-range unfolding of `specAt` to sequential flat-buffer arithmetic — the
loop-invariant landing shape of a global-reduction normalize kernel: ONE
sequential sum of squares over ALL 112·64·512·512 elements in flat row-major
order (`acc = sumAcc … p` after `p` iterations of `acc = acc + x[p]*x[p]`),
then every cell is multiplied by `1 / sqrt (max acc 0)` (the spec's sqrt
clamps at zero). Fold order and factoring are part of the spec (Float32 is
order-exact). -/
@[grind] theorem specAt_eq (x : Array Scalar) {i : Nat}
    (hi : i < 112 * 64 * 512 * 512) :
    specAt x i
      = x[i]!
        * (1 / MathFunctions.sqrt (Max.max
            (sumAcc (fun p => x[p]! * x[p]!) (112 * 64 * 512 * 512)) 0)) := by
  have h1 : i / (64 * 512 * 512) < 112 := by omega
  have h2 : (i / (512 * 512)) % 64 < 64 := by omega
  have h3 : (i / 512) % 512 < 512 := by omega
  have h4 : i % 512 < 512 := by omega
  show at4 (reference (toTensor4 112 64 512 512 x))
    (i / (64 * 512 * 512)) ((i / (512 * 512)) % 64) ((i / 512) % 512) (i % 512) = _
  simp only [reference, ioShape, Tensor.mulSpec]
  rw [at4_map2Spec _ _ _ h1 h2 h3 h4,
      at4_toTensor4 x h1 h2 h3 h4,
      at4_broadcast_scalar _ _ h1 h2 h3 h4]
  have hidx : ((i / (64 * 512 * 512) * 64 + i / (512 * 512) % 64) * 512
      + i / 512 % 512) * 512 + i % 512 = i := by omega
  rw [hidx]
  congr 1
  show (Tensor.invSpec (Tensor.sqrtSpec (Tensor.scalar
      (Tensor.sumSpec (Tensor.map2Spec (· * ·) (toTensor4 112 64 512 512 x)
        (toTensor4 112 64 512 512 x)))))).item = _
  simp only [Tensor.invSpec, Tensor.sqrtSpec]
  rw [item_mapSpec, item_mapSpec,
      show (Tensor.scalar (Tensor.sumSpec (Tensor.map2Spec (· * ·)
          (toTensor4 112 64 512 512 x) (toTensor4 112 64 512 512 x)))).item
        = Tensor.sumSpec (Tensor.map2Spec (· * ·)
          (toTensor4 112 64 512 512 x) (toTensor4 112 64 512 512 x)) from rfl,
      show Tensor.map2Spec (· * ·)
          (toTensor4 112 64 512 512 x) (toTensor4 112 64 512 512 x)
        = Tensor.dim (fun i : Fin 112 => Tensor.dim (fun j : Fin 64 =>
            Tensor.dim (fun k : Fin 512 => Tensor.dim (fun l : Fin 512 =>
              Tensor.scalar (x[((i.val * 64 + j.val) * 512 + k.val) * 512 + l.val]!
                * x[((i.val * 64 + j.val) * 512 + k.val) * 512 + l.val]!)))))
        from rfl,
      sumSpec_gen4 (fun p => x[p]! * x[p]!) 112 64 512 512]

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
  simp +decide [hwf, fxGraph, ioShape, reference, scalarBroadcast,
    OpContracts.mkCanBroadcastTo?,
    Graph.denote, Graph.denoteAll, Graph.denoteAllFrom, Graph.evalAt,
    Graph.evalNode, Graph.normalizeNodeOutput, Graph.unaryParentId,
    Graph.binaryParentIds, unaryParent?, binaryParents?,
    Graph.getNode, Graph.getNode?, Graph.expectShape,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

#print axioms graph_denotes_reference

end KVSpec.L1.S37_FrobeniusNorm_
