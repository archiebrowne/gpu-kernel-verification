import Lean
import NN.IR.Check
import NN.IR.Infer
import NN.Spec.Core.Tensor.SomeTensor

/-!
# `#import_fx_graph`: elaboration-time kv.fxir.v1 → `NN.IR.Graph`

This is the trusted half of the ProofWright-style front end. The Python
analyzer (`scripts/fx_analyzer.py`) records PyTorch programs losslessly as
`kv.fxir.v1` JSON; this module translates that artifact into a TorchLean
`NN.IR.Graph` **at elaboration time** and defines it as a constant:

```lean
#import_fx_graph swishFx from "artifacts/fxir/Swish25.fxir.json"
-- defines `swishFx : FxGraph`, re-derived from the artifact on every build
```

There is no hand transcription: the constant *is* the translation of the
artifact, and every semantic decision (which FX target maps to which
`OpKind`) is an explicit table entry below. Unsupported or ambiguous targets
are compile errors naming the target — nothing is silently dropped or
approximated. Imported graphs are validated with TorchLean's own
`Graph.checkShapes` before the constant is added, so an ill-shaped
translation cannot enter the environment.

Composite lowerings (one FX node → several IR nodes) are used where the IR
has no single op: `torch.log_softmax` becomes `softmax; log`, keepdim
reductions become `reduce; reshape`, division becomes `inv; mul_elem`,
integer powers unroll to `mul_elem` chains, a full `torch.mean` becomes
`sum; mul_elem (1/numel)`, and affine `LayerNorm` becomes
`layernorm; const γ; mul; const β; add`.

Scalar Python literals (`x + 1`, `0.5 * x`) lower to a `.const .scalar` node
broadcast to the operand shape; the literal's value is recorded in
`FxGraph.scalarConsts` keyed by the const node id (parameter *values* for
weights/biases live in external payload stores, as usual for TorchLean IR —
the artifact records only their shapes).

Graphs may have several inputs (`matmul(A, B)`, losses): every FX
`placeholder` becomes an `.input` node, listed in order in
`FxGraph.inputIds`, matching `NN.IR.Graph.denoteWith`'s input convention.

Paths are resolved relative to the directory `lake` runs in (the package
root). Note that lake does not track the JSON as a build input: after
regenerating artifacts, `touch` the importing `.lean` file or clean it.
-/

/-! Compat: the upgraded TorchLean replaced `NN.IR.DVal` with `Spec.SomeTensor`
(same layout: `shape` + `tensor`). The aliases keep every generated spec
module and test theorem source-compatible. -/
abbrev NN.IR.DVal (α : Type) : Type := Spec.SomeTensor α
@[simp] def NN.IR.DVal.mk {α : Type} (shape : Spec.Shape)
    (tensor : Spec.Tensor α shape) : NN.IR.DVal α := ⟨shape, tensor⟩

namespace KernelValidation.FxIR

open Lean
open Spec
open NN.IR

/-- An imported FX graph: the TorchLean IR plus its interface node ids and any scalar
literal values the importer lowered into `const` nodes (keyed by const node id, values as
their JSON source text). -/
structure FxGraph where
  graph : NN.IR.Graph
  inputIds : List Nat
  /-- IR ids of `.inputIdx` nodes (integer-dtype placeholders), in placeholder order —
  supplied separately to `denoteWith` as `idxInputs`. -/
  idxInputIds : List Nat
  outputId : Nat
  scalarConsts : List (Nat × String)
  deriving Repr

/-- The first graph input (convenience for single-input graphs). -/
def FxGraph.inputId (fg : FxGraph) : Nat :=
  fg.inputIds.headD 0

/-! ## JSON helpers -/

private def field (ctx : String) (j : Json) (k : String) : Except String Json :=
  match j.getObjVal? k with
  | .ok v => .ok v
  | .error _ => .error s!"{ctx}: missing field `{k}`"

private def field? (j : Json) (k : String) : Option Json :=
  (j.getObjVal? k).toOption.filter (· != Json.null)

private def natOf (ctx : String) (j : Json) : Except String Nat :=
  match j.getNat? with
  | .ok n => .ok n
  | .error _ => .error s!"{ctx}: expected a natural number, got {j.compress}"

private def intOf (ctx : String) (j : Json) : Except String Int :=
  match j.getInt? with
  | .ok n => .ok n
  | .error _ => .error s!"{ctx}: expected an integer, got {j.compress}"

private def natsOf (ctx : String) (j : Json) : Except String (List Nat) := do
  let arr ← match j.getArr? with
    | .ok a => pure a
    | .error _ => throw s!"{ctx}: expected an array, got {j.compress}"
  arr.toList.mapM (natOf ctx)

/-- An int, or a `d`-element int list, as a `d`-element per-axis list
(PyTorch's int-or-tuple convention). -/
private def natsOrReplicate (ctx : String) (d : Nat) (j : Json) : Except String (List Nat) :=
  match j.getNat? with
  | .ok v => .ok (List.replicate d v)
  | .error _ => do
      let l ← natsOf ctx j
      if l.length = d then .ok l
      else throw s!"{ctx}: expected {d} per-axis values, got {l}"

/-- Is this JSON value a numeric literal? -/
private def isNum (j : Json) : Bool :=
  (j.getNum?).toOption.isSome

/-- Integer dtypes whose tensors are *index* tensors (Regime-1: statically kept apart from
numeric tensors, as PyTorch's own indexing ops require). Bool is deliberately numeric here
(masks multiply). -/
private def isIndexDtype (dt : String) : Bool :=
  dt = "torch.int64" ∨ dt = "torch.int32" ∨ dt = "torch.int16" ∨ dt = "torch.long"

/-- Decode `{"$node": k}` argument references. -/
private def nodeRef? (j : Json) : Option Nat :=
  (j.getObjVal? "$node").toOption >>= fun v => v.getNat?.toOption

/-! ## kv.fxir.v1 node model -/

private structure FxNode where
  id : Nat
  op : String
  target : String
  args : Array Json
  kwargs : Json
  /-- Output shape from ShapeProp (first entry for tuple-valued nodes). -/
  shape : List Nat
  /-- Output dtype from ShapeProp (first entry for tuple-valued nodes), e.g. "torch.int64". -/
  dtype : String
  module? : Option Json
  /-- For `get_attr` nodes: the referenced tensor's shape, recorded by the analyzer. -/
  attrShape? : Option (List Nat)

private def parseFxNode (j : Json) : Except String FxNode := do
  let id ← natOf "node.id" (← field "node" j "id")
  let ctx := s!"node {id}"
  let op ← (← field ctx j "op").getStr?
  let target ← (← field ctx j "target").getStr?
  let args ← match (← field ctx j "args").getArr? with
    | .ok a => pure a
    | .error _ => throw s!"{ctx}: args is not an array"
  let kwargs ← field ctx j "kwargs"
  let (shape, dtype) ←
    match field? j "tensor_meta" with
    | none => pure ([], "")
    | some m => do
        let m := match m.getArr? with
          | .ok a => a.getD 0 Json.null
          | .error _ => m
        let sh ← match field? m "shape" with
          | some s => natsOf s!"{ctx}.tensor_meta.shape" s
          | none => pure []
        let dt := ((field? m "dtype").bind (·.getStr?.toOption)).getD ""
        pure (sh, dt)
  let attrShape? ←
    match field? j "attr_tensor" with
    | none => pure none
    | some a =>
        match field? a "shape" with
        | some s => some <$> natsOf s!"{ctx}.attr_tensor.shape" s
        | none => pure none
  .ok { id, op, target, args, kwargs, shape, dtype, module? := field? j "module", attrShape? }

/-! ## The translation table -/

/-- FX targets that map to a unary elementwise `OpKind`. -/
private def unaryTable : List (String × OpKind) :=
  [ ("torch.relu", .relu), ("torch.nn.functional.relu", .relu)
  , ("torch.sigmoid", .sigmoid), ("torch.tanh", .tanh)
  , ("torch.exp", .exp), ("torch.log", .log)
  , ("torch.sin", .sin), ("torch.cos", .cos)
  , ("torch.abs", .abs), ("torch.sqrt", .sqrt)
  , ("torch.reciprocal", .inv) ]

/-- FX targets that map to a binary elementwise (or matmul) `OpKind`. Elementwise entries
get implicit-broadcast lowering; `matmul`/`bmm` operands are used as-is. -/
private def binaryTable : List (String × OpKind) :=
  [ ("operator.mul", .mul_elem), ("torch.mul", .mul_elem), ("torch.multiply", .mul_elem)
  , ("operator.add", .add), ("torch.add", .add)
  , ("operator.sub", .sub), ("torch.sub", .sub)
  , ("torch.maximum", .maxElem), ("torch.minimum", .minElem)
  , ("torch.matmul", .matmul), ("operator.matmul", .matmul)
  , ("torch.bmm", .matmul) ]

/-- Resolve a `dim` argument (kwarg or positional index 1), normalizing negatives. -/
private def dimOf? (n : FxNode) (rank : Nat) : Except String (Option Nat) := do
  let raw? := (field? n.kwargs "dim").orElse fun _ =>
    n.args[1]?.filter fun a => (a.getInt?).isOk
  match raw? with
  | none => .ok none
  | some raw =>
      let d ← intOf s!"node {n.id}: dim" raw
      let d := if d < 0 then d + rank else d
      if 0 ≤ d ∧ d < rank then .ok (some d.toNat)
      else throw s!"node {n.id}: dim {d} out of range for rank {rank}"

private def keepdimOf (n : FxNode) : Bool :=
  ((field? n.kwargs "keepdim").bind fun j => j.getBool?.toOption).getD false

/-- Drop axis `d` from a shape given as a dimension list. -/
private def dropAxis (dims : List Nat) (d : Nat) : List Nat :=
  (dims.take d) ++ (dims.drop (d + 1))

/-! ## Translator -/

private structure TState where
  irNodes : Array NN.IR.Node := #[]
  /-- fx node id → ir node id producing its value (`none` for output/metadata nodes). -/
  fxToIr : Array (Option Nat) := #[]
  /-- IR ids of `.input` nodes, in placeholder order. -/
  inputIds : Array Nat := #[]
  /-- IR ids of `.inputIdx` nodes (integer-dtype placeholders), in placeholder order. -/
  idxInputIds : Array Nat := #[]
  outputId : Option Nat := none
  /-- Scalar literal values lowered to `const` nodes, keyed by const node id. -/
  scalarConsts : Array (Nat × String) := #[]
  /-- Trace-time *metadata* values (sizes, shape tuples, devices), constant-folded rather
  than translated to IR nodes, keyed by fx node id. Everything here is statically known at
  trace time — consistent with the pipeline specializing graphs to concrete traced shapes.
  Tensor consumers of a metadata node still fail loudly (`resolve` finds no IR value). -/
  fxMeta : Array (Nat × Json) := #[]

private def TState.metaOf? (st : TState) (fxId : Nat) : Option Json :=
  (st.fxMeta.find? (·.1 = fxId)).map (·.2)

private def TState.putMeta (st : TState) (fxId : Nat) (v : Json) : TState :=
  { st with fxMeta := st.fxMeta.push (fxId, v) }

private def TState.emit (st : TState) (parents : List Nat) (kind : OpKind)
    (outShape : Shape) : TState × Nat :=
  let id := st.irNodes.size
  ({ st with irNodes := st.irNodes.push { id, parents := parents.toArray, kind, outShape } }, id)

/-- Build a `WindowConfig` from plain lists (stride/padding read at the
kernel's rank, defaulting to 1/0). Also the reflection target for pool ops. -/
def windowConfigOfLists (kernel stride padding : List Nat) : NN.IR.WindowConfig :=
  { spatialRank := kernel.length
    kernel := .dim fun i => .scalar (kernel.getD i 1)
    stride := .dim fun i => .scalar (stride.getD i 1)
    padding := .dim fun i => .scalar (padding.getD i 0) }

/-- Build a `ConvConfig` from plain lists (symmetric padding). Also the
reflection target for conv ops. -/
def convConfigOfLists (kernel stride padding dilation : List Nat)
    (groups channelAxis inChannels outChannels : Nat) : NN.IR.ConvConfig :=
  { spatialRank := kernel.length
    kernel := .dim fun i => .scalar (kernel.getD i 1)
    stride := .dim fun i => .scalar (stride.getD i 1)
    padding := .dim fun i => .scalar (padding.getD i 0)
    dilation := .dim fun i => .scalar (dilation.getD i 1)
    paddingAfter := .dim fun i => .scalar (padding.getD i 0)
    groups, channelAxis, inChannels, outChannels }

private def TState.resolve (st : TState) (fxId : Nat) : Except String Nat :=
  match st.fxToIr[fxId]? with
  | some (some ir) => .ok ir
  | _ => .error s!"reference to fx node {fxId}, which has no IR value"

/-- Resolve positional argument `i` of `n` as a parent IR node id. -/
private def argParent (st : TState) (n : FxNode) (i : Nat) : Except String Nat := do
  match n.args[i]? with
  | none => throw s!"node {n.id} ({n.target}): missing argument {i}"
  | some a =>
      match nodeRef? a with
      | some fxId => st.resolve fxId
      | none => throw s!"node {n.id} ({n.target}): argument {i} is not a tensor: {a.compress}"

private def parentShape (st : TState) (irId : Nat) : Except String Shape :=
  match st.irNodes[irId]? with
  | some node => .ok node.outShape
  | none => .error s!"internal: parent ir id {irId} out of bounds"

/-- Emit a scalar constant given as source text (value recorded in `scalarConsts`),
broadcast to `target` when the consumer is tensor-shaped. -/
private def TState.emitScalarLit (st : TState) (v : String) (target : Shape) : TState × Nat :=
  let (st, cid) := st.emit [] (.const .scalar) .scalar
  let st := { st with scalarConsts := st.scalarConsts.push (cid, v) }
  if target = Shape.scalar then (st, cid)
  else st.emit [cid] (.broadcastTo .scalar target) target

/-- Emit a scalar literal from a JSON value. -/
private def TState.emitScalar (st : TState) (v : Json) (target : Shape) : TState × Nat :=
  st.emitScalarLit v.compress target

/-- Resolve positional argument `i` as either a tensor parent or a numeric literal
(lowered to a scalar `const` broadcast to `target`). -/
private def operand (st : TState) (n : FxNode) (i : Nat) (target : Shape) :
    Except String (TState × Nat) := do
  match n.args[i]? with
  | none => throw s!"node {n.id} ({n.target}): missing argument {i}"
  | some a =>
      match nodeRef? a with
      | some fxId => do
          let p ← st.resolve fxId
          pure (st, p)
      | none =>
          if isNum a then
            pure (st.emitScalar a target)
          else
            throw s!"node {n.id} ({n.target}): argument {i} is neither a tensor nor a \
              numeric literal: {a.compress}"

/-- Statically resolve a JSON value: a literal is itself; a node reference resolves through
the metadata table (or `none` if the node is tensor-valued). -/
private def staticJson? (st : TState) (j : Json) : Option Json :=
  match nodeRef? j with
  | some fxId => st.metaOf? fxId
  | none => if j == Json.null then none else some j

/-- Statically resolve positional argument `i` (literal or folded-metadata node). -/
private def staticArg? (st : TState) (n : FxNode) (i : Nat) : Option Json :=
  n.args[i]? >>= staticJson? st

/-- Statically resolve a value as a natural number (for folded sizes/indices). -/
private def staticNat (st : TState) (ctx : String) (j : Json) : Except String Nat :=
  match staticJson? st j with
  | some v => natOf ctx v
  | none => throw s!"{ctx}: expected a statically-known value, got {j.compress}"

/-- Make PyTorch's implicit broadcasting explicit: broadcast parent `p` to `target` when its
shape differs (validated by `checkShapes` through the `broadcastTo` rule). -/
private def alignTo (st : TState) (p : Nat) (target : Shape) : Except String (TState × Nat) := do
  let s ← parentShape st p
  if s = target then pure (st, p)
  else pure (st.emit [p] (.broadcastTo s target) target)

private def shapeDims (s : Shape) : List Nat :=
  Spec.Shape.toList s

private def shapeRank (s : Shape) : Nat :=
  (Spec.Shape.toList s).length

/-! ### Shared activation lowerings (used by both `call_function` and `call_module` paths) -/

/-- `leaky_relu(x) = relu(x) + slope·(x − relu(x))`. -/
private def lowerLeakyRelu (st : TState) (p : Nat) (slope : String) (outShape : Shape) :
    TState × Nat :=
  let (st, r) := st.emit [p] .relu outShape
  let (st, d) := st.emit [p, r] .sub outShape
  let (st, c) := st.emitScalarLit slope outShape
  let (st, m) := st.emit [c, d] .mul_elem outShape
  st.emit [r, m] .add outShape

/-- `hardtanh(x) = min(max(x, lo), hi)`. -/
private def lowerHardtanh (st : TState) (p : Nat) (lo hi : String) (outShape : Shape) :
    TState × Nat :=
  let (st, loC) := st.emitScalarLit lo outShape
  let (st, hiC) := st.emitScalarLit hi outShape
  let (st, a) := st.emit [p, loC] .maxElem outShape
  st.emit [a, hiC] .minElem outShape

/-- `mish(x) = x · tanh(log(1 + exp(x)))` (softplus composed exactly). -/
private def lowerMish (st : TState) (p : Nat) (outShape : Shape) : TState × Nat :=
  let (st, e) := st.emit [p] .exp outShape
  let (st, one) := st.emitScalarLit "1" outShape
  let (st, a) := st.emit [e, one] .add outShape
  let (st, l) := st.emit [a] .log outShape
  let (st, t) := st.emit [l] .tanh outShape
  st.emit [p, t] .mul_elem outShape

/-- `hardswish(x) = x · min(max(x + 3, 0), 6) / 6`. -/
private def lowerHardswish (st : TState) (p : Nat) (outShape : Shape) : TState × Nat :=
  let (st, three) := st.emitScalarLit "3" outShape
  let (st, a) := st.emit [p, three] .add outShape
  let (st, zeroC) := st.emitScalarLit "0" outShape
  let (st, mx) := st.emit [a, zeroC] .maxElem outShape
  let (st, six) := st.emitScalarLit "6" outShape
  let (st, mn) := st.emit [mx, six] .minElem outShape
  let (st, sixth) := st.emitScalarLit "1/6" outShape
  let (st, sc) := st.emit [mn, sixth] .mul_elem outShape
  st.emit [p, sc] .mul_elem outShape

/-- Tanh-approximate GELU in its exact closed form:
`0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`. -/
private def lowerGeluTanh (st : TState) (p : Nat) (outShape : Shape) : TState × Nat :=
  let (st, x2) := st.emit [p, p] .mul_elem outShape
  let (st, x3) := st.emit [x2, p] .mul_elem outShape
  let (st, cC) := st.emitScalarLit "0.044715" outShape
  let (st, cx3) := st.emit [cC, x3] .mul_elem outShape
  let (st, s') := st.emit [p, cx3] .add outShape
  let (st, kC) := st.emitScalarLit "0.7978845608028653558798921198687" outShape
  let (st, ks) := st.emit [kC, s'] .mul_elem outShape
  let (st, t) := st.emit [ks] .tanh outShape
  let (st, one) := st.emitScalarLit "1" outShape
  let (st, opt) := st.emit [one, t] .add outShape
  let (st, half) := st.emitScalarLit "0.5" outShape
  let (st, hx) := st.emit [half, p] .mul_elem outShape
  st.emit [hx, opt] .mul_elem outShape

/-- Emit GELU: only the tanh-approximate flavor is representable — the exact
(erf) flavor's `.gelu` IR op was removed in the TorchLean upgrade. -/
private def lowerGelu (st : TState) (p : Nat) (approximate : String) (outShape : Shape) :
    Except String (TState × Nat) :=
  if approximate = "tanh" then .ok (lowerGeluTanh st p outShape)
  else .error "exact (erf) gelu has no IR op in this TorchLean (removed in upgrade); \
    only approximate='tanh' is representable"

/-- Chain single-axis reductions over `dims` (must be sorted descending), tracking shapes. -/
private def emitReduceChain (st : TState) (p : Nat) (inDims : List Nat) (dims : List Nat)
    (mk : Nat → OpKind) : TState × Nat × List Nat :=
  dims.foldl
    (fun (acc : TState × Nat × List Nat) d =>
      let (st, cur, curDims) := acc
      let newDims := dropAxis curDims d
      let (st, r) := st.emit [cur] (mk d) (Shape.ofList newDims)
      (st, r, newDims))
    (st, p, inDims)

/-- Resolve a `dim` argument that may be an int or a list of ints (kwarg or positional
index 1), normalizing negatives. -/
private def dimsOf? (n : FxNode) (rank : Nat) : Except String (Option (List Nat)) := do
  let raw? := (field? n.kwargs "dim").orElse fun _ =>
    n.args[1]?.filter fun a => (a.getInt?).isOk ∨ (a.getArr?).isOk
  match raw? with
  | none => .ok none
  | some raw =>
      let ds ← match raw.getInt?.toOption with
        | some d => pure [d]
        | none =>
            match raw.getArr?.toOption with
            | some arr => arr.toList.mapM (intOf s!"node {n.id}: dim")
            | none => throw s!"node {n.id}: dim is not an int or a list of ints"
      let norm ← ds.mapM fun (d : Int) => do
        let d : Int := if d < 0 then d + rank else d
        if 0 ≤ d ∧ d < (rank : Int) then pure d.toNat
        else throw s!"node {n.id}: dim {d} out of range for rank {rank}"
      .ok (some norm)

/-- Lower `torch.sum`/`torch.mean` (and their `Tensor.*` method forms): single- or
multi-axis reductions, `keepdim` via a final reshape, full reductions to a scalar
(full mean = `sum × 1/numel`). -/
private def lowerSumMean (st : TState) (n : FxNode) (isSum : Bool) (outShape : Shape) :
    Except String (TState × Option Nat) := do
  let p ← argParent st n 0
  let inShape ← parentShape st p
  let inDims := shapeDims inShape
  match ← dimsOf? n inDims.length with
  | none =>
      if isSum then
        .ok (Prod.map id some (st.emit [p] .sum .scalar))
      else
        let numel := Spec.Shape.size inShape
        let (st, total) := st.emit [p] .sum .scalar
        let (st, c) := st.emitScalarLit s!"1/{numel}" .scalar
        .ok (Prod.map id some (st.emit [total, c] .mul_elem .scalar))
  | some ds =>
      let sorted := (ds.toArray.qsort (· > ·)).toList
      let mk : Nat → OpKind := if isSum then .reduceSum else .reduceMean
      let (st, r, rDims) := emitReduceChain st p inDims sorted mk
      if keepdimOf n then
        .ok (Prod.map id some
          (st.emit [r] (.reshape (Shape.ofList rDims) outShape) outShape))
      else
        .ok (st, some r)

/-- Spatial dimensionality from a conv/pool module class-name suffix (`…1d`/`…2d`/`…3d`). -/
private def spatialDimsOfClass (cls : String) : Option Nat :=
  if cls.endsWith "1d" then some 1
  else if cls.endsWith "2d" then some 2
  else if cls.endsWith "3d" then some 3
  else none

private def anySuffix (cls : String) (names : List String) : Bool :=
  names.any fun s => cls.endsWith ("." ++ s)

/-- Translate one call_module node using its recorded module class and attrs. -/
private def translateModule (st : TState) (n : FxNode) : Except String (TState × Nat) := do
  let m ← match n.module? with
    | some m => pure m
    | none => throw s!"node {n.id}: call_module without module record"
  let cls ← (← field s!"node {n.id}" m "class").getStr?
  let attrs ← field s!"node {n.id}" m "attrs"
  let ctx := s!"node {n.id} ({cls})"
  let attr (k : String) : Except String Json := field ctx attrs k
  let p ← argParent st n 0
  let outShape := Shape.ofList n.shape
  let isConvT := anySuffix cls ["ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"]
  let isConv := ¬isConvT ∧ anySuffix cls ["Conv1d", "Conv2d", "Conv3d"]
  let isMaxPool := anySuffix cls ["MaxPool1d", "MaxPool2d", "MaxPool3d"]
  let isAvgPool := anySuffix cls ["AvgPool1d", "AvgPool2d", "AvgPool3d"]
  if isConvT ∨ isConv then
    let d := (spatialDimsOfClass cls).getD 2
    let inC ← natOf ctx (← attr "in_channels")
    let outC ← natOf ctx (← attr "out_channels")
    let kernel ← natsOrReplicate s!"{ctx}.kernel_size" d (← attr "kernel_size")
    let stride ← natsOrReplicate s!"{ctx}.stride" d (← attr "stride")
    let padding ← natsOrReplicate s!"{ctx}.padding" d (← attr "padding")
    let dilation ← natsOrReplicate s!"{ctx}.dilation" d (← attr "dilation")
    let groups ← natOf ctx (← attr "groups")
    if groups = 0 then throw s!"{ctx}: groups must be > 0"
    let params ← field ctx m "params"
    let expectedW :=
      if isConvT then inC :: (outC / groups) :: kernel
      else outC :: (inC / groups) :: kernel
    match field? params "weight" with
    | some w => do
        let ws ← natsOf s!"{ctx}.params.weight" w
        unless ws = expectedW do
          throw s!"{ctx}: weight shape {ws} ≠ expected {expectedW}"
    | none => throw s!"{ctx}: module record has no weight parameter"
    let wShape := Shape.ofList expectedW
    let (st, w) := st.emit [] (.const wShape) wShape
    let bShape := Shape.ofList [outC]
    let (st, b) := st.emit [] (.const bShape) bShape
    -- `bias=False` models still get an explicit (recorded) zero bias const.
    let st :=
      if (field? params "bias").isSome then st
      else { st with scalarConsts := st.scalarConsts.push (b, "0") }
    if isConvT then
      throw s!"{ctx}: transposed convolution has no IR op in this TorchLean \
        (convTransposeNd removed in upgrade)"
    else
      -- New-IR convs are unary (weights/bias live in the denotation payload,
      -- keyed by node id); the recorded w/b const nodes stay as structural
      -- placeholders of the traced parameters.
      let _ := (w, b)
      .ok (st.emit [p]
        (.conv (convConfigOfLists kernel stride padding dilation groups 1 inC outC)) outShape)
  else if isMaxPool ∨ isAvgPool then
    let d := (spatialDimsOfClass cls).getD 2
    let kernel ← natsOrReplicate s!"{ctx}.kernel_size" d (← attr "kernel_size")
    let stride ← match field? attrs "stride" with
      | some j => natsOrReplicate s!"{ctx}.stride" d j
      | none => pure kernel
    let padding ← match field? attrs "padding" with
      | some j => natsOrReplicate s!"{ctx}.padding" d j
      | none => pure (List.replicate d 0)
    if let some c := field? attrs "ceil_mode" then
      if c.getBool?.toOption = some true then throw s!"{ctx}: ceil_mode not in NN.IR"
    if isMaxPool then
      let dilation ← match field? attrs "dilation" with
        | some j => natsOrReplicate s!"{ctx}.dilation" d j
        | none => pure (List.replicate d 1)
      unless dilation.all (· = 1) do
        throw s!"{ctx}: pooling dilation is not representable in this TorchLean IR"
      .ok (st.emit [p] (.maxPool (windowConfigOfLists kernel stride padding)) outShape)
    else
      if let some c := field? attrs "count_include_pad" then
        if c.getBool?.toOption = some false then
          throw s!"{ctx}: count_include_pad=False not in NN.IR"
      .ok (st.emit [p] (.avgPool (windowConfigOfLists kernel stride padding)) outShape)
  else if anySuffix cls ["AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool3d"] then
    -- When each input axis is divisible by its output size, adaptive average pooling is an
    -- ordinary average pool with kernel = stride = in/out (global average pooling is out=1).
    let d := (spatialDimsOfClass cls).getD 2
    let outSize ← natsOrReplicate s!"{ctx}.output_size" d (← attr "output_size")
    let inShape ← parentShape st p
    let spatial := (Shape.toList inShape).drop 2
    let kernel ← (spatial.zip outSize).mapM fun (i, o) => do
      if o = 0 ∨ i % o ≠ 0 then
        throw s!"{ctx}: adaptive pooling with non-divisible sizes ({i} → {o}) not in NN.IR"
      pure (i / o)
    .ok (st.emit [p] (.avgPool (windowConfigOfLists kernel kernel (List.replicate d 0))) outShape)
  else if cls.endsWith ".ReLU6" then
    .ok (lowerHardtanh st p "0" "6" outShape)
  else if cls.endsWith ".ReLU" then
    .ok (st.emit [p] .relu outShape)
  else if cls.endsWith ".Tanh" then
    .ok (st.emit [p] .tanh outShape)
  else if cls.endsWith ".Sigmoid" then
    .ok (st.emit [p] .sigmoid outShape)
  else if cls.endsWith ".GELU" then
    let approx := ((field? attrs "approximate").bind (·.getStr?.toOption)).getD "none"
    .ok (← lowerGelu st p approx outShape)
  else if cls.endsWith ".Mish" then
    .ok (lowerMish st p outShape)
  else if cls.endsWith ".Hardswish" then
    .ok (lowerHardswish st p outShape)
  else if cls.endsWith ".SiLU" then
    let (st, s') := st.emit [p] .sigmoid outShape
    .ok (st.emit [p, s'] .mul_elem outShape)
  else if cls.endsWith ".LeakyReLU" then
    let slope := ((field? attrs "negative_slope").map (·.compress)).getD "0.01"
    .ok (lowerLeakyRelu st p slope outShape)
  else if cls.endsWith ".Hardtanh" then
    let lo := ((field? attrs "min_val").map (·.compress)).getD "-1"
    let hi := ((field? attrs "max_val").map (·.compress)).getD "1"
    .ok (lowerHardtanh st p lo hi outShape)
  else if cls.endsWith ".Softmax" then
    let inShape ← parentShape st p
    let rank := shapeRank inShape
    let dRaw ← intOf s!"{ctx}.dim" (← attr "dim")
    let dRaw := if dRaw < 0 then dRaw + rank else dRaw
    unless 0 ≤ dRaw ∧ dRaw < rank do throw s!"{ctx}: dim {dRaw} out of range for rank {rank}"
    .ok (st.emit [p] (.softmax dRaw.toNat) outShape)
  else if cls.endsWith ".Dropout" then
    -- Traced modules are in training mode: dropout applies a Bernoulli keep-mask and scales
    -- by 1/keep. The IR models the mask with its deterministic seeded `bernoulliMask`
    -- (seeded by the FX node id), the IR's documented representation for dropout.
    let pv := (((field? attrs "p").bind (·.getNum?.toOption)).map (·.toFloat)).getD 0.5
    let keep := 1.0 - pv
    if keep == 0.0 then throw s!"{ctx}: dropout with p = 1 drops everything"
    let (st, kc) := st.emitScalarLit (toString keep) .scalar
    let (st, mask) := st.emit [kc] (.bernoulliMask n.id) outShape
    let (st, xm) := st.emit [p, mask] .mul_elem outShape
    let (st, sc) := st.emitScalarLit (toString (1.0 / keep)) outShape
    .ok (st.emit [xm, sc] .mul_elem outShape)
  else if anySuffix cls ["BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "InstanceNorm1d",
      "InstanceNorm2d", "InstanceNorm3d"] ∨ cls.endsWith ".GroupNorm" then
    -- All three lower to a normalization op with affine `γ, β : (C)` as const parents;
    -- non-affine modules get recorded 1/0 constants. `eps` is fixed at the IR's 1e-5.
    let isBatchNorm := anySuffix cls ["BatchNorm1d", "BatchNorm2d", "BatchNorm3d"]
    let isGroupNorm := cls.endsWith ".GroupNorm"
    let inShape ← parentShape st p
    let c ← match (Shape.toList inShape)[1]? with
      | some c => pure c
      | none => throw s!"{ctx}: expected a (N, C, ...) input, got {repr inShape}"
    let eps := ((field? attrs "eps").bind fun j => (j.getNum?).toOption.map (·.toFloat)).getD 1e-5
    unless eps == 1e-5 do
      throw s!"{ctx}: eps {eps} ≠ 1e-5; NN.IR normalization ops fix eps = 1e-5"
    if isBatchNorm then
      -- Traced modules are in training mode: the forward pass uses *batch* statistics.
      if let some t := field? attrs "track_running_stats" then
        let _ := t  -- running stats only affect eval mode; the traced forward is training-mode
        pure ()
    let groups ←
      if isBatchNorm then pure 0  -- unused
      else if isGroupNorm then natOf ctx (← attr "num_groups")
      else pure c  -- InstanceNorm = GroupNorm with one channel per group
    let affineDefault := ¬(anySuffix cls
      ["InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d"])
    let affine := ((field? attrs "affine").bind (·.getBool?.toOption)).getD affineDefault
    let cShape := Shape.ofList [c]
    let (st, gamma) := st.emit [] (.const cShape) cShape
    let st := if affine then st
              else { st with scalarConsts := st.scalarConsts.push (gamma, "1") }
    let (st, beta) := st.emit [] (.const cShape) cShape
    let st := if affine then st
              else { st with scalarConsts := st.scalarConsts.push (beta, "0") }
    let _ := (gamma, beta)
    if isBatchNorm then
      throw s!"{ctx}: train-mode batch norm has no IR op in this TorchLean \
        (batchNorm2dNchwTrain removed in upgrade; eval-mode batchNormEval has \
        different semantics, so mapping to it would mistranslate)"
    else
      throw s!"{ctx}: group/instance norm has no IR op in this TorchLean \
        (groupNormNchw removed in upgrade)"
  else if cls.endsWith ".TripletMarginLoss" then
    -- mean(max(‖a−p+ε‖₂ − ‖a−n+ε‖₂ + margin, 0)) — PyTorch's pairwise_distance adds eps to
    -- the difference vector before taking the norm.
    let pOrd := (((field? attrs "p").bind (·.getNum?.toOption)).map (·.toFloat)).getD 2.0
    unless pOrd == 2.0 do throw s!"{ctx}: p ≠ 2 not supported"
    if let some sw := field? attrs "swap" then
      if sw.getBool?.toOption = some true then throw s!"{ctx}: swap=True not supported"
    if let some r := field? attrs "reduction" then
      unless r.getStr?.toOption = some "mean" do
        throw s!"{ctx}: reduction {r.compress} not supported"
    let margin := ((field? attrs "margin").map (·.compress)).getD "1.0"
    let epsStr := ((field? attrs "eps").map (·.compress)).getD "1e-6"
    let anchor := p
    let pos ← argParent st n 1
    let neg ← argParent st n 2
    let s ← parentShape st anchor
    let dims := shapeDims s
    unless dims.length = 2 do throw s!"{ctx}: expected rank-2 inputs, got {repr s}"
    let nRows := dims.headD 1
    let rShape := Shape.ofList [nRows]
    let dist (st : TState) (x y : Nat) : TState × Nat :=
      let (st, d) := st.emit [x, y] .sub s
      let (st, ec) := st.emitScalarLit epsStr s
      let (st, de) := st.emit [d, ec] .add s
      let (st, sq) := st.emit [de, de] .mul_elem s
      let (st, ss) := st.emit [sq] (.reduceSum 1) rShape
      st.emit [ss] .sqrt rShape
    let (st, dp) := dist st anchor pos
    let (st, dn) := dist st anchor neg
    let (st, diff) := st.emit [dp, dn] .sub rShape
    let (st, mC) := st.emitScalarLit margin rShape
    let (st, dm) := st.emit [diff, mC] .add rShape
    let (st, zC) := st.emitScalarLit "0" rShape
    let (st, mx) := st.emit [dm, zC] .maxElem rShape
    let (st, total) := st.emit [mx] .sum .scalar
    let (st, c) := st.emitScalarLit s!"1/{nRows}" .scalar
    .ok (st.emit [total, c] .mul_elem .scalar)
  else if cls.endsWith ".Linear" then
    let inF ← natOf ctx (← attr "in_features")
    let outF ← natOf ctx (← attr "out_features")
    let inShape ← parentShape st p
    match (Shape.toList inShape).getLast?, n.shape.getLast? with
    | some inLast, some outLast =>
        unless inLast = inF do
          throw s!"{ctx}: input last dim {inLast} ≠ in_features {inF}"
        unless outLast = outF do
          throw s!"{ctx}: output last dim {outLast} ≠ out_features {outF}"
        -- `OpKind.linear` keeps its weights in the external payload store keyed by node id.
        .ok (st.emit [p] .linear outShape)
    | _, _ =>
        throw s!"{ctx}: expected rank≥1 input/output"
  else if cls.endsWith ".LayerNorm" then
    let normalized ← natsOf s!"{ctx}.normalized_shape" (← attr "normalized_shape")
    let inShape ← parentShape st p
    let rank := n.shape.length
    unless normalized.length ≤ rank do throw s!"{ctx}: normalized_shape longer than input rank"
    let axis := rank - normalized.length
    let eps := ((field? attrs "eps").bind fun j => (j.getNum?).toOption.map (·.toFloat)).getD 1e-5
    unless eps == 1e-5 do
      throw s!"{ctx}: eps {eps} ≠ 1e-5; NN.IR layernorm has no eps parameter"
    let affine := ((field? attrs "elementwise_affine").bind (·.getBool?.toOption)).getD true
    if !affine then
      .ok (st.emit [p] (.layernorm axis) outShape)
    else
      -- γ/β become const nodes (values live in the payload store, keyed by node id),
      -- broadcast over the leading (non-normalized) axes when needed.
      let gammaShape := Shape.ofList normalized
      let (st, ln) := st.emit [p] (.layernorm axis) inShape
      let (st, gamma) := st.emit [] (.const gammaShape) gammaShape
      let (st, gamma) ← alignTo st gamma inShape
      let (st, scaled) := st.emit [ln, gamma] .mul_elem inShape
      let (st, beta) := st.emit [] (.const gammaShape) gammaShape
      let (st, beta) ← alignTo st beta inShape
      .ok (st.emit [scaled, beta] .add outShape)
  else
    throw s!"{ctx}: module class not in the translation table"

/-- Translate one FX node, returning the state and the IR id of its value. -/
private def translateNode (st : TState) (n : FxNode) : Except String (TState × Option Nat) := do
  let outShape := Shape.ofList n.shape
  match n.op with
  | "placeholder" =>
      if isIndexDtype n.dtype then
        -- Integer-dtype inputs were `.inputIdx` nodes; that op (and the
        -- gather machinery it fed) was removed in the TorchLean upgrade.
        throw s!"node {n.id}: integer index inputs have no IR op in this \
          TorchLean (inputIdx removed in upgrade)"
      else
        let (st, id) := st.emit [] .input outShape
        .ok ({ st with inputIds := st.inputIds.push id }, some id)
  | "output" =>
      let ref ← match n.args[0]? >>= nodeRef? with
        | some r => pure r
        | none =>
            match n.args[0]? >>= fun a => (a.getArr?).toOption >>= (·[0]?) >>= nodeRef? with
            | some r => pure r
            | none => throw s!"node {n.id}: output does not reference a single tensor node"
      let ir ← st.resolve ref
      .ok ({ st with outputId := some ir }, none)
  | "call_module" =>
      let (st, id) ← translateModule st n
      .ok (st, some id)
  | "call_function" =>
      if let some (_, kind) := unaryTable.find? (·.1 = n.target) then
        let p ← argParent st n 0
        let (st, id) := st.emit [p] kind outShape
        return (st, some id)
      -- Integer arithmetic on trace-time metadata (e.g. `x.size(1) - 1`) constant-folds.
      if n.target = "operator.add" ∨ n.target = "operator.sub" ∨ n.target = "operator.mul" then
        if let (some a, some b) := (staticArg? st n 0, staticArg? st n 1) then
          if let (some ai, some bi) := (a.getInt?.toOption, b.getInt?.toOption) then
            let v : Int :=
              if n.target = "operator.add" then ai + bi
              else if n.target = "operator.sub" then ai - bi
              else ai * bi
            return (st.putMeta n.id (toJson v), none)
      if let some (_, kind) := binaryTable.find? (·.1 = n.target) then
        let (st, a) ← operand st n 0 outShape
        let (st, b) ← operand st n 1 outShape
        match kind with
        | .matmul =>
            return (Prod.map id some (st.emit [a, b] .matmul outShape))
        | _ =>
            let (st, a) ← alignTo st a outShape
            let (st, b) ← alignTo st b outShape
            return (Prod.map id some (st.emit [a, b] kind outShape))
      match n.target with
      | "builtins.getattr" =>
          -- `A.T` traces as `getattr(A, 'T')`; support the rank-2 matrix transpose.
          let p ← argParent st n 0
          let attrName := (n.args[1]?.bind fun a => a.getStr?.toOption).getD ""
          let inShape ← parentShape st p
          if attrName = "T" ∧ shapeRank inShape = 2 then
            .ok (Prod.map id some (st.emit [p] (.transpose 0 1) outShape))
          else if attrName = "values" then
            -- `.values` of a (values, indices) named tuple: pass-through, like `getitem 0`.
            .ok (st, some p)
          else if attrName = "shape" then
            -- The shape is statically known from the trace: fold to a metadata tuple.
            .ok (st.putMeta n.id (toJson (shapeDims inShape)), none)
          else if attrName = "device" then
            -- Devices are irrelevant to the IR; fold to an opaque metadata token so
            -- device-only consumers (e.g. `torch.tensor(v, device=d)`) can proceed.
            .ok (st.putMeta n.id (Json.str "device"), none)
          else
            throw s!"node {n.id}: getattr `{attrName}` at rank {shapeRank inShape} \
              not in the translation table"
      | "operator.truediv" | "torch.div" | "torch.divide" =>
          -- Composite lowering: a / b = a * inv(b), with implicit broadcasts made explicit.
          let (st, a) ← operand st n 0 outShape
          let (st, b) ← operand st n 1 outShape
          let bShape ← parentShape st b
          let (st, bInv) := st.emit [b] .inv bShape
          let (st, a) ← alignTo st a outShape
          let (st, bInv) ← alignTo st bInv outShape
          .ok (Prod.map id some (st.emit [a, bInv] .mul_elem outShape))
      | "operator.pow" | "torch.pow" =>
          -- Integer powers 2..4 unroll to mul_elem chains.
          let (st, base) ← operand st n 0 outShape
          let (st, base) ← alignTo st base outShape
          let e ← match n.args[1]? with
            | none => throw s!"node {n.id}: pow without exponent"
            | some a =>
                match a.getNat?.toOption with
                | some e => pure e
                | none =>
                    match (a.getNum?).toOption.map (·.toFloat) with
                    | some f =>
                        if f == 2.0 then pure 2
                        else if f == 3.0 then pure 3
                        else if f == 4.0 then pure 4
                        else throw s!"node {n.id}: pow exponent {a.compress} not supported"
                    | none => throw s!"node {n.id}: pow exponent must be a literal"
          if e < 2 ∨ e > 4 then
            throw s!"node {n.id}: pow exponent {e} not supported (2..4 unroll only)"
          let (st, x2) := st.emit [base, base] .mul_elem outShape
          if e = 2 then .ok (st, some x2)
          else
            let (st, x3) := st.emit [x2, base] .mul_elem outShape
            if e = 3 then .ok (st, some x3)
            else .ok (Prod.map id some (st.emit [x3, base] .mul_elem outShape))
      | "torch.nn.functional.cross_entropy" =>
          -- mean over i of −log_softmax(pred)[i, targets[i]]: log_softmax is the existing
          -- softmax;log composite, the data-dependent row lookup is `gatherRows` (targets is
          -- an `inputIdx` — checkIndexDiscipline enforces this). `ignore_index` is inert for
          -- in-range targets (the importer assumes none are ignored); label smoothing and
          -- class weights are rejected loudly.
          if let some ls := field? n.kwargs "label_smoothing" then
            unless ls.compress = "0.0" ∨ ls.compress = "0" do
              throw s!"node {n.id}: cross_entropy label_smoothing not supported"
          if (field? n.kwargs "weight").isSome then
            throw s!"node {n.id}: cross_entropy class weights not supported"
          if let some r := field? n.kwargs "reduction" then
            unless r.getStr?.toOption = some "mean" do
              throw s!"node {n.id}: cross_entropy reduction {r.compress} not supported"
          throw s!"node {n.id}: cross_entropy needs the gatherRows/inputIdx \
            ops removed in the TorchLean upgrade"
      | "torch.nn.functional.mse_loss" =>
          if let some r := field? n.kwargs "reduction" then
            unless r.getStr?.toOption = some "mean" do
              throw s!"node {n.id}: mse_loss reduction {r.compress} not supported"
          let a ← argParent st n 0
          let b ← argParent st n 1
          .ok (Prod.map id some (st.emit [a, b] .mseLoss outShape))
      | "operator.getitem" =>
          -- Indexing a metadata tuple (e.g. `x.shape[2]`) folds to the component.
          if let some arr := (staticArg? st n 0) >>= (·.getArr?.toOption) then
            match n.args[1]? >>= (·.getNat?.toOption) with
            | some k =>
                match arr[k]? with
                | some v => return (st.putMeta n.id v, none)
                | none => throw s!"node {n.id}: getitem index {k} out of range"
            | none => throw s!"node {n.id}: getitem without a literal index"
          -- Tuple-valued producers (e.g. `torch.max(x, dim)`) record the first component's
          -- shape; index 0 is a pass-through to that value.
          let p ← argParent st n 0
          match n.args[1]? >>= (·.getNat?.toOption) with
          | some 0 => .ok (st, some p)
          | some k => throw s!"node {n.id}: getitem index {k} not supported (only 0 = values)"
          | none => throw s!"node {n.id}: getitem without a literal index"
      | "torch.tensor" =>
          -- `torch.tensor(literal, device=…, dtype=…)`: a scalar constant; device/dtype are
          -- irrelevant to the IR.
          match n.args[0]? with
          | some a =>
              if isNum a then .ok (Prod.map id some (st.emitScalar a outShape))
              else throw s!"node {n.id}: torch.tensor with non-literal payload {a.compress}"
          | none => throw s!"node {n.id}: torch.tensor without a value"
      | "torch.zeros_like" =>
          -- A zero constant with the traced shape (value recorded like other scalar consts).
          let (st, c) := st.emit [] (.const outShape) outShape
          let st := { st with scalarConsts := st.scalarConsts.push (c, "0") }
          .ok (st, some c)
      | "torch.nn.functional.scaled_dot_product_attention" =>
          -- softmax(Q·Kᵀ/√E)·V over the last two axes; leading batch axes are flattened
          -- through reshapes and the batched matmul, then restored.
          if (field? n.kwargs "attn_mask").isSome then
            throw s!"node {n.id}: scaled_dot_product_attention with attn_mask not supported"
          if let some dp := field? n.kwargs "dropout_p" then
            unless dp.compress = "0.0" ∨ dp.compress = "0" do
              throw s!"node {n.id}: scaled_dot_product_attention dropout not supported"
          if let some ic := field? n.kwargs "is_causal" then
            if ic.getBool?.toOption = some true then
              throw s!"node {n.id}: causal scaled_dot_product_attention not supported"
          let q ← argParent st n 0
          let k ← argParent st n 1
          let v ← argParent st n 2
          let qShape ← parentShape st q
          let dims := shapeDims qShape
          let r := dims.length
          if r < 2 then throw s!"node {n.id}: attention needs rank ≥ 2, got {repr qShape}"
          let e := (dims.getLast?).getD 0
          let sq := (dims.dropLast.getLast?).getD 0
          let lead := dims.dropLast.dropLast
          let bFlat := lead.foldl (· * ·) 1
          let perm := (List.range (r - 2)) ++ [r - 1, r - 2]
          let kTShape := Shape.ofList (lead ++ [e, sq])
          let (st, kt) := st.emit [k] (.permute perm.toArray) kTShape
          let q3 := Shape.ofList [bFlat, sq, e]
          let (st, qr) := st.emit [q] (.reshape qShape q3) q3
          let kt3 := Shape.ofList [bFlat, e, sq]
          let (st, ktr) := st.emit [kt] (.reshape kTShape kt3) kt3
          let scores := Shape.ofList [bFlat, sq, sq]
          let (st, mm) := st.emit [qr, ktr] .matmul scores
          let scaleStr :=
            let root := Nat.sqrt e
            if root * root = e then s!"1/{root}" else s!"1/sqrt({e})"
          let (st, sc) := st.emitScalarLit scaleStr scores
          let (st, scaled) := st.emit [mm, sc] .mul_elem scores
          let (st, att) := st.emit [scaled] (.softmax 2) scores
          let vShape ← parentShape st v
          let v3 := Shape.ofList [bFlat, sq, e]
          let (st, vr) := st.emit [v] (.reshape vShape v3) v3
          let (st, out3) := st.emit [att, vr] .matmul v3
          .ok (Prod.map id some (st.emit [out3] (.reshape v3 outShape) outShape))
      | "torch.max" | "torch.min" =>
          let isMax := n.target = "torch.max"
          let p ← argParent st n 0
          let inShape ← parentShape st p
          -- Elementwise two-tensor form: torch.max(a, b).
          if (n.args[1]? >>= nodeRef?).isSome then
            let (st, b) ← operand st n 1 outShape
            let (st, a) ← alignTo st p outShape
            let (st, b) ← alignTo st b outShape
            .ok (Prod.map id some
              (st.emit [a, b] (if isMax then .maxElem else .minElem) outShape))
          else
            match ← dimOf? n (shapeRank inShape) with
            | some _ =>
                throw s!"node {n.id}: dim-reduction {n.target} has no IR op in \
                  this TorchLean (reduceMax/reduceMin removed in upgrade)"
            | none =>
                throw s!"node {n.id}: full {n.target} not in the translation table"
      | "torch.argmax" | "torch.argmin" =>
          throw s!"node {n.id}: {n.target} has no IR op in this TorchLean \
            (argmax/argmin removed in upgrade)"
      | "torch.cumsum" | "torch.cumprod" =>
          throw s!"node {n.id}: {n.target} has no IR op in this TorchLean \
            (cumsum/cumprod removed in upgrade)"
      | "torch.clamp" | "torch.clip" =>
          let p ← argParent st n 0
          let min? := (field? n.kwargs "min").orElse fun _ => n.args[1]?.filter isNum
          let max? := (field? n.kwargs "max").orElse fun _ => n.args[2]?.filter isNum
          if min?.isNone ∧ max?.isNone then
            throw s!"node {n.id}: clamp without min or max"
          let (st, cur) ← pure (st, p)
          let (st, cur) ← match min? with
            | some j =>
                let (st, c) := st.emitScalar j outShape
                let (st, cur) ← alignTo st cur outShape
                pure (st.emit [cur, c] .maxElem outShape)
            | none => pure (st, cur)
          let (st, cur) ← match max? with
            | some j =>
                let (st, c) := st.emitScalar j outShape
                let (st, cur) ← alignTo st cur outShape
                pure (st.emit [cur, c] .minElem outShape)
            | none => pure (st, cur)
          .ok (st, some cur)
      | "torch.triu" | "torch.tril" =>
          throw s!"node {n.id}: {n.target} has no IR op in this TorchLean \
            (triu/tril removed in upgrade)"
      | "torch.norm" =>
          -- L2 / Frobenius only: ‖x‖ = sqrt(Σ x²), full or along a dim.
          (match field? n.kwargs "p" with
           | some j =>
               let ok := j.compress = "2" ∨ j.compress = "2.0" ∨ j.compress = "\"fro\""
               unless ok do
                 throw s!"node {n.id}: torch.norm p={j.compress} not supported (L2/fro only)"
           | none => pure ())
          let p ← argParent st n 0
          let inShape ← parentShape st p
          let (st, x2) := st.emit [p, p] .mul_elem inShape
          match ← dimOf? n (shapeRank inShape) with
          | none =>
              let (st, total) := st.emit [x2] .sum .scalar
              .ok (Prod.map id some (st.emit [total] .sqrt .scalar))
          | some d =>
              let inDims := shapeDims inShape
              let reducedShape := Shape.ofList (dropAxis inDims d)
              let (st, r) := st.emit [x2] (.reduceSum d) reducedShape
              if keepdimOf n then
                let (st, rt) := st.emit [r] .sqrt reducedShape
                .ok (Prod.map id some
                  (st.emit [rt] (.reshape reducedShape outShape) outShape))
              else
                .ok (Prod.map id some (st.emit [r] .sqrt outShape))
      | "torch.einsum" =>
          -- Trailing-axis contraction with a rank-2 rhs (`"bijl,lk->bijk"`-style):
          -- lower to reshape ∘ matmul ∘ reshape.
          let eq ← match n.args[0]? >>= (·.getStr?.toOption) with
            | some s => pure s
            | none => throw s!"node {n.id}: einsum without an equation string"
          let a ← argParent st n 1
          let b ← argParent st n 2
          let bad := s!"node {n.id}: einsum `{eq}` not in the translation table \
            (only trailing-axis contraction with a rank-2 rhs)"
          match eq.splitOn "->" with
          | [lhs, out] =>
              match lhs.splitOn "," with
              | [t1, t2] =>
                  let t1c := t1.toList
                  let t2c := t2.toList
                  let outc := out.toList
                  let matches' :=
                    t2c.length = 2 ∧ t1c.length ≥ 1 ∧
                    t1c.getLast? = t2c[0]? ∧
                    outc = t1c.dropLast ++ t2c.drop 1
                  unless matches' do throw bad
                  let aShape ← parentShape st a
                  let aDims := shapeDims aShape
                  let l := (aDims.getLast?).getD 0
                  let flat := aDims.dropLast.foldl (· * ·) 1
                  let bShape ← parentShape st b
                  let k := (shapeDims bShape).getD 1 0
                  let s2a := Shape.ofList [flat, l]
                  let (st, ar) := st.emit [a] (.reshape aShape s2a) s2a
                  let mm := Shape.ofList [flat, k]
                  let (st, m) := st.emit [ar, b] .matmul mm
                  .ok (Prod.map id some (st.emit [m] (.reshape mm outShape) outShape))
              | _ => throw bad
          | _ => throw bad
      | "torch.nn.functional.leaky_relu" =>
          let p ← argParent st n 0
          let slope := (((field? n.kwargs "negative_slope").orElse fun _ =>
            n.args[1]?.filter isNum).map (·.compress)).getD "0.01"
          .ok (Prod.map id some (lowerLeakyRelu st p slope outShape))
      | "torch.nn.functional.hardtanh" =>
          let p ← argParent st n 0
          let lo := (((field? n.kwargs "min_val").orElse fun _ =>
            n.args[1]?.filter isNum).map (·.compress)).getD "-1"
          let hi := (((field? n.kwargs "max_val").orElse fun _ =>
            n.args[2]?.filter isNum).map (·.compress)).getD "1"
          .ok (Prod.map id some (lowerHardtanh st p lo hi outShape))
      | "torch.nn.functional.gelu" =>
          let p ← argParent st n 0
          let approx := ((field? n.kwargs "approximate").bind (·.getStr?.toOption)).getD "none"
          .ok (Prod.map id some (← lowerGelu st p approx outShape))
      | "torch.nn.functional.mish" =>
          let p ← argParent st n 0
          .ok (Prod.map id some (lowerMish st p outShape))
      | "torch.nn.functional.hardswish" =>
          let p ← argParent st n 0
          .ok (Prod.map id some (lowerHardswish st p outShape))
      | "torch.nn.functional.silu" =>
          -- silu(x) = x · sigmoid(x)
          let p ← argParent st n 0
          let (st, s') := st.emit [p] .sigmoid outShape
          .ok (Prod.map id some (st.emit [p, s'] .mul_elem outShape))
      | "torch.logsumexp" =>
          -- logsumexp(x, dim) = log(Σ_dim exp(x))
          let p ← argParent st n 0
          let inShape ← parentShape st p
          let inDims := shapeDims inShape
          match ← dimsOf? n inDims.length with
          | none => throw s!"node {n.id}: logsumexp without dim"
          | some ds =>
              let (st, e) := st.emit [p] .exp inShape
              let sorted := (ds.toArray.qsort (· > ·)).toList
              let (st, r, rDims) := emitReduceChain st e inDims sorted .reduceSum
              let (st, l) := st.emit [r] .log (Shape.ofList rDims)
              if keepdimOf n then
                .ok (Prod.map id some
                  (st.emit [l] (.reshape (Shape.ofList rDims) outShape) outShape))
              else
                .ok (st, some l)
      | "torch.nn.functional.hardsigmoid" =>
          -- hardsigmoid(x) = min(max(x + 3, 0), 6) / 6
          let p ← argParent st n 0
          let (st, three) := st.emitScalarLit "3" outShape
          let (st, a) := st.emit [p, three] .add outShape
          let (st, zeroC) := st.emitScalarLit "0" outShape
          let (st, mx) := st.emit [a, zeroC] .maxElem outShape
          let (st, six) := st.emitScalarLit "6" outShape
          let (st, mn) := st.emit [mx, six] .minElem outShape
          let (st, sixth) := st.emitScalarLit "1/6" outShape
          .ok (Prod.map id some (st.emit [mn, sixth] .mul_elem outShape))
      | "torch.nn.functional.softplus" =>
          -- softplus(x) = log(1 + exp(x))  (β = 1, no threshold cutoff)
          let p ← argParent st n 0
          let (st, e) := st.emit [p] .exp outShape
          let (st, one) := st.emitScalarLit "1" outShape
          let (st, a) := st.emit [e, one] .add outShape
          .ok (Prod.map id some (st.emit [a] .log outShape))
      | "torch.nn.functional.elu" | "torch.selu" | "torch.nn.functional.selu" =>
          -- elu(x)  = relu(x) + min(α·(exp(x) − 1), 0)
          -- selu(x) = scale · elu(x)  with the fixed SELU constants
          let isSelu := n.target ≠ "torch.nn.functional.elu"
          let p ← argParent st n 0
          let alpha :=
            if isSelu then "1.6732632423543772848170429916717"
            else (((field? n.kwargs "alpha").orElse fun _ =>
              n.args[1]?.filter isNum).map (·.compress)).getD "1"
          let (st, e) := st.emit [p] .exp outShape
          let (st, one) := st.emitScalarLit "1" outShape
          let (st, em1) := st.emit [e, one] .sub outShape
          let (st, aC) := st.emitScalarLit alpha outShape
          let (st, am) := st.emit [aC, em1] .mul_elem outShape
          let (st, zeroC) := st.emitScalarLit "0" outShape
          let (st, neg) := st.emit [am, zeroC] .minElem outShape
          let (st, r) := st.emit [p] .relu outShape
          let (st, elu) := st.emit [r, neg] .add outShape
          if isSelu then
            let (st, sC) := st.emitScalarLit "1.0507009873554804934193349852946" outShape
            .ok (Prod.map id some (st.emit [sC, elu] .mul_elem outShape))
          else
            .ok (st, some elu)
      | "torch.nn.functional.smooth_l1_loss" =>
          -- With β = 1: mean(0.5·min(|d|,1)² + max(|d|−1, 0)), d = a − b.
          (match field? n.kwargs "beta" with
           | some j =>
               unless j.compress = "1.0" ∨ j.compress = "1" do
                 throw s!"node {n.id}: smooth_l1_loss beta {j.compress} not supported"
           | none => pure ())
          if let some r := field? n.kwargs "reduction" then
            unless r.getStr?.toOption = some "mean" do
              throw s!"node {n.id}: smooth_l1_loss reduction {r.compress} not supported"
          let a ← argParent st n 0
          let b ← argParent st n 1
          let s ← parentShape st a
          let (st, d) := st.emit [a, b] .sub s
          let (st, ad) := st.emit [d] .abs s
          let (st, one) := st.emitScalarLit "1" s
          let (st, mn) := st.emit [ad, one] .minElem s
          let (st, sq) := st.emit [mn, mn] .mul_elem s
          let (st, half) := st.emitScalarLit "0.5" s
          let (st, hsq) := st.emit [half, sq] .mul_elem s
          let (st, dm1) := st.emit [ad, one] .sub s
          let (st, zeroC) := st.emitScalarLit "0" s
          let (st, mx) := st.emit [dm1, zeroC] .maxElem s
          let (st, tot) := st.emit [hsq, mx] .add s
          let (st, total) := st.emit [tot] .sum .scalar
          let (st, c) := st.emitScalarLit s!"1/{Spec.Shape.size s}" .scalar
          .ok (Prod.map id some (st.emit [total, c] .mul_elem .scalar))
      | "torch.nn.functional.kl_div" =>
          -- kl_div(log_pred, target) pointwise = target · (log(target) − log_pred);
          -- reduction 'batchmean' divides the sum by the batch size, 'mean' by numel.
          if let some lt := field? n.kwargs "log_target" then
            unless lt.getBool?.toOption = some false do
              throw s!"node {n.id}: kl_div log_target=true not supported"
          let denomOf (s : Shape) : Except String Nat := do
            match (field? n.kwargs "reduction").bind (·.getStr?.toOption) with
            | some "batchmean" => pure ((Shape.toList s).headD 1)
            | some "mean" | none => pure (Spec.Shape.size s)
            | some r => throw s!"node {n.id}: kl_div reduction `{r}` not supported"
          let a ← argParent st n 0
          let b ← argParent st n 1
          let s ← parentShape st a
          let denom ← denomOf s
          let (st, lb) := st.emit [b] .log s
          let (st, d) := st.emit [lb, a] .sub s
          let (st, m) := st.emit [b, d] .mul_elem s
          let (st, total) := st.emit [m] .sum .scalar
          let (st, c) := st.emitScalarLit s!"1/{denom}" .scalar
          .ok (Prod.map id some (st.emit [total, c] .mul_elem .scalar))
      | "torch.unsqueeze" =>
          let p ← argParent st n 0
          let inShape ← parentShape st p
          .ok (Prod.map id some (st.emit [p] (.reshape inShape outShape) outShape))
      | "torch.softmax" | "torch.nn.functional.softmax" =>
          let p ← argParent st n 0
          let rank := (← parentShape st p) |> shapeRank
          match ← dimOf? n rank with
          | some d => .ok (Prod.map id some (st.emit [p] (.softmax d) outShape))
          | none => throw s!"node {n.id}: softmax without dim"
      | "torch.log_softmax" | "torch.nn.functional.log_softmax" =>
          -- Composite lowering: softmax(d) then log. (The torchlean.ir.v1 adapter
          -- silently mistranslated this target; here it is an explicit table entry.)
          let p ← argParent st n 0
          let inShape ← parentShape st p
          match ← dimOf? n (shapeRank inShape) with
          | some d =>
              let (st, sm) := st.emit [p] (.softmax d) inShape
              .ok (Prod.map id some (st.emit [sm] .log outShape))
          | none => throw s!"node {n.id}: log_softmax without dim"
      | "torch.sum" | "torch.mean" =>
          lowerSumMean st n (n.target = "torch.sum") outShape
      | "torch.flatten" =>
          -- Flatten (any start_dim/end_dim): a pure reshape to the traced output shape.
          let p ← argParent st n 0
          let inShape ← parentShape st p
          .ok (Prod.map id some (st.emit [p] (.reshape inShape outShape) outShape))
      | "torch.nn.functional.adaptive_avg_pool1d" | "torch.nn.functional.adaptive_avg_pool2d"
      | "torch.nn.functional.adaptive_avg_pool3d" =>
          let d := if n.target.endsWith "1d" then 1 else if n.target.endsWith "2d" then 2 else 3
          let outSizeJson ← match (field? n.kwargs "output_size").orElse fun _ => n.args[1]? with
            | some j => pure j
            | none => throw s!"node {n.id}: adaptive_avg_pool without output_size"
          let outSize ← natsOrReplicate s!"node {n.id}: output_size" d outSizeJson
          let p ← argParent st n 0
          let inShape ← parentShape st p
          let spatial := (Shape.toList inShape).drop 2
          let kernel ← (spatial.zip outSize).mapM fun (i, o) => do
            if o = 0 ∨ i % o ≠ 0 then
              throw s!"node {n.id}: adaptive pooling with non-divisible sizes ({i} → {o})"
            pure (i / o)
          .ok (Prod.map id some
            (st.emit [p] (.avgPool (windowConfigOfLists kernel kernel (List.replicate d 0))) outShape))
      | "torch.cat" =>
          -- args[0] is a list of tensor refs; dim from kwargs or args[1].
          let parts ← match n.args[0]? >>= (·.getArr?.toOption) with
            | some arr => arr.toList.mapM fun a =>
                match nodeRef? a with
                | some fxId => st.resolve fxId
                | none => throw s!"node {n.id}: cat element is not a tensor: {a.compress}"
            | none => throw s!"node {n.id}: cat expects a list of tensors"
          let rank ← match parts.head? with
            | some p0 => do pure (shapeRank (← parentShape st p0))
            | none => throw s!"node {n.id}: cat with no inputs"
          match ← dimOf? n rank with
          | some d => .ok (Prod.map id some (st.emit parts (.concat d) outShape))
          | none => .ok (Prod.map id some (st.emit parts (.concat 0) outShape))
      | t => throw s!"node {n.id}: call_function target `{t}` not in the translation table"
  | "call_method" =>
      match n.target with
      | "Tensor.sum" | "Tensor.mean" =>
          lowerSumMean st n (n.target = "Tensor.sum") outShape
      | "Tensor.clone" =>
          -- Pure value copy: pass-through at the IR's value level.
          let p ← argParent st n 0
          .ok (st, some p)
      | "Tensor.detach" =>
          let p ← argParent st n 0
          .ok (Prod.map id some (st.emit [p] .detach outShape))
      | "Tensor.size" =>
          -- Sizes are statically known from the trace: fold to metadata.
          let p ← argParent st n 0
          let dims := shapeDims (← parentShape st p)
          match n.args[1]? with
          | none => .ok (st.putMeta n.id (toJson dims), none)
          | some dj =>
              let d ← intOf s!"node {n.id}: size dim" dj
              let d := if d < 0 then d + dims.length else d
              match dims[d.toNat]? with
              | some v => .ok (st.putMeta n.id (toJson v), none)
              | none => throw s!"node {n.id}: size dim {d} out of range"
      | "Tensor.narrow" =>
          throw s!"node {n.id}: Tensor.narrow has no IR op in this TorchLean \
            (narrow removed in upgrade)"
      | "Tensor.select" =>
          throw s!"node {n.id}: Tensor.select has no IR op in this TorchLean \
            (its narrow lowering was removed in upgrade)"
      | "Tensor.view" | "Tensor.reshape" | "Tensor.squeeze" =>
          -- Pure data-movement-free reshapes; the target shape comes from the traced metadata.
          let p ← argParent st n 0
          let inShape ← parentShape st p
          .ok (Prod.map id some (st.emit [p] (.reshape inShape outShape) outShape))
      | "Tensor.transpose" =>
          let p ← argParent st n 0
          let inShape ← parentShape st p
          let rank := shapeRank inShape
          let normDim (i : Nat) : Except String Nat := do
            let d ← intOf s!"node {n.id}: transpose dim {i}"
              (n.args[i]?.getD Json.null)
            let d := if d < 0 then d + rank else d
            if 0 ≤ d ∧ d < rank then .ok d.toNat
            else throw s!"node {n.id}: transpose dim {d} out of range for rank {rank}"
          let d0 ← normDim 1
          let d1 ← normDim 2
          let dims := if d0 ≤ d1 then (d0, d1) else (d1, d0)
          if rank = 2 ∧ dims = (0, 1) then
            .ok (Prod.map id some (st.emit [p] (.transpose 0 1) outShape))
          else if rank = 3 ∧ dims = (1, 2) then
            .ok (Prod.map id some (st.emit [p] (.transpose 1 2) outShape))
          else
            throw s!"node {n.id}: transpose of dims {dims} at rank {rank} \
              not in the translation table (general permute lowering not wired)"
      | "Tensor.flip" =>
          let p ← argParent st n 0
          let inShape ← parentShape st p
          let rank := shapeRank inShape
          let axJson ← match (field? n.kwargs "dims").orElse fun _ => n.args[1]? with
            | some j => pure j
            | none => throw s!"node {n.id}: flip without dims"
          let axInt ← match axJson.getInt?.toOption with
            | some v => pure v
            | none =>
                match axJson.getArr?.toOption with
                | some arr =>
                    if h : arr.size = 1 then intOf s!"node {n.id}: flip dim" arr[0]
                    else throw s!"node {n.id}: multi-axis flip not in the translation table"
                | none => throw s!"node {n.id}: flip dims is not an int or list"
          let axInt := if axInt < 0 then axInt + rank else axInt
          if 0 ≤ axInt ∧ axInt < rank then
            throw s!"node {n.id}: Tensor.flip has no IR op in this TorchLean \
              (flip removed in upgrade)"
          else
            throw s!"node {n.id}: flip dim {axInt} out of range for rank {rank}"
      | "Tensor.unsqueeze" =>
          let p ← argParent st n 0
          let inShape ← parentShape st p
          .ok (Prod.map id some (st.emit [p] (.reshape inShape outShape) outShape))
      | t => throw s!"node {n.id}: call_method target `{t}` not in the translation table"
  | "get_attr" =>
      -- Module parameters/buffers accessed directly (bias-add patterns and the like) become
      -- `const` nodes: the analyzer records their shape; values live in the payload store.
      match n.attrShape? with
      | some dims =>
          let s := Shape.ofList dims
          .ok (Prod.map id some (st.emit [] (.const s) s))
      | none =>
          throw s!"node {n.id}: get_attr `{n.target}` has no recorded attr_tensor shape \
            (non-tensor attribute?)"
  | op => throw s!"node {n.id}: unknown FX opcode `{op}`"
where
  shapeRank (s : Shape) : Nat := (shapeDims s).length
  shapeDims : Shape → List Nat
    | .scalar => []
    | .dim n rest => n :: shapeDims rest

/-- Translate a parsed kv.fxir.v1 payload into a validated `FxGraph`. -/
def translate (j : Json) : Except String FxGraph := do
  let format ← (← field "root" j "format").getStr?
  unless format = "kv.fxir.v1" do throw s!"unsupported format `{format}` (expected kv.fxir.v1)"
  let nodesJson ← match (← field "root" j "nodes").getArr? with
    | .ok a => pure a
    | .error _ => throw "root.nodes is not an array"
  let mut st : TState := {}
  let mut idx := 0
  for nj in nodesJson do
    let n ← parseFxNode nj
    unless n.id = idx do throw s!"node ids must be dense and ordered (node {n.id} at index {idx})"
    let (st', v) ← translateNode st n
    st := { st' with fxToIr := st'.fxToIr.push v }
    idx := idx + 1
  let inputIds := st.inputIds.toList
  if inputIds.isEmpty ∧ st.idxInputIds.isEmpty then throw "graph has no input placeholder"
  let outputId ← match st.outputId with
    | some o => pure o
    | none => throw "graph has no output node"
  let g : NN.IR.Graph := { nodes := st.irNodes }
  -- Same validation the torchlean.ir.v1 importer applies: structure + shape
  -- inference. (The Regime-1 index-discipline check went away with the
  -- inputIdx/gatherRows ops in the TorchLean upgrade.)
  g.checkWellFormed
  g.checkShapes
  .ok { graph := g, inputIds, idxInputIds := st.idxInputIds.toList, outputId,
        scalarConsts := st.scalarConsts.toList }

/-! ## `ToExpr` instances (to define imported graphs as constants) -/

private def shapeToExpr : Shape → Expr
  | .scalar => mkConst ``Shape.scalar
  | .dim n s => mkApp2 (mkConst ``Shape.dim) (toExpr n) (shapeToExpr s)

instance : ToExpr Shape where
  toExpr := shapeToExpr
  toTypeExpr := mkConst ``Shape

/-- Rebuild a rank-vector's list (for reflecting Window/Conv configs). -/
private def natVecToList : {n : Nat} → Spec.Tensor Nat (.dim n .scalar) → List Nat
  | n, .dim f => (List.finRange n).map fun i =>
      match f i with | .scalar v => v

private def windowCfgExpr (cfg : NN.IR.WindowConfig) : Expr :=
  mkApp3 (mkConst ``windowConfigOfLists)
    (toExpr (natVecToList cfg.kernel)) (toExpr (natVecToList cfg.stride))
    (toExpr (natVecToList cfg.padding))

private def convCfgExpr (cfg : NN.IR.ConvConfig) : Expr :=
  mkAppN (mkConst ``convConfigOfLists)
    #[toExpr (natVecToList cfg.kernel), toExpr (natVecToList cfg.stride),
      toExpr (natVecToList cfg.padding), toExpr (natVecToList cfg.dilation),
      toExpr cfg.groups, toExpr cfg.channelAxis, toExpr cfg.inChannels,
      toExpr cfg.outChannels]

private def opKindToExpr : OpKind → Expr
  | .input => mkConst ``OpKind.input
  | .const s => mkApp (mkConst ``OpKind.const) (toExpr s)
  | .permute l => mkApp (mkConst ``OpKind.permute) (toExpr l)
  | .transpose a b => mkApp2 (mkConst ``OpKind.transpose) (toExpr a) (toExpr b)
  | .detach => mkConst ``OpKind.detach
  | .randUniform n => mkApp (mkConst ``OpKind.randUniform) (toExpr n)
  | .bernoulliMask n => mkApp (mkConst ``OpKind.bernoulliMask) (toExpr n)
  | .add => mkConst ``OpKind.add
  | .sub => mkConst ``OpKind.sub
  | .mul_elem => mkConst ``OpKind.mul_elem
  | .abs => mkConst ``OpKind.abs
  | .sqrt => mkConst ``OpKind.sqrt
  | .inv => mkConst ``OpKind.inv
  | .maxElem => mkConst ``OpKind.maxElem
  | .minElem => mkConst ``OpKind.minElem
  | .maxPool cfg => mkApp (mkConst ``OpKind.maxPool) (windowCfgExpr cfg)
  | .avgPool cfg => mkApp (mkConst ``OpKind.avgPool) (windowCfgExpr cfg)
  | .broadcastTo s₁ s₂ => mkApp2 (mkConst ``OpKind.broadcastTo) (toExpr s₁) (toExpr s₂)
  | .reduceSum a => mkApp (mkConst ``OpKind.reduceSum) (toExpr a)
  | .reduceMean a => mkApp (mkConst ``OpKind.reduceMean) (toExpr a)
  | .sum => mkConst ``OpKind.sum
  | .matmul => mkConst ``OpKind.matmul
  | .linear => mkConst ``OpKind.linear
  | .conv cfg => mkApp (mkConst ``OpKind.conv) (convCfgExpr cfg)
  | .batchNormEval a c => mkApp2 (mkConst ``OpKind.batchNormEval) (toExpr a) (toExpr c)
  | .relu => mkConst ``OpKind.relu
  | .tanh => mkConst ``OpKind.tanh
  | .sigmoid => mkConst ``OpKind.sigmoid
  | .exp => mkConst ``OpKind.exp
  | .log => mkConst ``OpKind.log
  | .sin => mkConst ``OpKind.sin
  | .cos => mkConst ``OpKind.cos
  | .softmax a => mkApp (mkConst ``OpKind.softmax) (toExpr a)
  | .hardMaskedSoftmax _ =>
      -- Never emitted by this importer; reflection is only reached for nodes
      -- the lowering above produced.
      panic! "opKindToExpr: hardMaskedSoftmax is never emitted by the fx importer"
  | .layernorm a => mkApp (mkConst ``OpKind.layernorm) (toExpr a)
  | .reshape s₁ s₂ => mkApp2 (mkConst ``OpKind.reshape) (toExpr s₁) (toExpr s₂)
  | .flatten s => mkApp (mkConst ``OpKind.flatten) (toExpr s)
  | .concat a => mkApp (mkConst ``OpKind.concat) (toExpr a)
  | .mseLoss => mkConst ``OpKind.mseLoss

instance : ToExpr OpKind where
  toExpr := opKindToExpr
  toTypeExpr := mkConst ``OpKind

instance : ToExpr NN.IR.Node where
  toExpr n :=
    mkApp4 (mkConst ``NN.IR.Node.mk)
      (toExpr n.id) (toExpr n.parents) (toExpr n.kind) (toExpr n.outShape)
  toTypeExpr := mkConst ``NN.IR.Node

instance : ToExpr NN.IR.Graph where
  toExpr g := mkApp (mkConst ``NN.IR.Graph.mk) (toExpr g.nodes)
  toTypeExpr := mkConst ``NN.IR.Graph

private def natStringProdToExpr (p : Nat × String) : Expr :=
  mkApp4 (mkConst ``Prod.mk [Level.zero, Level.zero])
    (mkConst ``Nat) (mkConst ``String) (toExpr p.1) (toExpr p.2)

instance : ToExpr (Nat × String) where
  toExpr := natStringProdToExpr
  toTypeExpr := mkApp2 (mkConst ``Prod [Level.zero, Level.zero]) (mkConst ``Nat) (mkConst ``String)

instance : ToExpr FxGraph where
  toExpr fg :=
    mkAppN (mkConst ``FxGraph.mk)
      #[toExpr fg.graph, toExpr fg.inputIds, toExpr fg.idxInputIds, toExpr fg.outputId,
        toExpr fg.scalarConsts]
  toTypeExpr := mkConst ``FxGraph

/-! ## The import command -/

open Lean.Elab Lean.Elab.Command in
/--
`#import_fx_graph name from "path/to/artifact.fxir.json"` reads a kv.fxir.v1
artifact, translates it to TorchLean IR, validates it (`checkWellFormed` +
`checkShapes`), and defines `name : FxGraph`. Failures are compile errors.
-/
elab "#import_fx_graph " name:ident " from " path:str : command => do
  let pathStr := path.getString
  let contents ←
    try IO.FS.readFile ⟨pathStr⟩
    catch e => throwErrorAt path "#import_fx_graph: cannot read {pathStr}: {e.toMessageData}"
  let json ← match Json.parse contents with
    | .ok j => pure j
    | .error e => throwErrorAt path "#import_fx_graph: {pathStr} is not JSON: {e}"
  match translate json with
  | .error e => throwErrorAt path "#import_fx_graph: translation of {pathStr} failed:\n{e}"
  | .ok fg =>
      let declName := (← getCurrNamespace) ++ name.getId
      let decl := Declaration.defnDecl {
        name := declName
        levelParams := []
        type := Lean.mkConst ``FxGraph
        value := toExpr fg
        hints := .abbrev
        safety := .safe
      }
      liftTermElabM do
        addAndCompile decl
        enableRealizationsForConst declName
      logInfo m!"{declName} : FxGraph — {fg.graph.nodes.size} IR nodes \
        (inputs {fg.inputIds}, index inputs {fg.idxInputIds}, output {fg.outputId}; \
        checkWellFormed/checkShapes/checkIndexDiscipline: ok)"

end KernelValidation.FxIR
