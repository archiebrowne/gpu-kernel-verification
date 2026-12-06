/-
  SpecFusion: shared machinery for COMPOSITE elementwise spec modules.

  The fx importer desugars activations like `hardsigmoid` or `elu` into
  multi-node IR chains over ONE input plus broadcast scalar literals
  (`KernelValidation/FxImport.lean`, "Shared activation lowerings"). The
  evaluator denotes each node with `Tensor.mapSpec` / `Tensor.map2Spec` /
  `Spec.fill`-shaped terms, so the graph's denotation is an elementwise DAG.
  The generated spec module must land that DAG on `mapSpec spec` for a single
  scalar `spec` — the fusion lemmas below normalize any such DAG:

  - `map2Spec` over two maps of the SAME input fuses to one `mapSpec`;
  - a `Spec.fill` operand is absorbed as a constant argument;
  - nested `mapSpec`s compose.

  The constant payload for the importer's scalar literals is rendered
  explicitly by the generator (`scripts/generate-spec-module.py` probes the
  imported graph's `scalarConsts` for the authoritative node ids/values).
-/
import KernelValidation.FxImport
import NN.IR.Semantics

namespace KernelValidation.SpecFusion

open Spec
open Spec.Tensor
open NN.IR

variable {α : Type} [Context α]

/-! ## Fusion lemmas (structural induction over the tensor tree) -/

omit [Context α] in
@[simp] theorem mapSpec_mapSpec (f g : α → α) {s : Shape} (x : Tensor α s) :
    mapSpec f (mapSpec g x) = mapSpec (fun a => f (g a)) x := by
  induction s with
  | scalar => cases x with | scalar a => rfl
  | dim n inner ih =>
      cases x with
      | dim xs =>
          simp only [mapSpec]
          exact congrArg _ (funext fun i => ih (xs i))

omit [Context α] in
/-- The central fusion step: a pointwise binary op whose two operands are
maps of the SAME tensor is a single map. -/
@[simp] theorem map2Spec_map_map (f : α → α → α) (g h : α → α)
    {s : Shape} (x : Tensor α s) :
    map2Spec f (mapSpec g x) (mapSpec h x)
      = mapSpec (fun a => f (g a) (h a)) x := by
  induction s with
  | scalar => cases x with | scalar a => rfl
  | dim n inner ih =>
      cases x with
      | dim xs =>
          simp only [mapSpec, map2Spec]
          exact congrArg _ (funext fun i => ih (xs i))

omit [Context α] in
@[simp] theorem map2Spec_self (f : α → α → α) {s : Shape} (x : Tensor α s) :
    map2Spec f x x = mapSpec (fun a => f a a) x := by
  induction s with
  | scalar => cases x with | scalar a => rfl
  | dim n inner ih =>
      cases x with
      | dim xs =>
          simp only [mapSpec, map2Spec]
          exact congrArg _ (funext fun i => ih (xs i))

omit [Context α] in
@[simp] theorem map2Spec_map_left (f : α → α → α) (g : α → α)
    {s : Shape} (x y : Tensor α s) :
    map2Spec f (mapSpec g x) y = map2Spec (fun a b => f (g a) b) x y := by
  induction s with
  | scalar => cases x with | scalar a => cases y with | scalar b => rfl
  | dim n inner ih =>
      cases x with
      | dim xs =>
          cases y with
          | dim ys =>
              simp only [mapSpec, map2Spec]
              exact congrArg _ (funext fun i => ih (xs i) (ys i))

omit [Context α] in
@[simp] theorem map2Spec_map_right (f : α → α → α) (g : α → α)
    {s : Shape} (x y : Tensor α s) :
    map2Spec f x (mapSpec g y) = map2Spec (fun a b => f a (g b)) x y := by
  induction s with
  | scalar => cases x with | scalar a => cases y with | scalar b => rfl
  | dim n inner ih =>
      cases x with
      | dim xs =>
          cases y with
          | dim ys =>
              simp only [mapSpec, map2Spec]
              exact congrArg _ (funext fun i => ih (xs i) (ys i))

omit [Context α] in
/-- A broadcast scalar literal on the RIGHT of a pointwise binary op is a
constant argument. -/
@[simp] theorem map2Spec_fill_right (f : α → α → α) (c : α)
    {s : Shape} (x : Tensor α s) :
    map2Spec f x (Spec.fill c s) = mapSpec (fun a => f a c) x := by
  induction s with
  | scalar => cases x with | scalar a => rfl
  | dim n inner ih =>
      cases x with
      | dim xs =>
          simp only [mapSpec, map2Spec, Spec.fill]
          exact congrArg _ (funext fun i => ih (xs i))

omit [Context α] in
/-- A broadcast scalar literal on the LEFT of a pointwise binary op is a
constant argument (the importer emits scalar-first operands, e.g. `α·(...)`
and Python's `1 + |x|`). -/
@[simp] theorem map2Spec_fill_left (f : α → α → α) (c : α)
    {s : Shape} (x : Tensor α s) :
    map2Spec f (Spec.fill c s) x = mapSpec (fun b => f c b) x := by
  induction s with
  | scalar => cases x with | scalar a => rfl
  | dim n inner ih =>
      cases x with
      | dim xs =>
          simp only [mapSpec, map2Spec, Spec.fill]
          exact congrArg _ (funext fun i => ih (xs i))

omit [Context α] in
@[simp] theorem mapSpec_id {s : Shape} (x : Tensor α s) :
    mapSpec (fun a => a) x = x := by
  induction s with
  | scalar => cases x with | scalar a => rfl
  | dim n inner ih =>
      cases x with
      | dim xs =>
          simp only [mapSpec]
          exact congrArg _ (funext fun i => ih (xs i))

/-- Broadcasting a rank-1 tensor to itself (the `dim_eq .scalar` evidence) is
the identity — needed because the evaluator's `broadcastTo` sticks on a
SYMBOLIC operand (its match sees no constructor), so stepped proofs over
universally-quantified attr constants rewrite with this instead. -/
@[simp] theorem broadcastTo_dim_eq_scalar {n : Nat}
    (t : Tensor α (.dim n .scalar)) :
    Tensor.broadcastTo (Shape.CanBroadcastTo.dim_eq .scalar) t = t := by
  cases t with | dim xs => rfl

/-- A reflexive-length `castDimScalar` is the identity (proof irrelevance) —
the evaluator inserts this cast when reading a payload constant, and stepped
proofs over universally-quantified constants must see through it. -/
@[simp] theorem castDimScalar_self {n : Nat} (h : n = n) (t : Tensor α [n]) :
    Graph.castDimScalar h t = t := rfl

/-! ## Stepped evaluator lemmas

`Graph.denoteAllFrom` is well-founded recursion, so neither `rfl` nor `decide`
can evaluate it, and a single `simp` over a whole multi-node evaluation blows
up elaborator AND kernel memory on the longer composite chains (SELU, the
MinGPT gelu). Generated spec modules instead prove one `Graph.evalAt` fact per
node — `rfl`-checkable, since `evalAt`/`evalNode` are structural — over NAMED
per-node values, and fold the evaluation loop with the lemmas below. Every
proof obligation then stays linear in the graph size. -/

/-- One evaluator step under an already-established `evalAt` fact. -/
theorem denoteAllFrom_step {g : Graph} {payload : Payload α}
    {input : Spec.SomeTensor α} {i : Nat}
    {vals : Array (Spec.SomeTensor α)} {v : Spec.SomeTensor α}
    (h : i < g.nodes.size) (hv : g.evalAt payload input vals i = .ok v) :
    g.denoteAllFrom payload input i vals
      = g.denoteAllFrom payload input (i + 1) (vals.push v) := by
  rw [Graph.denoteAllFrom.eq_1, dif_pos h, hv]; rfl

/-- Evaluator termination once past the last node. -/
theorem denoteAllFrom_stop {g : Graph} {payload : Payload α}
    {input : Spec.SomeTensor α} {i : Nat} {vals : Array (Spec.SomeTensor α)}
    (h : ¬ i < g.nodes.size) :
    g.denoteAllFrom payload input i vals = .ok vals := by
  rw [Graph.denoteAllFrom.eq_1, dif_neg h]; rfl

/-- Land a fully-stepped evaluation on `Graph.denote`'s output lookup. -/
theorem denote_of_denoteAllFrom {g : Graph} {payload : Payload α}
    {outputId : Nat} {input v : Spec.SomeTensor α}
    {vals : Array (Spec.SomeTensor α)}
    (hwf : g.wellFormed = true)
    (hall : g.denoteAllFrom payload input 0 #[] = .ok vals)
    (hv : vals[outputId]? = some v) :
    g.denote payload input outputId = .ok v := by
  simp [Graph.denote, Graph.denoteAll, hwf, hall, hv,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

/-! ### Multi-input (`Graph.denoteWith`) variants

Same stepping discipline over the n-ary evaluator: `evalAtWith` facts are
`rfl`-checkable per node, and these lemmas fold the loop. Used by generated
spec modules for multi-placeholder graphs (matmul, losses). -/

/-- One n-ary evaluator step under an already-established `evalAtWith` fact. -/
theorem denoteAllFromWith_step {g : Graph} {payload : Payload α}
    {inputAt : Nat → Option (Spec.SomeTensor α)} {i : Nat}
    {vals : Array (Spec.SomeTensor α)} {v : Spec.SomeTensor α}
    (h : i < g.nodes.size) (hv : g.evalAtWith payload inputAt vals i = .ok v) :
    g.denoteAllFromWith payload inputAt i vals
      = g.denoteAllFromWith payload inputAt (i + 1) (vals.push v) := by
  rw [Graph.denoteAllFromWith.eq_1, dif_pos h, hv]; rfl

/-- n-ary evaluator termination once past the last node. -/
theorem denoteAllFromWith_stop {g : Graph} {payload : Payload α}
    {inputAt : Nat → Option (Spec.SomeTensor α)} {i : Nat}
    {vals : Array (Spec.SomeTensor α)}
    (h : ¬ i < g.nodes.size) :
    g.denoteAllFromWith payload inputAt i vals = .ok vals := by
  rw [Graph.denoteAllFromWith.eq_1, dif_neg h]; rfl

/-- Land a fully-stepped n-ary evaluation on `Graph.denoteWith`'s output
lookup. `hall` is stated over `g.inputLookup inputs` — exactly the lookup
`denoteAllWith` installs. -/
theorem denoteWith_of_denoteAllFrom {g : Graph} {payload : Payload α}
    {outputId : Nat} {inputs : List (Spec.SomeTensor α)} {v : Spec.SomeTensor α}
    {vals : Array (Spec.SomeTensor α)}
    (hwf : g.wellFormed = true)
    (hall : g.denoteAllFromWith payload (g.inputLookup inputs) 0 #[] = .ok vals)
    (hv : vals[outputId]? = some v) :
    g.denoteWith payload inputs outputId = .ok v := by
  simp [Graph.denoteWith, Graph.denoteAllWith, hwf, hall, hv,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

end KernelValidation.SpecFusion
