#!/usr/bin/env python3
"""generate-spec-module.py -- per-problem Lean spec module from the fx IR.

Reads KernelBenchIR/level<N>/<slug>.fxir.json and emits
KernelValidationSpecs/Level<N>/S<slug>.lean plus a sidecar S<slug>.json that
the import gate reads for the translator's --spec-import/--spec/--spec-valid
wiring.

The module (template validated by hand on 19_ReLU) contains:
  - `#import_fx_graph fxGraph from "<artifact>"` -- the PyTorch program,
    imported and validated by KernelValidation.FxImport (the trusted core);
  - `Scalar := Float32`, `spec : Scalar -> Scalar`, optional `valid`;
  - `op_eq_spec : <TorchLean scalar op> = spec := rfl` -- a compile-time
    guard that `spec` IS TorchLean's op semantics at the kernel dtype (a
    wrong OP_TABLE entry fails the build instead of proving the wrong thing);
  - `graph_denotes_spec` -- machine-checked: the imported graph denotes
    exactly `mapSpec spec`. So a kernel proved against `spec` is proved
    against the PyTorch program, not a hand transcription of it.

Supported today: single-input, single-op unary elementwise chains
(placeholder -> op -> output). Anything else exits 2 with NOT_WIREABLE and a
reason; extending coverage means extending OP_TABLE (and validating the new
entry builds). --build additionally runs
`lake build KernelValidationSpecs.Level<N>.S<slug>` so a table/graph mismatch
surfaces here as SPEC_UNAVAILABLE, never later as a wrong theorem.

Usage:
  generate-spec-module.py --level 1 --problem 19_ReLU [--build] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def resolve_lake() -> str:
    """Same resolution order as scripts/campaign-env.sh: KV_LAKE override,
    then ~/.elan/bin/lake, then whatever `lake` is on PATH."""
    kv = os.environ.get("KV_LAKE")
    if kv:
        return kv
    elan = Path.home() / ".elan/bin/lake"
    if elan.is_file() and os.access(elan, os.X_OK):
        return str(elan)
    return shutil.which("lake") or "lake"

REPO = Path(__file__).resolve().parent.parent

# Per-op trusted-table entry. `spec_body` must be DEFINITIONALLY equal to
# TorchLean's scalar op at Float32 (`guard_lhs = spec := rfl` enforces it).
# `valid` carries the kernel-vs-torch divergence (e.g. NaN) as an explicit
# contract hypothesis; None means the natural kernel forms agree everywhere.
OP_TABLE: dict[str, dict] = {
    "torch.relu": {
        "op": "relu",
        "spec_body": "max x 0",
        "spec_doc": "PyTorch semantics: `relu(x) = max(x, 0)`; at core `Float32` "
                    "the left argument's NaN propagates, and `-0.0` maps to `+0.0`.",
        "guard_lhs": "Activation.Math.reluSpec (α := Scalar)",
        "simp_lemmas": ["Activation.reluSpec", "op_eq_spec"],
        "valid": "x.isNaN = false",
        "valid_doc": "Inputs on which a NaN-dropping kernel (`x > 0 ? x : 0`, "
                     "`fmaxf`) agrees with the torch-faithful `spec`.",
        "checks": [
            "example : (spec (Float32.ofBits 0x7FC00000)).isNaN = true := by decide"
            "  -- NaN propagates",
            "example : (spec (-0.0)).toBits = 0 := by decide"
            "                         -- -0.0 ↦ +0.0",
        ],
        # @[grind] scalar bridges: the kernel forms the translator emits for
        # this op, proved equal to `spec` (guarded by `valid` where the
        # divergence demands it). Proof bodies validated on the velvet433
        # campaign (BridgeRelu.lean / BridgeReLU.lean); order facts come from
        # KernelValidation.FloatLemmas.
        "bridges": [
            '''/-- Kernel bridge (NaN-aware inlined form): the translation of
`v > 0 ? v : (v != v ? v : 0)` equals `spec` on ALL inputs. `@[grind]` so
`loom_solve` closes the per-element step of a NaN-propagating kernel
unconditionally. -/
@[grind]
theorem bridge_ite_nan (v : Scalar) :
    (if v > 0 then v else if v != v then v else 0) = spec v := by
  have hmax : spec v = if v ≤ 0 then (0 : Scalar) else v := rfl
  rw [hmax]
  split_ifs with h1 h2 h3 h4 h5
  · exact absurd h2 (FloatLemmas.zero_lt_imp_not_le_zero v h1)
  · rfl
  · exact absurd h4 (FloatLemmas.bne_self_imp_not_le_zero v h3)
  · rfl
  · rfl
  · exact absurd (FloatLemmas.le_zero_of_not_gt_of_beq_self v h1 (by simpa using h3)) h5''',
            '''section KernelBridge
open Float.Model (UnpackedFloat)

/- `Float32.lt/le : Bool` elaborate to `decide` of the coerced model `Prop`,
which is not symbolically reducible; bridge the Prop level to the unpacked
comparison. -/

private theorem lt_iff (a b : Scalar) :
    a < b ↔ UnpackedFloat.lt a.toModel.unpack b.toModel.unpack = true := by
  show decide (a.toModel < b.toModel) = true ↔ _
  rw [decide_eq_true_eq]
  exact Iff.rfl

private theorem le_iff (a b : Scalar) :
    a ≤ b ↔ UnpackedFloat.le a.toModel.unpack b.toModel.unpack = true := by
  show decide (a.toModel ≤ b.toModel) = true ↔ _
  rw [decide_eq_true_eq]
  exact Iff.rfl

/-- Kernel bridge (plain ternary / `fmaxf` form): on `valid` inputs the
translation of `v > 0 ? v : 0` equals `spec`. The unguarded equality is
REFUTABLE (witness `0x7FC00000`: the kernel yields `+0.0`, `spec` propagates
the NaN), hence the `valid` hypothesis. `@[grind]` so `loom_solve` closes the
per-element step under the contract's validity hypothesis. -/
@[grind]
theorem bridge_ite (v : Scalar) (h : valid v) :
    (if v > 0 then v else 0) = spec v := by
  show (if (0 : Scalar) < v then v else 0) = if v ≤ 0 then 0 else v
  have hnan : v.toModel.unpack.isNaN = false := h
  -- note: `Sign.negative` is the FIRST constructor
  rcases hu : v.toModel.unpack with s | _ | s | ⟨s, m, e, hm⟩
  · -- infinity s
    cases s
    · -- -∞ : ¬(0 < v) and v ≤ 0
      have h1 : ¬((0 : Scalar) < v) := fun hl => by
        have := (lt_iff 0 v).mp hl; rw [FloatLemmas.zero_unpack, hu] at this
        exact Bool.noConfusion (show false = true from this)
      have h2 : v ≤ 0 := (le_iff v 0).mpr (by rw [FloatLemmas.zero_unpack, hu]; rfl)
      rw [if_neg h1, if_pos h2]
    · -- +∞ : 0 < v and ¬(v ≤ 0)
      have h1 : (0 : Scalar) < v := (lt_iff 0 v).mpr (by rw [FloatLemmas.zero_unpack, hu]; rfl)
      have h2 : ¬(v ≤ 0) := fun hl => by
        have := (le_iff v 0).mp hl; rw [FloatLemmas.zero_unpack, hu] at this
        exact Bool.noConfusion (show false = true from this)
      rw [if_pos h1, if_neg h2]
  · -- notANumber: excluded by the validity hypothesis
    rw [hu] at hnan
    exact Bool.noConfusion (show true = false from hnan)
  · -- zero s : ¬(0 < v) and v ≤ 0; both sides are the literal +0
    have h1 : ¬((0 : Scalar) < v) := fun hl => by
      have := (lt_iff 0 v).mp hl; rw [FloatLemmas.zero_unpack, hu] at this
      cases s <;> exact Bool.noConfusion (show false = true from this)
    have h2 : v ≤ 0 := (le_iff v 0).mpr (by rw [FloatLemmas.zero_unpack, hu]; cases s <;> rfl)
    rw [if_neg h1, if_pos h2]
  · -- finite s m e : the sign decides both comparisons
    cases s
    · -- negative finite: ¬(0 < v) and v ≤ 0
      have h1 : ¬((0 : Scalar) < v) := fun hl => by
        have := (lt_iff 0 v).mp hl; rw [FloatLemmas.zero_unpack, hu] at this
        exact Bool.noConfusion (show false = true from this)
      have h2 : v ≤ 0 := (le_iff v 0).mpr (by rw [FloatLemmas.zero_unpack, hu]; rfl)
      rw [if_neg h1, if_pos h2]
    · -- positive finite: 0 < v and ¬(v ≤ 0)
      have h1 : (0 : Scalar) < v := (lt_iff 0 v).mpr (by rw [FloatLemmas.zero_unpack, hu]; rfl)
      have h2 : ¬(v ≤ 0) := fun hl => by
        have := (le_iff v 0).mp hl; rw [FloatLemmas.zero_unpack, hu] at this
        exact Bool.noConfusion (show false = true from this)
      rw [if_pos h1, if_neg h2]

end KernelBridge''',
        ],
    },
    "torch.tanh": {
        "op": "tanh",
        "spec_body": "KIntrinsics.tanhf_spec x",
        "spec_doc": "PyTorch semantics via the shared opaque device symbol: a "
                    "kernel calling `tanhf` names the SAME constant, so the "
                    "equality is meaningful without asserting anything about "
                    "the host libm.",
        "guard_lhs": "Activation.Math.tanhSpec (α := Scalar)",
        "simp_lemmas": ["Activation.tanhSpec", "op_eq_spec"],
        "valid": None,
        "valid_doc": None,
        "checks": [],
        # Kernel form is the same opaque-symbol expression as `spec`; no
        # bridge needed until a candidate's emitted form demands one.
        "bridges": [],
    },
    "torch.sigmoid": {
        "op": "sigmoid",
        "spec_body": "1 / (1 + KIntrinsics.expf_spec (-x))",
        "spec_doc": "PyTorch semantics `1/(1+exp(-x))` with `exp` the shared "
                    "opaque device symbol (`expf_spec`), matching a kernel "
                    "that calls `expf`.",
        "guard_lhs": "Activation.Math.sigmoidSpec (α := Scalar)",
        "simp_lemmas": ["Activation.sigmoidSpec", "op_eq_spec"],
        "valid": None,
        "valid_doc": None,
        "checks": [],
        # Kernel form is the same opaque-symbol expression as `spec`; no
        # bridge needed until a candidate's emitted form demands one.
        "bridges": [],
    },
}

# Aliases: fx records fully-qualified targets; several spellings reach the
# same op.
ALIASES = {
    "torch.nn.functional.relu": "torch.relu",
    "Tensor.relu": "torch.relu",
    "torch.nn.functional.tanh": "torch.tanh",
    "Tensor.tanh": "torch.tanh",
    "torch.nn.functional.sigmoid": "torch.sigmoid",
    "Tensor.sigmoid": "torch.sigmoid",
    "torch.nn.functional.selu": "torch.selu",
}

# ---------------------------------------------------------------------------
# COMPOSITE entries: ops the fx importer DESUGARS into multi-node elementwise
# IR chains (KernelValidation/FxImport.lean, "Shared activation lowerings").
# The generated module mirrors the lowering as a tensor-level `chain`, proves
# the graph denotes it (Softsign-test style, with the scalar-literal payload
# probed from the imported graph), and fuses `chain` to `mapSpec spec` via
# KernelValidation.SpecFusion. A wrong mirror FAILS THE BUILD
# (graph_denotes_chain / chain_eq_mapSpec), so nothing here is trusted.
#
# `mk(consts)` receives the probed literal strings IN EMISSION ORDER and
# returns the chain/spec bodies; `allowed_kwargs` lists fx kwargs the
# importer consumes (values reach the chain via the probe, not via Python).
COMPOSITE_TABLE: dict[str, dict] = {
    "torch.nn.functional.leaky_relu": {
        "kind": "leaky_relu", "n_consts": 1,
        "allowed_kwargs": {"inplace", "negative_slope"},
        "spec_doc": "PyTorch semantics `leaky_relu(x) = relu(x) + slope*(x - relu(x))` "
                    "(the importer's exact lowering), at core Float32.",
    },
    "torch.nn.functional.hardsigmoid": {
        "kind": "hardsigmoid", "n_consts": 4,
        "allowed_kwargs": {"inplace"},
        "spec_doc": "PyTorch semantics `hardsigmoid(x) = min(max(x+3,0),6)/6` "
                    "(the importer lowers the division as `* (1/6)`), at core Float32.",
    },
    "torch.nn.functional.hardtanh": {
        "kind": "hardtanh", "n_consts": 2,
        "allowed_kwargs": {"inplace", "min_val", "max_val"},
        "spec_doc": "PyTorch semantics `hardtanh(x) = min(max(x, lo), hi)`, "
                    "at core Float32.",
    },
    "torch.nn.functional.elu": {
        "kind": "elu", "n_consts": 3,
        "allowed_kwargs": {"inplace", "alpha"},
        "spec_doc": "PyTorch semantics `elu(x) = relu(x) + min(alpha*(exp(x)-1), 0)` "
                    "(the importer's exact lowering; `exp` is the shared opaque "
                    "device symbol), at core Float32.",
    },
    "torch.selu": {
        "kind": "selu", "n_consts": 4,
        "allowed_kwargs": {"inplace"},
        "spec_doc": "PyTorch semantics `selu(x) = scale * elu_alpha(x)` with the "
                    "fixed SELU constants (the importer's exact lowering), at "
                    "core Float32.",
    },
    # gelu: removed -- the upgraded TorchLean IR has no gelu op (exact-erf
    # gelu no longer imports; the tanh-approximate flavor lowers to an
    # elementwise chain and could be wired via the fx-chain path if a
    # problem traces it).
}


def lean_lit(s: str) -> str:
    """Render an importer literal string ('3', '-1', '1/6', '0.01', long
    SELU decimals) as a Lean Scalar literal. The payload AND the chain/spec
    bodies are all rendered through here from the same probed strings, so
    their values agree by construction."""
    neg = s.startswith("-")
    body = s[1:] if neg else s
    if "/" in body:
        num, den = body.split("/", 1)
        core = f"(({num} : Scalar) / {den})"
    else:
        core = f"({body} : Scalar)"
    return f"(-{core})" if neg else core


def mk_composite(kind: str, consts: list[str]) -> dict:
    """Chain/spec bodies mirroring FxImport's lowerings, with the probed
    literal strings in emission order. A drift from the real lowering fails
    the generated module's build."""
    L = [lean_lit(c) for c in consts]
    fill = [f"(Spec.fill {l} ioShape)" for l in L]
    relu_t = "Activation.reluSpec (α := Scalar)"
    relu_s = "Activation.Math.reluSpec"
    if kind == "leaky_relu":            # consts: [slope]
        chain = (f"Tensor.addSpec ({relu_t} x) "
                 f"(Tensor.mulSpec {fill[0]} (Tensor.subSpec x ({relu_t} x)))")
        spec = f"{relu_s} x + {L[0]} * (x - {relu_s} x)"
    elif kind == "hardsigmoid":         # consts: [3, 0, 6, 1/6]
        chain = (f"Tensor.mulSpec (Tensor.minSpec (Tensor.maxSpec "
                 f"(Tensor.addSpec x {fill[0]}) {fill[1]}) {fill[2]}) {fill[3]}")
        spec = f"Min.min (Max.max (x + {L[0]}) {L[1]}) {L[2]} * {L[3]}"
    elif kind == "hardtanh":            # consts: [lo, hi]
        chain = f"Tensor.minSpec (Tensor.maxSpec x {fill[0]}) {fill[1]}"
        spec = f"Min.min (Max.max x {L[0]}) {L[1]}"
    elif kind == "elu":                 # consts: [1, alpha, 0]
        chain = (f"Tensor.addSpec ({relu_t} x) (Tensor.minSpec "
                 f"(Tensor.mulSpec {fill[1]} (Tensor.subSpec (Tensor.expSpec x) "
                 f"{fill[0]})) {fill[2]})")
        spec = (f"{relu_s} x + Min.min ({L[1]} * (MathFunctions.exp x - {L[0]})) "
                f"{L[2]}")
    elif kind == "selu":                # consts: [1, alpha, 0, scale]
        chain = (f"Tensor.mulSpec {fill[3]} (Tensor.addSpec ({relu_t} x) "
                 f"(Tensor.minSpec (Tensor.mulSpec {fill[1]} (Tensor.subSpec "
                 f"(Tensor.expSpec x) {fill[0]})) {fill[2]}))")
        spec = (f"{L[3]} * ({relu_s} x + Min.min ({L[1]} * "
                f"(MathFunctions.exp x - {L[0]})) {L[2]})")
    else:
        raise SystemExit(f"unknown composite kind {kind}")
    return {"chain_body": chain, "spec_body": spec}


# ---------------------------------------------------------------------------
# Generic elementwise fx CHAINS (swish, softsign, MinGPT-gelu, ...): several
# fx nodes, all elementwise, one tensor input. The chain/spec bodies are
# built by walking the fx nodes in id order, mirroring FxImport's lowering
# for each target; literal operands consume the PROBED constant strings in
# emission order, so values match the payload by construction. As with the
# composites, any drift fails the generated module's build.

CHAIN_UNARY = {  # fx target -> (tensor-level fn, scalar fn)
    "torch.sigmoid": ("Activation.sigmoidSpec (α := Scalar)",
                      "Activation.Math.sigmoidSpec"),
    "torch.tanh": ("Activation.tanhSpec (α := Scalar)",
                   "Activation.Math.tanhSpec"),
    "torch.relu": ("Activation.reluSpec (α := Scalar)",
                   "Activation.Math.reluSpec"),
    "torch.abs": ("Tensor.absSpec", "MathFunctions.abs"),
    "torch.exp": ("Tensor.expSpec", "MathFunctions.exp"),
}
CHAIN_BINARY = {  # fx target -> (tensor-level fn, scalar infix)
    "operator.mul": ("Tensor.mulSpec", "*"),
    "torch.mul": ("Tensor.mulSpec", "*"),
    "torch.multiply": ("Tensor.mulSpec", "*"),
    "operator.add": ("Tensor.addSpec", "+"),
    "torch.add": ("Tensor.addSpec", "+"),
    "operator.sub": ("Tensor.subSpec", "-"),
    "torch.sub": ("Tensor.subSpec", "-"),
}
CHAIN_DIV = {"operator.truediv", "torch.div", "torch.divide"}
CHAIN_POW = {"operator.pow", "torch.pow"}
CHAIN_TARGETS = (set(CHAIN_UNARY) | set(CHAIN_BINARY) | CHAIN_DIV | CHAIN_POW)


def classify_chain(mids: list[dict], ph_id: int) -> str | None:
    """None when the mid nodes form a supported elementwise chain; otherwise
    the NOT_WIREABLE reason."""
    for n in mids:
        if n["target"] not in CHAIN_TARGETS:
            return f"op `{n['target']}` not chain-supported"
        if n.get("kwargs"):
            return f"op `{n['target']}` has kwargs {n['kwargs']}"
        args = n.get("args", [])
        if n["target"] in CHAIN_UNARY:
            if len(args) != 1 or not _is_node(args[0]):
                return f"unary `{n['target']}` args not a single node"
        elif n["target"] in CHAIN_POW:
            if (len(args) != 2 or not _is_node(args[0])
                    or _is_node(args[1])
                    or float(args[1]) not in (2.0, 3.0, 4.0)):
                return f"pow args unsupported: {args}"
        else:
            if len(args) != 2 or not any(_is_node(a) for a in args):
                return f"binary `{n['target']}` args unsupported: {args}"
            for a in args:
                if not _is_node(a) and not isinstance(a, (int, float)):
                    return f"binary `{n['target']}` non-numeric literal {a!r}"
    return None


def _is_node(a) -> bool:
    return isinstance(a, dict) and "$node" in a


def mk_fx_chain(mids: list[dict], ph_id: int, out_arg_id: int,
                consts: list[str]) -> dict:
    """Walk the fx nodes in id order, building the tensor-level chain and the
    scalar spec in lockstep with FxImport's lowering. `consts` are the probed
    literal strings in emission order; every literal operand consumes the
    next one (pow exponents emit no const)."""
    it = iter(consts)
    chain: dict[int, str] = {ph_id: "x"}
    spec: dict[int, str] = {ph_id: "x"}

    def operand(a) -> tuple[str, str]:
        if _is_node(a):
            nid = a["$node"]
            return f"({chain[nid]})", f"({spec[nid]})"
        lit = lean_lit(next(it))
        return f"(Spec.fill {lit} ioShape)", lit

    for n in sorted(mids, key=lambda n: n["id"]):
        t, args = n["target"], n.get("args", [])
        if t in CHAIN_UNARY:
            tf, sf = CHAIN_UNARY[t]
            ca, sa = operand(args[0])
            c, s = f"{tf} {ca}", f"{sf} {sa}"
        elif t in CHAIN_BINARY:
            tf, op = CHAIN_BINARY[t]
            ca, sa = operand(args[0])
            cb, sb = operand(args[1])
            c, s = f"{tf} {ca} {cb}", f"{sa} {op} {sb}"
        elif t in CHAIN_DIV:
            ca, sa = operand(args[0])
            cb, sb = operand(args[1])
            c = f"Tensor.mulSpec {ca} (Tensor.invSpec {cb})"
            s = f"{sa} * (1 / {sb})"
        elif t in CHAIN_POW:
            ca, sa = operand(args[0])
            e = int(float(args[1]))
            c, s = f"Tensor.mulSpec {ca} {ca}", f"{sa} * {sa}"
            for _ in range(e - 2):
                c, s = f"Tensor.mulSpec ({c}) {ca}", f"({s}) * {sa}"
        else:  # unreachable after classify_chain
            raise SystemExit(f"chain builder: unsupported target {t}")
        chain[n["id"]], spec[n["id"]] = c, s

    leftover = list(it)
    if leftover:
        print(f"SPEC_UNAVAILABLE: chain mirror consumed too few constants "
              f"(leftover {leftover}); importer lowering changed?",
              file=sys.stderr)
        sys.exit(2)
    return {"chain_body": chain[out_arg_id], "spec_body": spec[out_arg_id]}


def probe_graph(artifact: Path) -> tuple[list[tuple[int, list[int], str, list[int]]],
                                          list[tuple[int, str]], int]:
    """Ask Lean for the AUTHORITATIVE imported-graph structure: the IR nodes
    (id, parent ids, op tag, outShape dims), the (const node id, literal
    string) pairs in emission order, and the output node id. No Python mirror
    of the importer's node-id assignment or lowering."""
    import re as _re
    probe_dir = REPO / ".campaign"
    probe_dir.mkdir(exist_ok=True)
    pf = probe_dir / f"spec-probe-{artifact.stem.replace('.fxir', '')}.lean"
    pf.write_text(
        "import KernelValidation.FxImport\n"
        "open KernelValidation.FxIR\n"
        f"#import_fx_graph g from \"{artifact.relative_to(REPO)}\"\n"
        "#eval \"NODES\"\n"
        "#eval g.graph.nodes.map (fun n => "
        "(n.id, n.parents.toList, n.kind.tag, Spec.Shape.toList n.outShape))\n"
        "#eval \"CONSTS\"\n"
        "#eval g.scalarConsts\n"
        "#eval \"OUTPUT\"\n"
        "#eval g.outputId\n")
    r = subprocess.run([resolve_lake(), "env", "lean", str(pf)], cwd=REPO,
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise SystemExit(f"SPEC_UNAVAILABLE: graph probe failed:\n"
                         f"{(r.stdout + r.stderr)[-2000:]}")
    try:
        nodes_txt = r.stdout.split('"NODES"', 1)[1].split('"CONSTS"', 1)[0]
        consts_txt = r.stdout.split('"CONSTS"', 1)[1].split('"OUTPUT"', 1)[0]
        out_txt = r.stdout.split('"OUTPUT"', 1)[1]
    except IndexError:
        raise SystemExit(f"SPEC_UNAVAILABLE: graph probe output unparseable:\n"
                         f"{r.stdout[-2000:]}")
    nodes = [(int(i), [int(p) for p in ps.split(",") if p.strip()], tag,
              [int(d) for d in dims.split(",") if d.strip()])
             for i, ps, tag, dims in
             _re.findall(r"\((\d+),\s*\[([\d,\s]*)\],\s*\"([^\"]+)\",\s*\[([\d,\s]*)\]\)",
                         nodes_txt)]
    consts = [(int(i), v) for i, v in
              _re.findall(r"\((\d+),\s*\"([^\"]*)\"\)", consts_txt)]
    out_m = _re.search(r"(\d+)", out_txt)
    if not nodes or out_m is None:
        raise SystemExit(f"SPEC_UNAVAILABLE: graph probe output unparseable:\n"
                         f"{r.stdout[-2000:]}")
    return nodes, consts, int(out_m.group(1))


# IR op tag (NN.IR.OpKind.tag) -> the tensor-level spec combinator evalNode
# applies. Every entry must be DEFINITIONALLY the evaluator's result for that
# op — each generated per-node `rfl` fact enforces this at build time.
IR_UNARY_SPEC = {
    "exp": "Tensor.expSpec",
    "abs": "Tensor.absSpec",
    "sqrt": "Tensor.sqrtSpec",
    "inv": "Tensor.invSpec",
    "relu": "Activation.reluSpec (α := Scalar)",
    "tanh": "Activation.tanhSpec (α := Scalar)",
    "sigmoid": "Activation.sigmoidSpec (α := Scalar)",
}
IR_BINARY_SPEC = {
    "add": "Tensor.addSpec",
    "sub": "Tensor.subSpec",
    "mul_elem": "Tensor.mulSpec",
    "min_elem": "Tensor.minSpec",
    "max_elem": "Tensor.maxSpec",
}

# Scalar-level mirrors of the same ops, used to build the flat-buffer
# `specAt` of linear-head modules. Each must be the exact scalar function the
# tensor op maps (the machine-checked `specAt_eq_reference` fails otherwise).
IR_UNARY_SCALAR = {
    "exp": "MathFunctions.exp",
    "abs": "MathFunctions.abs",
    "relu": "Activation.Math.reluSpec",
    "tanh": "Activation.Math.tanhSpec",
    "sigmoid": "Activation.Math.sigmoidSpec",
}
IR_BINARY_SCALAR = {
    "add": "+", "sub": "-", "mul_elem": "*",
    "min_elem": "Min.min", "max_elem": "Max.max",
}


def mk_stepped_proof(nodes: list[tuple[int, list[int], str, list[int]]],
                     consts: list[tuple[int, str]], out_id: int) -> dict:
    """Emit the named per-node values (`nv<i>`) and the stepped
    `graph_denotes_chain` proof body for the probed IR graph.

    One `rfl`-checked `Graph.evalAt` fact per node over NAMED values plus
    SpecFusion's `denoteAllFrom_step/_stop/denote_of_denoteAllFrom` keeps
    elaborator and kernel work linear in graph size; a single whole-graph
    `simp` (the previous template) runs out of memory on longer chains
    (SELU, the MinGPT gelu). A wrong value mirror fails a `rfl`, so nothing
    here is trusted."""
    import re as _re
    cmap = dict(consts)
    ids = [nid for nid, _, _, _ in nodes]
    if ids != list(range(len(nodes))):
        raise SystemExit(f"SPEC_UNAVAILABLE: non-contiguous IR node ids {ids}")
    if out_id != len(nodes) - 1:
        raise SystemExit(f"SPEC_UNAVAILABLE: output node {out_id} is not the "
                         f"last node ({len(nodes) - 1})")
    if nodes[0][2] != "input":
        raise SystemExit(f"SPEC_UNAVAILABLE: node 0 is `{nodes[0][2]}`, not "
                         "the graph input")

    expr: dict[int, str] = {}   # node id -> tensor-level value expression
    nv_defs: list[str] = []
    ref: dict[int, str] = {}    # node id -> how proofs reference nv<i>
    for nid, parents, tag, _dims in nodes:
        if tag == "input":
            body, shape = "x", "ioShape"
        elif tag == "const":
            if nid not in cmap:
                raise SystemExit(f"SPEC_UNAVAILABLE: const node {nid} missing "
                                 "from scalarConsts")
            body, shape = f"Tensor.scalar {lean_lit(cmap[nid])}", "Shape.scalar"
        elif tag == "broadcastTo":
            p = parents[0]
            if p not in cmap:
                raise SystemExit(f"SPEC_UNAVAILABLE: broadcast node {nid} "
                                 f"parent {p} is not a scalar const")
            body, shape = f"Spec.fill {lean_lit(cmap[p])} ioShape", "ioShape"
        elif tag in IR_UNARY_SPEC:
            body = f"{IR_UNARY_SPEC[tag]} ({expr[parents[0]]})"
            shape = "ioShape"
        elif tag in IR_BINARY_SPEC:
            a, b = parents
            body = f"{IR_BINARY_SPEC[tag]} ({expr[a]}) ({expr[b]})"
            shape = "ioShape"
        else:
            raise SystemExit(f"SPEC_UNAVAILABLE: IR op `{tag}` (node {nid}) "
                             "not supported by the stepped-proof emitter")
        expr[nid] = body
        nv_body = "chain x" if nid == out_id else body
        uses_x = _re.search(r"\bx\b", nv_body) is not None
        ref[nid] = f"(nv{nid} x)" if uses_x else f"nv{nid}"
        nv_defs.append(f"def nv{nid} : DVal Scalar := DVal.mk {shape} ({nv_body})")

    n = len(nodes)
    inp = ref[0]
    refs = [ref[i] for i in range(n)]
    arr = lambda k: "#[" + ", ".join(refs[:k]) + "]"
    h_haves = "\n".join(
        f"  have h{i} : fxGraph.graph.evalAt payload {inp} {arr(i)} {i}"
        f" = .ok {refs[i]} := rfl" for i in range(n))
    s_haves = "\n".join(
        f"  have s{i} : fxGraph.graph.denoteAllFrom payload {inp} {i} {arr(i)}\n"
        f"      = fxGraph.graph.denoteAllFrom payload {inp} {i + 1} {arr(i + 1)} :=\n"
        f"    denoteAllFrom_step (by decide) h{i}" for i in range(n))
    s_stop = (f"  have s{n} : fxGraph.graph.denoteAllFrom payload {inp} {n} {arr(n)}\n"
              f"      = .ok {arr(n)} :=\n"
              f"    denoteAllFrom_stop (by decide)")
    trans = f"s{n}"
    for k in range(n - 1, 0, -1):
        trans = f"(s{k}.trans {trans})"
    trans = f"s0.trans {trans}"
    hall = (f"  have hall : fxGraph.graph.denoteAllFrom payload {inp} 0 #[]\n"
            f"      = .ok {arr(n)} :=\n"
            f"    {trans}")
    return {
        "nv_block": "\n".join(nv_defs),
        "steps_block": "\n".join([h_haves, s_haves, s_stop, hall]),
    }


def mk_linear_module(nodes, consts, out_id, *, slug, level, ns, artifact_rel,
                     fxir_sha) -> tuple[str, dict]:
    """Emit a LEVEL-2 Linear-head + elementwise-epilogue spec module: one
    placeholder feeding an `nn.Linear` whose weight/bias live in the
    denotation payload, then a pure elementwise epilogue over the gemm output
    and (possibly) `get_attr` tensor constants. The graph theorem quantifies
    the input AND every parameter, so it holds for all weights — a wrong
    mirror fails a `rfl`/`simp` step at build time, so nothing is trusted.

    Returns (module text, extra sidecar fields)."""
    cmap = dict(consts)
    ids = [nid for nid, _, _, _ in nodes]
    if ids != list(range(len(nodes))) or out_id != len(nodes) - 1:
        raise SystemExit(f"SPEC_UNAVAILABLE: unexpected IR node numbering "
                         f"{ids} (output {out_id})")
    if nodes[0][2] != "input" or nodes[1][2] != "linear" or nodes[1][1] != [0]:
        raise SystemExit("SPEC_UNAVAILABLE: not an input→linear-headed graph "
                         f"({[(n[0], n[2]) for n in nodes[:2]]})")

    def shp(dims: list[int]) -> str:
        s = ".scalar"
        for d in reversed(dims):
            s = f"(.dim {d} {s})"
        return s

    in_dims, lin_dims = nodes[0][3], nodes[1][3]
    if len(in_dims) != 2 or len(lin_dims) != 2 or in_dims[0] != lin_dims[0]:
        raise SystemExit("SPEC_UNAVAILABLE: linear head needs rank-2 in/out, "
                         f"got {in_dims} -> {lin_dims}")
    bsz, in_f = in_dims
    out_f = lin_dims[1]

    binders = [("x", shp(in_dims)), ("W", shp([out_f, in_f])),
               ("bg", shp([out_f]))]
    tensor_consts: list[tuple[int, list[int]]] = []
    expr: dict[int, str] = {}
    sexpr: dict[int, str | None] = {}   # scalar-level mirror (for specAt)
    uses: dict[int, list[str]] = {}
    proof: dict[int, str] = {}
    dims_of = {nid: dims for nid, _, _, dims in nodes}

    def sarg(p: int, tag: str, nid: int) -> str:
        v = sexpr.get(p)
        if v is None:
            raise SystemExit(f"SPEC_UNAVAILABLE: node {nid} (`{tag}`) uses a "
                             "value with no scalar-level mirror (raw input or "
                             "unbroadcast constant) in the epilogue")
        return v

    for nid, parents, tag, dims in nodes:
        if tag == "input":
            expr[nid], uses[nid], proof[nid] = "x", ["x"], "rfl"
            sexpr[nid] = None            # reachable only through `linear`
        elif tag == "linear":
            expr[nid] = (f"Graph.linearLeading (.dim {bsz} .scalar) W bg "
                         f"({expr[parents[0]]})")
            uses[nid], proof[nid] = ["x", "W", "bg"], "rfl"
            sexpr[nid] = (f"KernelValidation.IndexedSpecs.linearSpecAt "
                          f"{bsz} {in_f} {out_f} x w b i")
        elif tag == "const":
            if nid in cmap:
                expr[nid], uses[nid] = f"Tensor.scalar {lean_lit(cmap[nid])}", []
                proof[nid] = "rfl"
                sexpr[nid] = None        # reachable only through broadcast
            else:
                nm = f"c{nid}"
                binders.append((nm, shp(dims)))
                tensor_consts.append((nid, dims))
                expr[nid], uses[nid], proof[nid] = nm, [nm], "const_simp"
                sexpr[nid] = None        # reachable only through broadcast
        elif tag == "broadcastTo":
            p = parents[0]
            pdims = dims_of[p]
            if p in cmap:
                if dims != [bsz, out_f]:
                    raise SystemExit(f"SPEC_UNAVAILABLE: literal broadcast to "
                                     f"{dims} (epilogue must live at "
                                     f"[{bsz}, {out_f}])")
                expr[nid], uses[nid] = f"Spec.fill {lean_lit(cmap[p])} {shp(dims)}", []
                proof[nid] = "rfl"
                sexpr[nid] = lean_lit(cmap[p])
            elif len(pdims) == 1 and dims == [bsz] + pdims and pdims == [out_f]:
                expr[nid] = f"Tensor.dim fun _ => {expr[p]}"
                uses[nid], proof[nid] = list(uses[p]), "bcast_simp"
                sexpr[nid] = f"c{p}[i % {out_f}]!"
            else:
                raise SystemExit(f"SPEC_UNAVAILABLE: broadcast pattern "
                                 f"{pdims} -> {dims} not wired")
        elif tag in IR_UNARY_SPEC:
            expr[nid] = f"{IR_UNARY_SPEC[tag]} ({expr[parents[0]]})"
            uses[nid], proof[nid] = list(uses[parents[0]]), "rfl"
            a = sarg(parents[0], tag, nid)
            if tag == "inv":
                sexpr[nid] = f"(1 / ({a}))"
            elif tag in IR_UNARY_SCALAR:
                sexpr[nid] = f"{IR_UNARY_SCALAR[tag]} ({a})"
            else:
                raise SystemExit(f"SPEC_UNAVAILABLE: IR op `{tag}` has no "
                                 "scalar mirror for specAt")
        elif tag in IR_BINARY_SPEC:
            a1, a2 = parents
            expr[nid] = f"{IR_BINARY_SPEC[tag]} ({expr[a1]}) ({expr[a2]})"
            seen: list[str] = []
            for u in uses[a1] + uses[a2]:
                if u not in seen:
                    seen.append(u)
            uses[nid], proof[nid] = seen, "rfl"
            sa, sb = sarg(a1, tag, nid), sarg(a2, tag, nid)
            op = IR_BINARY_SCALAR[tag]
            sexpr[nid] = (f"({sa}) {op} ({sb})" if op in ("+", "-", "*")
                          else f"{op} ({sa}) ({sb})")
        else:
            raise SystemExit(f"SPEC_UNAVAILABLE: IR op `{tag}` (node {nid}) "
                             "not wired for linear-head modules")

    order = [b[0] for b in binders]
    all_args = " ".join(order)
    ref_expr = expr[out_id]           # tensor-level reference body
    uses[out_id] = list(order)        # nv of the output node = reference …

    def ref(nid: int) -> str:
        us = [b for b in order if b in uses[nid]]
        return f"(nv{nid} {' '.join(us)})" if us else f"nv{nid}"

    payload_params = [b for b in order if b != "x"]
    payload_app = f"(payload {' '.join(payload_params)})"
    binder_decls = " ".join(f"({nm} : Tensor Scalar {ty})" for nm, ty in binders)
    payload_decls = " ".join(f"({nm} : Tensor Scalar {ty})"
                             for nm, ty in binders if nm != "x")

    lit_entries = "".join(
        f"      if id = {cid} then "
        f"some ⟨1, Tensor.dim fun _ => Tensor.scalar {lean_lit(v)}⟩ else\n"
        for cid, v in consts)
    tc_entries = "".join(
        f"      if id = {cid} then "
        f"some ⟨Spec.Shape.size {shp(d)}, Tensor.flattenSpec c{cid}⟩ else\n"
        for cid, d in tensor_consts)

    # flat-buffer contract spec: array binders in the kernel's input order
    arr_binders = ["x", "w", "b"] + [f"c{cid}" for cid, _ in tensor_consts]
    arr_args = " ".join(arr_binders)
    views = [f"KernelValidation.IndexedSpecs.toMatrix {bsz} {in_f} x",
             f"KernelValidation.IndexedSpecs.toMatrix {out_f} {in_f} w",
             f"KernelValidation.IndexedSpecs.toVec {out_f} b"] + [
             f"KernelValidation.IndexedSpecs.toVec {d[0]} c{cid}"
             for cid, d in tensor_consts]
    views_txt = "\n                     ".join(f"({v})" for v in views)
    spec_at_expr = sexpr[out_id]
    if spec_at_expr is None:
        raise SystemExit("SPEC_UNAVAILABLE: output node has no scalar mirror")

    n = len(nodes)
    arr = lambda k: "#[" + ", ".join(ref(i) for i in range(k)) + "]"
    inp = ref(0)
    h_haves = []
    for i in range(n):
        head = (f"  have h{i} : fxGraph.graph.evalAt {payload_app} {inp} "
                f"{arr(i)} {i} = .ok {ref(i)}")
        if proof[i] == "rfl":
            h_haves.append(head + " := rfl")
        elif proof[i] == "const_simp":
            h_haves.append(head + f""" := by
    simp +decide [fxGraph, payload, nv{i},
      Graph.evalAt, Graph.evalNode, Graph.normalizeNodeOutput,
      Graph.getNode, Graph.getNode?, Graph.evalConst,
      Tensor.flatten_unflatten_inverse,
      Bind.bind, Except.bind, Pure.pure, Except.pure]""")
        else:  # bcast_simp
            p = nodes[i][1][0]
            h_haves.append(head + f""" := by
    simp +decide [fxGraph, payload, nv{p}, nv{i},
      Graph.evalAt, Graph.evalNode, Graph.normalizeNodeOutput, Graph.unaryParentId,
      unaryParent?, Graph.getNode, Graph.getNode?, Graph.expectShape,
      OpContracts.mkCanBroadcastTo?, Tensor.broadcastTo,
      Bind.bind, Except.bind, Pure.pure, Except.pure]""")
    s_haves = "\n".join(
        f"  have s{i} : fxGraph.graph.denoteAllFrom {payload_app} {inp} {i} {arr(i)}\n"
        f"      = fxGraph.graph.denoteAllFrom {payload_app} {inp} {i + 1} {arr(i + 1)} :=\n"
        f"    denoteAllFrom_step (by decide) h{i}" for i in range(n))
    s_stop = (f"  have s{n} : fxGraph.graph.denoteAllFrom {payload_app} {inp} {n} {arr(n)}\n"
              f"      = .ok {arr(n)} :=\n"
              f"    denoteAllFrom_stop (by decide)")
    trans = f"s{n}"
    for k in range(n - 1, 0, -1):
        trans = f"(s{k}.trans {trans})"
    hall = (f"  have hall : fxGraph.graph.denoteAllFrom {payload_app} {inp} 0 #[]\n"
            f"      = .ok {arr(n)} :=\n"
            f"    s0.trans {trans}")

    nv_defs = []
    for i in range(n):
        body = f"reference {all_args}" if i == out_id else expr[i]
        nv_defs.append(f"def nv{i} : DVal Scalar := "
                       f"DVal.mk {shp(dims_of[i])} ({body})")

    text = f'''/-
  [SPEC-MODULE: problem={slug} level={level} shape={'x'.join(map(str, lin_dims))} op-chain=linear+elementwise]

  GENERATED by scripts/generate-spec-module.py from {artifact_rel}
  (sha256 {fxir_sha}). Do not edit by hand; regenerate instead.

  LINEAR-HEAD module (level-2 "Gemm_*" family) — generated only under
  --indexed. The graph is one placeholder feeding an `nn.Linear` (weight `W`
  and bias `bg` live in the denotation payload, keyed by the linear node id)
  followed by a pure elementwise epilogue over the gemm output and any
  `get_attr` tensor constants (also payload-carried, `flattenSpec`-stored).
  `graph_denotes_reference` quantifies the input AND every parameter, so the
  theorem covers all weights. Stepped n-ary-free evaluation: one `rfl`/`simp`
  `Graph.evalAt` fact per node, folded with SpecFusion's lemmas.

  KERNEL CONTRACT (sidecar `kernel_contract`): the import gate wires
  `--spec-indexed "<ns>.specAt __IN0__ …"` — `specAt` is the flat-buffer
  per-cell spec (scalar epilogue over `IndexedSpecs.linearSpecAt`), and
  `specAt_eq_reference` machine-checks that it IS the entry of `reference`,
  so the kernel contract names the same denotation as the graph theorem.
  The candidate must follow the documented signature convention (inputs
  x, W, b, then attr constants in node-id order; output; dims M, N, K).

  FLOAT SEMANTICS: the dot fold ORDER is part of the spec (Float32 `+` is
  non-associative): accumulate `W[c*K+k] * x[r*K+k]` for k = 0..K-1, then add
  `b[c]`, then the epilogue. Float32 `*` IS commutative
  (`FloatLemmas.float32_mul_comm`) if the factor order needs bridging.
-/
import KernelValidation.FxImport
import KernelValidation.Float32Context
import KernelValidation.FloatLemmas
import KernelValidation.SpecFusion
import KernelValidation.IndexedSpecs
import NN.IR.Semantics

namespace {ns}

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR
open KernelValidation.SpecFusion
open KernelValidation.IndexedSpecs

-- [GEN: fx-import]  problem's recorded fx IR, path relative to package root
#import_fx_graph fxGraph from "{artifact_rel}"

/-- Kernel dtype. Fixed at core `Float32` for CUDA `float` kernels. -/
abbrev Scalar := Float32

-- [GEN: payload]  Linear weights + get_attr tensor constants, universally
-- quantified; scalar literals PROBED from the imported graph (a mismatch
-- fails `graph_denotes_reference`, so this is not trusted).
def payload {payload_decls} : Payload Scalar :=
  {{ linear? := fun id => if id = 1 then some ⟨{out_f}, {in_f}, W, bg⟩ else none
    const? := fun id =>
{lit_entries}{tc_entries}      none }}

-- [GEN: reference]  the composed denotation the kernel contract will target
def reference {binder_decls} : Tensor Scalar {shp(lin_dims)} :=
  {ref_expr}

-- [GEN: node-values]  per-node evaluator values (named: keeps every proof
-- obligation linear in graph size)
section NodeVals
variable {binder_decls}
{chr(10).join(nv_defs)}
end NodeVals

/-- The imported graph denotes `reference` for ALL inputs and ALL parameter
values (weights, bias, attr constants): stepped evaluation, one `rfl`- or
`simp`-checked `Graph.evalAt` fact per node. -/
theorem graph_denotes_reference {binder_decls} :
    fxGraph.graph.denote (α := Scalar) (payload := payload {' '.join(payload_params)})
        (input := DVal.mk (α := Scalar) {shp(in_dims)} x) (outputId := fxGraph.outputId)
      = .ok (DVal.mk (α := Scalar) {shp(lin_dims)} (reference {all_args})) := by
  have hwf : fxGraph.graph.wellFormed = true := by
    simp +decide [Graph.wellFormed, Node.hasValidArity, Node.parentsBelow]
{chr(10).join(h_haves)}
{s_haves}
{s_stop}
{hall}
  exact denote_of_denoteAllFrom hwf hall rfl

#print axioms graph_denotes_reference

-- [GEN: indexed-spec]  flat-buffer contract spec: scalar epilogue over the
-- SAME `Graph.linearLeading` constant the graph theorem denotes.
@[grind] def specAt ({arr_args} : Array Scalar) (i : Nat) : Scalar :=
  {spec_at_expr}

/-- `specAt` IS the entry of the tensor-level `reference` at the flat cell:
the scalar epilogue commutes with entry extraction (machine-checked), so a
kernel proved against `specAt` is proved against the graph's denotation. -/
theorem specAt_eq_reference ({arr_args} : Array Scalar) {{i : Nat}}
    (hi : i < {bsz} * {out_f}) :
    specAt {arr_args} i
      = KernelValidation.IndexedSpecs.at2
          (reference {views_txt})
          (i / {out_f}) (i % {out_f}) := by
  have hr : i / {out_f} < {bsz} :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)
  have hc : i % {out_f} < {out_f} := Nat.mod_lt _ (by decide)
  simp [specAt, reference, KernelValidation.IndexedSpecs.linearSpecAt,
    Activation.reluSpec, Activation.tanhSpec, Activation.sigmoidSpec,
    Tensor.addSpec, Tensor.subSpec, Tensor.mulSpec, Tensor.minSpec,
    Tensor.maxSpec, Tensor.expSpec, Tensor.absSpec, Tensor.invSpec,
    at2_mapSpec, at2_map2Spec, at2_rowBroadcast, at2_fill, at1_toVec, hr, hc]

end {ns}
'''
    n_arrays = len(arr_binders)
    consts_sig = "".join(f", const float* c{cid}" for cid, _ in tensor_consts)
    extra = {
        "spec_kind": "linear_elementwise",
        "dims": {"batch": bsz, "in_features": in_f, "out_features": out_f},
        "reference": f"{ns}.reference",
        "parameters": ["W", "bg"] + [f"c{cid}" for cid, _ in tensor_consts],
        "kernel_contract": {
            "spec_indexed": f"{ns}.specAt "
                            + " ".join(f"__IN{k}__" for k in range(n_arrays)),
            "bound": f"({bsz} * {out_f})",
            "binds": [f"__NAT0__ = {bsz}", f"__NAT1__ = {out_f}",
                      f"__NAT2__ = {in_f}"],
            "signature_convention":
                f"kernel(const float* x, const float* W, const float* b"
                f"{consts_sig}, float* out, int M, int N, int K) — inputs: "
                f"x (M*K row-major), W (N*K row-major; PyTorch [out,in] "
                f"layout), b (N), then attr constants in node-id order; "
                f"output out (M*N); dims declared in order M={bsz} (batch), "
                f"N={out_f} (out_features), K={in_f} (in_features)",
        },
    }
    return text, extra

TEMPLATE = '''/-
  [SPEC-MODULE: problem={slug} level={level} shape={shape_x} op-chain={op}]

  GENERATED by scripts/generate-spec-module.py from {artifact}
  (sha256 {fxir_sha}). Do not edit by hand; regenerate instead.

  What this module provides to the kernel side:
  - `fxGraph`  : the validated import of the problem's PyTorch fx graph;
  - `Scalar`   : the kernel dtype (core `Float32`);
  - `spec`     : the elementwise scalar function the generated kernel
                 contract ensures;
  - `valid`    : the input-validity hypothesis of that contract (if any);
  - `graph_denotes_spec` : the PROOF that the imported PyTorch graph denotes
    exactly the elementwise map of `spec` — so a kernel proved against
    `spec`/`valid` is proved against the PyTorch program, not a hand
    transcription of it.
-/
import KernelValidation.FxImport
import KernelValidation.Float32Context
import KernelValidation.FloatLemmas
import NN.IR.Semantics

namespace {namespace}

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR

-- [GEN: fx-import]  problem's recorded fx IR, path relative to package root
#import_fx_graph fxGraph from "{artifact}"

/-- Kernel dtype. Fixed at core `Float32` for CUDA `float` kernels. -/
abbrev Scalar := Float32

-- [GEN: io-shape]  the traced input/output shape
def ioShape : Shape := {shape_lean}

-- [GEN: scalar-spec]  the elementwise scalar spec the kernel contract wires to
/-- {spec_doc} -/
@[grind]
def spec (x : Scalar) : Scalar := {spec_body}
{valid_block}
-- [GEN: op-spec-guard]  definitional guard: `spec` IS TorchLean's scalar op
-- at the kernel dtype (also the rewrite that lands the evaluator's output on
-- `mapSpec spec`; simp cannot unfold an unapplied function argument, so the
-- bridge is stated as a function-level `rfl`).
theorem op_eq_spec : {guard_lhs} = spec := rfl
{checks_block}{bridges_block}
/-- **Key theorem**: the imported PyTorch graph denotes the elementwise map
of `spec` over the input — unconditionally, at the kernel dtype. -/
theorem graph_denotes_spec (x : Tensor Scalar ioShape) :
    fxGraph.graph.denote (α := Scalar) (payload := {{}})
        (input := DVal.mk (α := Scalar) ioShape x) (outputId := fxGraph.outputId)
      = .ok (DVal.mk (α := Scalar) ioShape (mapSpec spec x)) := by
  -- `Array.all` is wf-recursion, so the kernel cannot decide `wellFormed`;
  -- simp over the literal graph does.
  have hwf : fxGraph.graph.wellFormed = true := by
    simp +decide [Graph.wellFormed, Node.hasValidArity, Node.parentsBelow,
      OpKind.metadata]
  simp only [fxGraph] at hwf
  simp +decide [hwf, fxGraph, ioShape,
    -- [GEN: op-simp-lemmas]  per-op unfoldings/guards for the ops in the chain
    {simp_lemmas},
    -- fixed evaluator unfoldings (identical for every problem)
    Graph.denote, Graph.denoteAll, Graph.denoteAllFrom, Graph.evalAt,
    Graph.evalNode, Graph.normalizeNodeOutput, Graph.unaryParentId,
    Graph.binaryParentIds, unaryParent?, binaryParents?,
    Graph.getNode, Graph.getNode?, Graph.expectShape,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

#print axioms graph_denotes_spec

end {namespace}
'''

VALID_TEMPLATE = '''
-- [GEN: validity]  NOT part of the kernel contract: the campaign's semantic
-- bar is UNCONDITIONAL bit-for-bit equality on all inputs (NaN and signed
-- zeros included), so the sidecar exposes no validity predicate and the gate
-- emits an unguarded ensures. `valid` is retained to DOCUMENT the divergence
-- of NaN-dropping kernel forms and for the guarded bridge below (which is
-- inert in unguarded proofs).
/-- {valid_doc} -/
@[grind]
def valid (x : Scalar) : Prop := {valid}
'''

TEMPLATE_COMPOSITE = '''/-
  [SPEC-MODULE: problem={slug} level={level} shape={shape_x} op-chain={op}]

  GENERATED by scripts/generate-spec-module.py from {artifact}
  (sha256 {fxir_sha}). Do not edit by hand; regenerate instead.

  COMPOSITE module: the fx importer desugars `{op}` into a multi-node
  elementwise IR chain with scalar-literal constants. This module provides:
  - `fxGraph`  : the validated import of the problem's PyTorch fx graph;
  - `payload`  : the constant payload (node ids/values probed from the
                 imported graph's `scalarConsts`);
  - `spec`     : the elementwise scalar function the kernel contract ensures;
  - `chain`    : the tensor-level mirror of the importer's lowering;
  - `graph_denotes_spec` : the PROOF (via `graph_denotes_chain` and
    SpecFusion) that the imported graph denotes exactly `mapSpec spec`.
-/
import KernelValidation.FxImport
import KernelValidation.Float32Context
import KernelValidation.FloatLemmas
import KernelValidation.SpecFusion
import NN.IR.Semantics

namespace {namespace}

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR
open KernelValidation.SpecFusion

-- [GEN: fx-import]  problem's recorded fx IR, path relative to package root
#import_fx_graph fxGraph from "{artifact}"

/-- Kernel dtype. Fixed at core `Float32` for CUDA `float` kernels. -/
abbrev Scalar := Float32

-- [GEN: io-shape]  the traced input/output shape
def ioShape : Shape := {shape_lean}

-- [GEN: const-payload]  scalar literals of the importer's lowering; ids and
-- value strings PROBED from `fxGraph.scalarConsts` (a mismatch fails
-- `graph_denotes_chain` below, so this is not trusted).
def payload : Payload Scalar :=
  {{ const? := fun id =>
{payload_body}  }}

-- [GEN: scalar-spec]  the elementwise scalar spec the kernel contract wires to
/-- {spec_doc} -/
@[grind]
def spec (x : Scalar) : Scalar := {spec_body}
{valid_block}
-- [GEN: chain]  tensor-level mirror of the importer's lowering
def chain (x : Tensor Scalar ioShape) : Tensor Scalar ioShape :=
  {chain_body}

-- [GEN: node-values]  per-node evaluator values, NAMED so every obligation in
-- `graph_denotes_chain` (and its kernel replay) stays linear in graph size —
-- a single whole-graph `simp` runs out of memory on longer chains.
section NodeVals
variable (x : Tensor Scalar ioShape)
{nv_block}
end NodeVals

/-- The imported graph denotes `chain`: one `rfl`-checked `Graph.evalAt` fact
per node over the named values (`evalNode` is structural, so the kernel just
evaluates it), folded through the evaluator loop with SpecFusion's
`denoteAllFrom_step`/`_stop`/`denote_of_denoteAllFrom`. A wrong `nv*`/`chain`
mirror fails a `rfl` here, so nothing is trusted. -/
theorem graph_denotes_chain (x : Tensor Scalar ioShape) :
    fxGraph.graph.denote (α := Scalar) (payload := payload)
        (input := DVal.mk (α := Scalar) ioShape x) (outputId := fxGraph.outputId)
      = .ok (DVal.mk (α := Scalar) ioShape (chain x)) := by
  -- `Array.all` is wf-recursion, so the kernel cannot decide `wellFormed`;
  -- simp over the literal graph does.
  have hwf : fxGraph.graph.wellFormed = true := by
    simp +decide [Graph.wellFormed, Node.hasValidArity, Node.parentsBelow]
{steps_block}
  exact denote_of_denoteAllFrom hwf hall rfl

/-- `chain` fuses to the elementwise map of `spec` (SpecFusion lemmas). -/
theorem chain_eq_mapSpec (x : Tensor Scalar ioShape) :
    chain x = mapSpec spec x := by
  rw [show spec = fun x => {spec_body} from rfl]
  simp [chain, Tensor.addSpec, Tensor.subSpec, Tensor.mulSpec,
        Tensor.minSpec, Tensor.maxSpec, Tensor.expSpec, Tensor.absSpec,
        Tensor.invSpec, Tensor.logSpec, Activation.reluSpec,
        Activation.tanhSpec, Activation.sigmoidSpec]

/-- **Key theorem**: the imported PyTorch graph denotes the elementwise map
of `spec` over the input — unconditionally, at the kernel dtype. -/
theorem graph_denotes_spec (x : Tensor Scalar ioShape) :
    fxGraph.graph.denote (α := Scalar) (payload := payload)
        (input := DVal.mk (α := Scalar) ioShape x) (outputId := fxGraph.outputId)
      = .ok (DVal.mk (α := Scalar) ioShape (mapSpec spec x)) := by
  rw [graph_denotes_chain, chain_eq_mapSpec]

#print axioms graph_denotes_spec

end {namespace}
'''


# fx targets wired by the two-input rank-2 matmul family (--indexed).
MATMUL_TARGETS = {"torch.matmul", "operator.matmul", "torch.mm"}


TEMPLATE_MATMUL = '''/-
  [SPEC-MODULE: problem={slug} level={level} shape={shape_x} op-chain=matmul]

  GENERATED by scripts/generate-spec-module.py from {artifact}
  (sha256 {fxir_sha}). Do not edit by hand; regenerate instead.

  MULTI-INPUT (rank-2 matmul) module — generated only under --indexed:
  - `fxGraph`  : the validated import of the problem's two-placeholder fx graph;
  - `reference`: TorchLean's canonical matmul denotation (`Spec.matMulSpec`);
  - `graph_denotes_reference` : the PROOF that the imported graph, evaluated
    with `Graph.denoteWith` on the two positional inputs, denotes exactly
    `reference` (stepped n-ary evaluation; cf. KernelValidationTest.MatmulPair);
  - `specAt`   : the flat-buffer INDEXED contract spec (row-major, via
    `IndexedSpecs.matmulSpecAt`) — it names the SAME `Spec.matMulSpec`
    constant as `graph_denotes_reference`, so a kernel proved against
    `specAt` is proved against the PyTorch program's denotation;
  - `specAt_eq`: @[grind] in-range unfolding of `specAt` to the sequential
    `dotAcc` — the loop-invariant landing shape for the prover.

  KERNEL CONTRACT (sidecar `kernel_contract`): the import gate wires
  `--spec-indexed "<ns>.specAt __IN0__ __IN1__"` plus dimension binds; the
  candidate kernel must follow the documented signature convention
  (inputs A, B; output C; integer dims declared in order M, N, K).

  FLOAT SEMANTICS: Float32 addition is non-associative, so the k-summation
  ORDER of `Spec.matMulSpec` (a `List.finRange` left fold) is part of the
  spec. A kernel is bit-equal to `reference` only if it accumulates in the
  same order; reordered (tiled/tree) reductions compute a different function.
-/
import KernelValidation.FxImport
import KernelValidation.Float32Context
import KernelValidation.FloatLemmas
import KernelValidation.SpecFusion
import KernelValidation.IndexedSpecs
import NN.IR.Semantics

namespace {namespace}

open Spec
open Spec.Tensor
open NN.IR
open KernelValidation.FxIR
open KernelValidation.SpecFusion

-- [GEN: fx-import]  problem's recorded fx IR, path relative to package root
#import_fx_graph fxGraph from "{artifact}"

/-- Kernel dtype. Fixed at core `Float32` for CUDA `float` kernels. -/
abbrev Scalar := Float32

-- [GEN: shapes]  traced operand/output shapes: ({m},{k}) @ ({k},{n})
def sA : Shape := .dim {m} (.dim {k} .scalar)
def sB : Shape := .dim {k} (.dim {n} .scalar)
def sC : Shape := .dim {m} (.dim {n} .scalar)

-- [GEN: reference]  the canonical spec the kernel contract will be wired to
/-- TorchLean's matmul denotation `(m,k) @ (k,n)`, at core Float32. The inner
fold order is part of the spec (Float32 `+` is non-associative). -/
def reference (a : Tensor Scalar sA) (b : Tensor Scalar sB) : Tensor Scalar sC :=
  Spec.matMulSpec a b

/-- The imported two-input PyTorch graph denotes `reference`, for all inputs:
one `rfl`-checked `Graph.evalAtWith` fact per node, folded with SpecFusion's
n-ary stepping lemmas. The final `rfl` also pins that the evaluator's matmul
at empty leading shape IS `Spec.matMulSpec` definitionally. -/
theorem graph_denotes_reference (a : Tensor Scalar sA) (b : Tensor Scalar sB) :
    fxGraph.graph.denoteWith (α := Scalar) (payload := {{}})
        (inputs := [DVal.mk (α := Scalar) sA a, DVal.mk (α := Scalar) sB b])
        (outputId := fxGraph.outputId)
      = .ok (DVal.mk (α := Scalar) sC (reference a b)) := by
  have hwf : fxGraph.graph.wellFormed = true := by
    simp +decide [Graph.wellFormed, Node.hasValidArity, Node.parentsBelow]
  have h0 : fxGraph.graph.evalAtWith (α := Scalar) {{}}
      (fxGraph.graph.inputLookup [DVal.mk (α := Scalar) sA a, DVal.mk (α := Scalar) sB b]) #[] 0
      = .ok (DVal.mk (α := Scalar) sA a) := rfl
  have h1 : fxGraph.graph.evalAtWith (α := Scalar) {{}}
      (fxGraph.graph.inputLookup [DVal.mk (α := Scalar) sA a, DVal.mk (α := Scalar) sB b])
      #[DVal.mk (α := Scalar) sA a] 1
      = .ok (DVal.mk (α := Scalar) sB b) := rfl
  have h2 : fxGraph.graph.evalAtWith (α := Scalar) {{}}
      (fxGraph.graph.inputLookup [DVal.mk (α := Scalar) sA a, DVal.mk (α := Scalar) sB b])
      #[DVal.mk (α := Scalar) sA a, DVal.mk (α := Scalar) sB b] 2
      = .ok (DVal.mk (α := Scalar) sC (reference a b)) := rfl
  have s0 := denoteAllFromWith_step (by decide) h0
  have s1 := denoteAllFromWith_step (by decide) h1
  have s2 := denoteAllFromWith_step (by decide) h2
  have s3 : fxGraph.graph.denoteAllFromWith (α := Scalar) {{}}
      (fxGraph.graph.inputLookup [DVal.mk (α := Scalar) sA a, DVal.mk (α := Scalar) sB b]) 3
      #[DVal.mk (α := Scalar) sA a, DVal.mk (α := Scalar) sB b, DVal.mk (α := Scalar) sC (reference a b)]
      = .ok #[DVal.mk (α := Scalar) sA a, DVal.mk (α := Scalar) sB b, DVal.mk (α := Scalar) sC (reference a b)] :=
    denoteAllFromWith_stop (by decide)
  exact denoteWith_of_denoteAllFrom hwf (s0.trans (s1.trans (s2.trans s3))) rfl

#print axioms graph_denotes_reference

-- [GEN: indexed-spec]  flat-buffer contract spec: row-major view of the
-- kernel's A/B buffers, SAME `Spec.matMulSpec` constant as the graph theorem.
def specAt (a b : Array Scalar) (i : Nat) : Scalar :=
  KernelValidation.IndexedSpecs.matmulSpecAt {m} {k} {n} a b i

/-- In-range unfolding of `specAt` to the sequential flat-buffer dot fold —
the landing shape for a kernel's accumulation-loop invariant
(`acc = IndexedSpecs.dotAcc … kk` after `kk` iterations). -/
@[grind] theorem specAt_eq (a b : Array Scalar) {{i : Nat}} (hi : i < {m} * {n}) :
    specAt a b i
      = KernelValidation.IndexedSpecs.dotAcc
          (fun kk => a[(i / {n}) * {k} + kk]!) (fun kk => b[kk * {n} + i % {n}]!) {k} :=
  KernelValidation.IndexedSpecs.matmulSpecAt_eq a b hi (by decide)

end {namespace}
'''


def classify(fxir: dict, allow_indexed: bool = False) -> tuple[dict | None, str]:
    """Return (OP_TABLE entry, reason). Entry is None when not wireable."""
    nodes = sorted(fxir["nodes"], key=lambda n: n["id"])
    placeholders = [n for n in nodes if n["op"] == "placeholder"]
    outputs = [n for n in nodes if n["op"] == "output"]
    mids = [n for n in nodes if n["op"] not in ("placeholder", "output")]
    if (len(placeholders) == 2 and len(outputs) == 1 and len(mids) == 1
            and mids[0]["target"] in MATMUL_TARGETS):
        if not allow_indexed:
            return None, ("NOT_WIREABLE: two-input matmul is spec-side wireable "
                          "(--indexed) but the kernel-side indexed-contract "
                          "wiring is pending")
        node = mids[0]
        if node.get("kwargs"):
            return None, f"NOT_WIREABLE: matmul has kwargs {node['kwargs']}"
        args = node.get("args", [])
        if len(args) != 2 or not all(_is_node(a) for a in args):
            return None, f"NOT_WIREABLE: matmul args are not two tensors: {args}"
        if [a["$node"] for a in args] != [p["id"] for p in placeholders]:
            return None, ("NOT_WIREABLE: matmul argument order differs from "
                          "placeholder order")
        metas = [p.get("tensor_meta") or {} for p in placeholders]
        shapes = [tuple(m.get("shape") or ()) for m in metas]
        if any(m.get("dtype") != "torch.float32" for m in metas):
            return None, ("NOT_WIREABLE: matmul input dtypes "
                          f"{[m.get('dtype') for m in metas]} (float32 only)")
        if any(len(s) != 2 for s in shapes):
            return None, (f"NOT_WIREABLE: matmul operand ranks {shapes} "
                          "(rank-2 only; batched/leading dims not wired yet)")
        (m, k), (k2, n) = shapes
        if k != k2:
            return None, f"NOT_WIREABLE: matmul inner dims disagree: {shapes}"
        return {"matmul": {"m": m, "k": k, "n": n}}, "ok"
    if len(placeholders) != 1:
        return None, f"NOT_WIREABLE: {len(placeholders)} inputs (need exactly 1)"
    if len(outputs) != 1:
        return None, f"NOT_WIREABLE: {len(outputs)} outputs (need exactly 1)"
    if (mids and mids[0]["op"] == "call_module"
            and ((mids[0].get("module") or {}).get("class", "")).endswith(".Linear")):
        # Level-2 "Gemm_*" family: nn.Linear head + elementwise epilogue.
        # Epilogue admissibility is decided on the IMPORTED IR by
        # mk_linear_module (SPEC_UNAVAILABLE with the offending op otherwise).
        if not allow_indexed:
            return None, ("NOT_WIREABLE: Linear-head graph is spec-side "
                          "wireable (--indexed) but the kernel-side "
                          "gemm+epilogue contract wiring is pending")
        dtype = placeholders[0]["tensor_meta"].get("dtype")
        if dtype != "torch.float32":
            return None, f"NOT_WIREABLE: input dtype {dtype} (float32 only)"
        return {"linear_elem": True}, "ok"
    if len(mids) != 1:
        chain_targets = [n["target"] for n in mids]
        reason = classify_chain(mids, placeholders[0]["id"])
        if reason is not None:
            return None, f"NOT_WIREABLE: op chain {chain_targets}: {reason}"
        shapes = {tuple(n["tensor_meta"]["shape"])
                  for n in [placeholders[0]] + mids if n.get("tensor_meta")}
        if len(shapes) != 1:
            return None, f"NOT_WIREABLE: shape changes across the chain ({shapes})"
        dtype = placeholders[0]["tensor_meta"].get("dtype")
        if dtype != "torch.float32":
            return None, f"NOT_WIREABLE: input dtype {dtype} (float32 only)"
        return {"chain_fx": chain_targets}, "ok"
    node = mids[0]
    target = ALIASES.get(node["target"], node["target"])
    entry = OP_TABLE.get(target)
    centry = COMPOSITE_TABLE.get(target)
    if entry is None and centry is None:
        return None, f"NOT_WIREABLE: op `{node['target']}` not in OP_TABLE"
    args = node.get("args", [])
    kwargs = node.get("kwargs") or {}
    if centry is not None:
        bad = set(kwargs) - centry["allowed_kwargs"]
        if bad:
            return None, (f"NOT_WIREABLE: op `{node['target']}` has unsupported "
                          f"kwargs {sorted(bad)}")
        if kwargs.get("inplace"):
            return None, f"NOT_WIREABLE: op `{node['target']}` with inplace=True"
        if (target == "torch.nn.functional.gelu"
                and kwargs.get("approximate", "none") != "none"):
            return None, ("NOT_WIREABLE: gelu approximate="
                          f"{kwargs.get('approximate')} (exact/none only)")
        if not args or not (isinstance(args[0], dict) and "$node" in args[0]):
            return None, f"NOT_WIREABLE: op `{node['target']}` first arg not a node"
        if any(isinstance(a, dict) and "$node" in a for a in args[1:]):
            return None, (f"NOT_WIREABLE: op `{node['target']}` has extra "
                          "tensor arguments")
        # trailing numeric literals (slope/alpha/bounds) are fine: the
        # importer consumes them and the probe recovers their values.
    else:
        if kwargs:
            return None, f"NOT_WIREABLE: op `{node['target']}` has kwargs {kwargs}"
        if len(args) != 1 or not (isinstance(args[0], dict) and "$node" in args[0]):
            return None, f"NOT_WIREABLE: op `{node['target']}` args are not a single node"
    ph, out = placeholders[0], outputs[0]
    shapes = {tuple(n["tensor_meta"]["shape"]) for n in (ph, node)
              if n.get("tensor_meta")}
    if len(shapes) != 1:
        return None, f"NOT_WIREABLE: shape changes across the graph ({shapes})"
    dtype = ph["tensor_meta"].get("dtype")
    if dtype != "torch.float32":
        return None, f"NOT_WIREABLE: input dtype {dtype} (float32 only)"
    if centry is not None:
        return {"composite": centry}, "ok"
    return entry, "ok"


def shape_to_lean(shape: list[int]) -> str:
    s = ".scalar"
    for d in reversed(shape):
        s = f".dim {d} ({s})" if s != ".scalar" else f".dim {d} .scalar"
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--problem", required=True, help="problem stem, e.g. 19_ReLU")
    ap.add_argument("--build", action="store_true",
                    help="lake build the generated module (recommended)")
    ap.add_argument("--force", action="store_true",
                    help="regenerate even if up to date")
    ap.add_argument("--indexed", action="store_true",
                    help="also wire indexed (non-elementwise) families whose "
                         "kernel-side contract wiring is still pending "
                         "(currently: two-input rank-2 matmul). The campaign "
                         "controller does NOT pass this; without it those "
                         "problems stay NOT_WIREABLE.")
    args = ap.parse_args()

    artifact = REPO / "KernelBenchIR" / f"level{args.level}" / f"{args.problem}.fxir.json"
    if not artifact.exists():
        print(f"SPEC_UNAVAILABLE: fx IR artifact missing: {artifact}", file=sys.stderr)
        sys.exit(2)
    fxir = json.loads(artifact.read_text())
    fxir_sha = hashlib.sha256(artifact.read_bytes()).hexdigest()

    entry, reason = classify(fxir, allow_indexed=args.indexed)
    if entry is None:
        print(f"SPEC_UNAVAILABLE: {reason}", file=sys.stderr)
        sys.exit(2)

    ph = next(n for n in sorted(fxir["nodes"], key=lambda n: n["id"])
              if n["op"] == "placeholder")
    shape = ph["tensor_meta"]["shape"]
    ns = f"KVSpec.L{args.level}.S{args.problem}"
    module = f"KernelValidationSpecs.Level{args.level}.S{args.problem}"
    out_lean = REPO / "KernelValidationSpecs" / f"Level{args.level}" / f"S{args.problem}.lean"
    out_side = out_lean.with_suffix(".json")

    composite = entry.get("composite")
    chain_fx = entry.get("chain_fx")
    matmul = entry.get("matmul")
    linear_elem = entry.get("linear_elem")
    op_name = ("+".join(t.rsplit(".", 1)[-1] for t in chain_fx) if chain_fx
               else composite["kind"] if composite
               else "matmul" if matmul
               else "linear+elementwise" if linear_elem else entry["op"])
    has_valid = (not composite) and (not chain_fx) and (not matmul) \
        and (not linear_elem) and bool(entry["valid"])
    # v4: composite/chain modules prove graph_denotes_chain by stepped
    # evaluation over named per-node values (linear memory; the v3 monolithic
    # simp OOMs on SELU / MinGPT-gelu).
    # v5: matmul modules additionally emit the flat-buffer contract spec
    # (`specAt` + @[grind] specAt_eq) and the sidecar `kernel_contract` block
    # the import gate wires with --spec-indexed.
    # v6: the kernel contract is UNCONDITIONAL — sidecar `valid` is always
    # null (bit-for-bit equality on all inputs, NaN/-0.0 included); `valid`
    # stays in the module as documentation only.
    # v7: linear_elementwise modules emit the flat-buffer `specAt` (scalar
    # epilogue over IndexedSpecs.linearSpecAt), the machine-checked
    # `specAt_eq_reference` agreement, and the sidecar `kernel_contract`.
    GEN_VERSION = 7

    sidecar = {
        "problem": args.problem,
        "level": args.level,
        "module": module,
        "namespace": ns,
        "spec": None if (matmul or linear_elem) else f"{ns}.spec",
        # The kernel contract is UNCONDITIONAL (bit-for-bit on ALL inputs,
        # NaN/-0.0 included): no validity predicate is ever wired, so the
        # gate emits an unguarded ensures. Decided 2026-09-02; the module
        # still defines `valid` (has_valid) as documentation of the
        # divergence of NaN-dropping kernel forms.
        "valid": None,
        "shape": [matmul["m"], matmul["n"]] if matmul else shape,
        "op_chain": chain_fx if chain_fx else [op_name],
        "fxir_artifact": str(artifact.relative_to(REPO)),
        "fxir_sha256": fxir_sha,
        "gen_version": GEN_VERSION,
        "generated_by": "scripts/generate-spec-module.py",
    }
    if matmul:
        # Non-elementwise family: no scalar `spec`. The import gate wires the
        # INDEXED contract below (placeholders __IN0__/__IN1__/__NAT<i>__ are
        # resolved by the translator against the candidate's own signature).
        sidecar["spec_kind"] = "matmul_2d"
        sidecar["dims"] = matmul
        sidecar["reference"] = f"{ns}.reference"
        sidecar["kernel_contract"] = {
            "spec_indexed": f"{ns}.specAt __IN0__ __IN1__",
            "bound": f"({matmul['m']} * {matmul['n']})",
            "binds": [f"__NAT0__ = {matmul['m']}",
                      f"__NAT1__ = {matmul['n']}",
                      f"__NAT2__ = {matmul['k']}"],
            "signature_convention":
                "matmul(const float* A, const float* B, float* C, "
                "int M, int N, int K) — inputs A,B then output C; integer "
                "dims declared in order M, N, K",
        }

    prev = (json.loads(out_side.read_text())
            if out_side.exists() else {})
    if (not args.force and out_lean.exists()
            and prev.get("fxir_sha256") == fxir_sha
            and prev.get("gen_version") == GEN_VERSION):
        print(f"up to date: {out_lean.relative_to(REPO)}")
    elif linear_elem:
        ir_nodes, pairs, out_id = probe_graph(artifact)
        text, extra = mk_linear_module(
            ir_nodes, pairs, out_id, slug=args.problem, level=args.level,
            ns=ns, artifact_rel=str(artifact.relative_to(REPO)),
            fxir_sha=fxir_sha)
        sidecar["shape"] = ir_nodes[out_id][3]
        sidecar.update(extra)
        out_lean.parent.mkdir(parents=True, exist_ok=True)
        out_lean.write_text(text)
        out_side.write_text(json.dumps(sidecar, indent=2) + "\n")
        print(f"wrote {out_lean.relative_to(REPO)} (linear+elementwise, "
              f"{len(ir_nodes)} IR nodes)")
    elif matmul:
        ir_nodes, _pairs, out_id = probe_graph(artifact)
        expected = [(0, [], "input"), (1, [], "input"), (2, [0, 1], "matmul")]
        if [(n[0], n[1], n[2]) for n in ir_nodes] != expected or out_id != 2:
            print(f"SPEC_UNAVAILABLE: imported matmul graph structure "
                  f"{ir_nodes} (output {out_id}) is not the wired 3-node form "
                  f"{expected} (output 2)", file=sys.stderr)
            sys.exit(2)
        text = TEMPLATE_MATMUL.format(
            slug=args.problem, level=args.level,
            shape_x=f"{matmul['m']}x{matmul['k']}@{matmul['k']}x{matmul['n']}",
            artifact=str(artifact.relative_to(REPO)), fxir_sha=fxir_sha,
            namespace=ns, m=matmul["m"], k=matmul["k"], n=matmul["n"])
        out_lean.parent.mkdir(parents=True, exist_ok=True)
        out_lean.write_text(text)
        out_side.write_text(json.dumps(sidecar, indent=2) + "\n")
        print(f"wrote {out_lean.relative_to(REPO)} (matmul "
              f"{matmul['m']}x{matmul['k']}@{matmul['k']}x{matmul['n']}; "
              "kernel-side contract wiring pending)")
    elif chain_fx:
        ir_nodes, pairs, out_id = probe_graph(artifact)
        stepped = mk_stepped_proof(ir_nodes, pairs, out_id)
        nodes = sorted(fxir["nodes"], key=lambda n: n["id"])
        mids = [n for n in nodes if n["op"] not in ("placeholder", "output")]
        ph_id = next(n["id"] for n in nodes if n["op"] == "placeholder")
        out_node = next(n for n in nodes if n["op"] == "output")
        out_arg_id = out_node["args"][0]["$node"]
        mk = mk_fx_chain(mids, ph_id, out_arg_id, [v for _, v in pairs])
        payload_body = "".join(
            f"      if id = {cid} then "
            f"some ⟨1, Tensor.dim fun _ => Tensor.scalar {lean_lit(v)}⟩ else\n"
            for cid, v in pairs) + "      none"
        spec_doc = (f"PyTorch semantics of the traced elementwise chain "
                    f"`{' -> '.join(chain_fx)}` (mirroring the importer's "
                    f"lowering; division as `* (1/..)`, pow unrolled), at "
                    f"core Float32.")
        text = TEMPLATE_COMPOSITE.format(
            slug=args.problem, level=args.level,
            shape_x="x".join(str(d) for d in shape), op=op_name,
            artifact=str(artifact.relative_to(REPO)), fxir_sha=fxir_sha,
            namespace=ns, shape_lean=shape_to_lean(shape),
            spec_doc=spec_doc, spec_body=mk["spec_body"],
            chain_body=mk["chain_body"], payload_body=payload_body,
            nv_block=stepped["nv_block"], steps_block=stepped["steps_block"],
            valid_block="")
        out_lean.parent.mkdir(parents=True, exist_ok=True)
        out_lean.write_text(text)
        out_side.write_text(json.dumps(sidecar, indent=2) + "\n")
        print(f"wrote {out_lean.relative_to(REPO)} (fx-chain {op_name})")
    elif composite:
        ir_nodes, pairs, out_id = probe_graph(artifact)
        if len(pairs) != composite["n_consts"]:
            print(f"SPEC_UNAVAILABLE: const probe returned {len(pairs)} "
                  f"literals, lowering mirror expects {composite['n_consts']} "
                  f"(importer changed? {pairs})", file=sys.stderr)
            sys.exit(2)
        stepped = mk_stepped_proof(ir_nodes, pairs, out_id)
        mk = mk_composite(composite["kind"], [v for _, v in pairs])
        payload_body = "".join(
            f"      if id = {cid} then "
            f"some ⟨1, Tensor.dim fun _ => Tensor.scalar {lean_lit(v)}⟩ else\n"
            for cid, v in pairs) + "      none"
        text = TEMPLATE_COMPOSITE.format(
            slug=args.problem, level=args.level,
            shape_x="x".join(str(d) for d in shape), op=composite["kind"],
            artifact=str(artifact.relative_to(REPO)), fxir_sha=fxir_sha,
            namespace=ns, shape_lean=shape_to_lean(shape),
            spec_doc=composite["spec_doc"], spec_body=mk["spec_body"],
            chain_body=mk["chain_body"], payload_body=payload_body,
            nv_block=stepped["nv_block"], steps_block=stepped["steps_block"],
            valid_block="")
        out_lean.parent.mkdir(parents=True, exist_ok=True)
        out_lean.write_text(text)
        out_side.write_text(json.dumps(sidecar, indent=2) + "\n")
        print(f"wrote {out_lean.relative_to(REPO)} (composite {composite['kind']})")
    else:
        valid_block = (VALID_TEMPLATE.format(valid=entry["valid"],
                                             valid_doc=entry["valid_doc"])
                       if entry["valid"] else "")
        checks_block = ""
        if entry["checks"]:
            checks_block = ("\n-- [GEN: faithfulness-checks]  per-op decide "
                            "spot-checks\n" + "\n".join(entry["checks"]) + "\n")
        bridges_block = ""
        if entry["bridges"]:
            bridges_block = ("\n-- [GEN: kernel-bridges]  @[grind] scalar bridges: "
                             "the kernel's emitted per-element\n"
                             "-- forms equal `spec` (guarded by `valid` where the "
                             "divergence demands it)\n"
                             + "\n\n".join(entry["bridges"]) + "\n")
        text = TEMPLATE.format(
            slug=args.problem, level=args.level,
            shape_x="x".join(str(d) for d in shape), op=entry["op"],
            artifact=str(artifact.relative_to(REPO)), fxir_sha=fxir_sha,
            namespace=ns, shape_lean=shape_to_lean(shape),
            spec_doc=entry["spec_doc"], spec_body=entry["spec_body"],
            valid_block=valid_block, guard_lhs=entry["guard_lhs"],
            checks_block=checks_block, bridges_block=bridges_block,
            simp_lemmas=", ".join(entry["simp_lemmas"]))
        out_lean.parent.mkdir(parents=True, exist_ok=True)
        out_lean.write_text(text)
        out_side.write_text(json.dumps(sidecar, indent=2) + "\n")
        print(f"wrote {out_lean.relative_to(REPO)}")

    if args.build:
        lake = resolve_lake()
        r = subprocess.run([lake, "build", module], cwd=REPO,
                           capture_output=True, text=True, timeout=1800)
        tail = (r.stdout + r.stderr)[-3000:]
        if r.returncode != 0 or "error" in (r.stdout + r.stderr):
            print(f"SPEC_UNAVAILABLE: spec module failed to build:\n{tail}",
                  file=sys.stderr)
            sys.exit(2)
        print(f"built {module}")


if __name__ == "__main__":
    main()
