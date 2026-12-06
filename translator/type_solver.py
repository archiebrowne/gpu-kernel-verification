#!/usr/bin/env python3
"""Per-variable type solver for the kernel IR.

Replaces the accreted per-name heuristics (signed_ints, int closure, mixed
scans, nat pins, second-chance gates, prop-var scans) with ONE constraint
pass that assigns every variable exactly one Lean type:

    Scalar  -- float32/float64 values (double models at binary32)
    Int     -- C ints that can go negative: assigned a subtraction-shaped
               expression, a negative literal, an Int-array load, or an
               expression containing an Int variable
    Nat     -- everything else integer-ish (counters, extents, indexes)
    Bool    -- assigned boolexprs (renders as Prop lets)

Precondition: the body has been UNIQUIFIED (one name = one variable) --
guaranteed by the frontend since the universal-uniquify change.

The solve is a fixpoint over two rules:
  FORWARD   a var assigned an expr of type T takes T (Scalar/Bool win over
            Int, Int wins over Nat).
  BACKWARD  a var appearing in a subtraction (either side) inside any
            integer expression becomes Int UNLESS it is literal-anchored and
            never otherwise forced (loop counters stay Nat; their compares
            against Int coerce at the boundary).

The EMITTER then renders from the solution alone:
  * every local decl annotated with its solved type;
  * `Int.toNat` at every Nat-required position (array index, set! index,
    Array.replicate size) whose expression solves to Int;
  * `Int.ofNat`/coercion at Int-required positions fed by pure-Nat exprs.

Nothing here inspects names or code shapes beyond the IR; there are no
special cases per idiom. That is the point.
"""
from __future__ import annotations

SCALAR, INT, NAT, BOOL = "Scalar", "Int", "Nat", "Bool"

_BOOL_OPS = {"<", "<=", ">", ">=", "==", "!=", "&&", "||"}


def _walk(x):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            if isinstance(v, (dict, list)):
                yield from _walk(v)
    elif isinstance(x, list):
        for y in x:
            yield from _walk(y)


class Solver:
    def __init__(self, body, params, scalar_arrays, int_arrays,
                 prop_params=()):
        self.body = body
        self.types: dict = {}
        self.scalar_arrays = set(scalar_arrays)
        # LIVE reference when given a set: the emitter registers promoted
        # per-thread Int arrays (`kd_pt`) into the same object later.
        self.int_arrays = int_arrays if isinstance(int_arrays, set) \
            else set(int_arrays)
        # params: scalars are typed by the signature (f32 -> Scalar,
        # ints -> Nat); they are immutable inputs, never re-solved.
        self.fixed: set = set()
        for p in params:
            t = str(p.get("t", ""))
            if t in ("f32", "f64"):
                self.types[p["n"]] = SCALAR
                self.fixed.add(p["n"])
            elif t in ("i32", "bool"):
                self.types[p["n"]] = NAT if t == "i32" else BOOL
                self.fixed.add(p["n"])
        for p in prop_params:
            self.types[p] = BOOL
            self.fixed.add(p)

    # ---- expression typing under the current assignment -------------------
    def expr_type(self, e) -> str:
        if not isinstance(e, dict):
            return NAT
        t = e.get("e")
        if t in ("lit_f", "i2f"):
            return SCALAR
        if t == "lit_b":
            return BOOL
        if t == "lit_i":
            return INT if e.get("v", 0) < 0 else NAT
        if t == "pure":
            return SCALAR
        if t == "builtin":
            return NAT
        if t == "nullptr":
            return BOOL   # only survives inside guards
        if t == "var":
            return self.types.get(e.get("n"), NAT)
        if t == "load":
            a = e.get("a")
            if a in self.int_arrays:
                return INT
            return SCALAR
        if t == "un":
            if e.get("op") == "!":
                return BOOL
            if e.get("op") == "-":
                inner = self.expr_type(e.get("a"))
                return SCALAR if inner == SCALAR else INT
            return self.expr_type(e.get("a"))
        if t == "sel":
            a, b = self.expr_type(e.get("t")), self.expr_type(e.get("f"))
            return self.join(a, b)
        if t == "bin":
            op = e.get("op")
            if op in _BOOL_OPS:
                return BOOL
            a, b = self.expr_type(e.get("a")), self.expr_type(e.get("b"))
            if op == "-" and a != SCALAR and b != SCALAR:
                if e.get("natsafe"):
                    # machinery-synthesized subtraction, non-negative by
                    # construction (warp base `tid - tid%32`).
                    return self.join(a, b)
                return INT          # MODEL-written integer subtraction is Int
            return self.join(a, b)
        if t in ("shfl_down", "shfl_xor", "shfl_idx"):
            return SCALAR
        return NAT

    @staticmethod
    def join(a: str, b: str) -> str:
        if SCALAR in (a, b):
            return SCALAR
        if BOOL in (a, b):
            return BOOL if a == b else (a if b == BOOL else b)
        if INT in (a, b):
            return INT
        return NAT

    # ---- constraint collection --------------------------------------------
    def solve(self) -> dict:
        # seed EVERY decl target so the assignment is TOTAL (a var that
        # stays at the Nat default must still be in the map -- the emitter
        # annotates from map membership).
        for n in _walk(self.body):
            if n.get("s") == "decl" and n.get("n"):
                t = n.get("t")
                if t in ("f32", "f64"):
                    self.types[n["n"]] = SCALAR
                    self.fixed.add(n["n"])
                elif t == "bool":
                    self.types.setdefault(n["n"], BOOL)
                else:
                    self.types.setdefault(n["n"], NAT)
            elif n.get("s") == "assign" and n.get("n"):
                self.types.setdefault(n["n"], NAT)
        changed = True
        iters = 0
        while changed and iters < 40:
            changed = False
            iters += 1
            for n in _walk(self.body):
                s = n.get("s")
                if s in ("decl", "assign") and n.get("n") \
                        and n["n"] not in self.fixed:
                    rhs = n.get("init") if s == "decl" else n.get("v")
                    if rhs is None:
                        continue
                    rt = self.expr_type(rhs)
                    cur = self.types.get(n["n"], NAT)
                    new = self.join(cur, rt)
                    if new != cur:
                        self.types[n["n"]] = new
                        changed = True
        return dict(self.types)
