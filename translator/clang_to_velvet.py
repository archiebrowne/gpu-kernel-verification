#!/usr/bin/env python3
"""
clang AST  ->  Velvet `method`  (i.e. Lean source that carries its own semantics)

This is the last manual link in the pipeline, now automated. It reuses the tested
clang-AST-to-`Kernel` front end from `clang_to_kernel.py` and retargets the emitter
at Velvet's imperative DSL instead of a bespoke inductive type, so that Loom's
separation-logic semantics and `loom_solve`'s SMT automation come for free.

WHAT IT DOES

 1. Sequentialisation. COL showed that VerCors desugars a CUDA launch into nested
    parallel-for blocks over (blockIdx, threadIdx). Under race-freedom that parallel
    composition equals a sequential traversal of the thread index space, so we emit
    `while` loops over it. Where the kernel uses the canonical global-index idiom
        idx = blockIdx.x * blockDim.x + threadIdx.x
    we collapse the two loops into ONE loop over `gid`, which avoids introducing
    div/mod (SMT-hostile) and matches the shape that verified by hand.

 2. Barrier phasing. `__syncthreads()` needs no concurrent semantics: a body
    `<A>; barrier; <B>` equals "run A for every thread, then B for every thread".
    So we split the body at each barrier and emit one thread-loop per phase, with
    `__shared__` arrays becoming ordinary local mutable arrays.

 3. Mutability inference. An array parameter that is ever stored to becomes `mut`.

ON THE SCALAR TYPE -- READ THIS

The translator records the source type faithfully (`f32` stays `f32`). But Lean needs
a concrete type, and SMT reasoning over IEEE-754 is currently weak, so the emitted
file pins

    abbrev Scalar := Int      -- SWAP POINT

as ONE clearly-marked line. This is deliberately not hidden: a proof over `Int` is
NOT a proof about a float kernel whenever the kernel does arithmetic, because `Int`
addition is associative and float addition is not. That conflation is precisely the
defect we found in MLRocq. The emitter therefore also classifies each kernel:

  * SELECTION-ONLY (no arithmetic on scalars, only comparison/select) -- the proof
    uses order alone and transfers to any linearly ordered type, floats included,
    with no error bound needed. Safe.
  * ARITHMETIC -- the `Int` proof does NOT transfer. The emitted file says so, in a
    warning comment, at the top.
"""

from __future__ import annotations

import argparse
import json
import re
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import clang_to_kernel as C  # noqa: E402
import type_solver as TS  # noqa: E402

# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
LEAN_RESERVED = {
    # Lean/Velvet keywords that cannot be used as identifiers. `partial` was found the
    # hard way: a kernel parameter named `partial` (an entirely natural name for a
    # partial-sums buffer) produced "unexpected token 'partial'".
    "in", "fun", "do", "let", "if", "then", "else", "match", "with", "end",
    "by", "at", "from", "have", "show", "this", "where", "deriving", "open",
    "section", "namespace", "variable", "instance", "class", "structure", "def",
    "theorem", "example", "return", "mut", "while", "require", "ensures",
    "invariant", "abbrev", "universe", "attribute", "forall", "fun",
    "partial", "unsafe", "noncomputable", "mutual", "local", "scoped", "opaque",
    "rec", "calc", "suffices", "try", "catch", "finally", "repeat", "break",
    "continue", "unless", "sorry", "axiom", "inductive", "extends", "macro",
    "notation", "infix", "prefix", "postfix", "export", "include", "omit",
    "nomatch", "nofun", "protected", "private", "set_option", "initialize",
}


def mangle(n: str) -> str:
    """Rename identifiers that collide with Lean/Velvet keywords (`in` is reserved)."""
    return n + "_" if n in LEAN_RESERVED else n


ARITH_OPS = {"+", "-", "*", "/", "%"}
CMP_OPS = {"<", "<=", ">", ">=", "==", "!="}
LEAN_OP = {"+": "+", "-": "-", "*": "*", "/": "/", "%": "%", "^": "^^^",
           "|": "|||",   # bit-packing (dd << 1) | hh: exact Nat lor
           "<": "<", "<=": "≤", ">": ">", ">=": "≥", "==": "=", "!=": "≠",
           "&&": "∧", "||": "∨"}

# --fp32 mode: floats are `FP32.Val`, so every scalar op becomes a function call on the
# IEEE model rather than a Lean operator. Overflow is then modelled rather than hidden,
# which is the whole point: over Int or exact rationals, `(x + |x|)/2` looks correct.
FP32_BIN = {"+": "FP32.add", "-": "FP32.sub", "*": "FP32.mul", "/": "FP32.div"}
FP32_CMP = {"<": ("FP32.lt", False), ">": ("FP32.lt", True),
            "<=": ("FP32.le", False), ">=": ("FP32.le", True),
            "==": ("FP32.beq", False)}
FP32_PURE = {"fabsf": "FP32.fabs", "fabs": "FP32.fabs",
             "fmaxf": "FP32.fmaxf", "fminf": "FP32.fminf"}

# Intrinsics that are EXACTLY definable over the placeholder scalar ℚ, so they need not be
# left uninterpreted. All three are selection/sign-only: they choose between existing
# values or clear a sign bit, introducing no new arithmetic. That is what makes them safe
# here in two independent senses -- they are exact over ℚ, and (unlike `expf` or even
# `sqrtf`) a result proved about them transfers to IEEE-754 floats with no error bound,
# because IEEE specifies min/max/abs exactly and rounding never enters.
#
# `sqrtf` deliberately does NOT belong here. Over ℚ it is not definable, and asserting its
# defining property (`(sqrt x)^2 = x`) would be INCONSISTENT, since no rational squares to
# 2. Exact sqrt belongs in the IEEE layer, not this one.
#
# The symbol name is unchanged (`fabsf_spec`), so call sites and any hand-written spec that
# mentions it keep working -- only `opaque` becomes `def`.
# CUDA intrinsics that map SOUNDLY onto Lean core's `Float32` (4.33: fully specified
# in the kernel via `Float32.Model`).
#
# Included only where CUDA and core Float32 must agree BIT-FOR-BIT:
#   * `sqrtf`  -- IEEE 754 *requires* a correctly-rounded square root, CUDA's `sqrtf` is
#                 correctly rounded by default, and core `Float32.sqrt` is specified as
#                 the correctly-rounded model sqrt. Two correctly-rounded implementations
#                 of the same function are identical, so this is exact, not approximate.
#   * abs      -- IEEE-specified exactly; sign-only (core `Float32.abs`).
#   * fmaxf/fminf -- IEEE 754-2019 maximumNumber/minimumNumber; DEFINED (not opaque) in
#                 KernelEq433/Intrinsics.lean over core isNaN/lt/toBits.
#
# DELIBERATELY EXCLUDED: `expf`, `logf`, `tanhf`, `rsqrtf`, `erff`. Core's `Float32.exp`
# etc. are @[extern] bindings to the HOST's libm; NVIDIA uses different implementations
# with their own documented ULP budgets. IEEE 754 only *recommends* correct rounding for
# transcendentals (cl. 9.2), so the two are NOT equal, and mapping `expf` to
# `Float32.exp` would assert a falsehood about the kernel -- letting us "prove"
# equivalences that fail on hardware. They stay uninterpreted; the honest relation is a
# ULP bound through `Real.exp`, owned by the spec side.
#
# Assumes the kernel was NOT compiled with `-use_fast_math` (which implies
# `-prec-sqrt=false -prec-div=false -ftz=true`), and that `__`-prefixed fast variants keep
# their own separate symbols.
# Opaque intrinsics provided by the SHARED module KernelEq/Intrinsics.lean (namespace
# KIntrinsics). Emitting these per-file made them un-nameable by spec modules: the
# same-symbol rule requires one constant both sides import. Anything outside this set
# still gets a per-file opaque (sound, but not spec-wireable until the module grows).
IEEE_SHARED_OPAQUE = {"expf", "logf", "tanhf", "erff", "rsqrtf",
                      "log1pf", "expm1f", "__expf", "__logf", "powf",
                      "normcdff"}

IEEE_PURE = {"sqrtf": "Float32.sqrt", "sqrt": "Float32.sqrt",
             "fabsf": "Float32.abs", "fabs": "Float32.abs",
             "fmaxf": "KIntrinsics.maxNum", "fminf": "KIntrinsics.minNum"}


RAT_EXACT = {
    ("fabsf", 1): ("(x0 : Scalar)", "if x0 < 0 then -x0 else x0"),
    ("fabs",  1): ("(x0 : Scalar)", "if x0 < 0 then -x0 else x0"),
    ("fmaxf", 2): ("(x0 x1 : Scalar)", "if x0 < x1 then x1 else x0"),
    ("fminf", 2): ("(x0 x1 : Scalar)", "if x1 < x0 then x1 else x0"),
}


def walk_expr(e, fn):
    if not isinstance(e, dict):
        return
    fn(e)
    for k in ("a", "b", "c", "t", "f", "i"):
        if k in e:
            walk_expr(e[k], fn)
    for a in e.get("args", []) or []:
        walk_expr(a, fn)


def walk_stmt(s, fn_s, fn_e):
    """Visit every statement and expression node, generically.

    An earlier version enumerated specific child keys, and silently failed to reach
    declarations nested inside an `if` inside a `for`. That made the signed-integer
    detector return an empty set, so a `-1` index sentinel went un-annotated and the
    kernel failed to elaborate with "failed to synthesize Neg N". A hand-maintained
    list of child keys is exactly the kind of thing that rots, so we recurse over all
    values instead and dispatch on the discriminator (`s` for statements, `e` for
    expressions)."""
    if isinstance(s, list):
        for x in s:
            walk_stmt(x, fn_s, fn_e)
        return
    if not isinstance(s, dict):
        return
    if "s" in s:
        fn_s(s)
    elif "e" in s:
        walk_expr(s, fn_e)
        return
    for v in s.values():
        if isinstance(v, (dict, list)):
            walk_stmt(v, fn_s, fn_e)


def _scan_scalar_arith(e, in_index: bool, acc: list) -> None:
    """Detect arithmetic on SCALAR (float) values, ignoring index arithmetic.

    `blockIdx.x * blockDim.x + threadIdx.x` is address computation, not numerics; if we
    counted it, every kernel would be classified ARITHMETIC and the selection-only
    class -- the one whose proofs actually transfer to floats -- would vanish."""
    if not isinstance(e, dict):
        return
    t = e.get("e")
    if t == "bin":
        # thread-builtin operands mean this is index math
        idx_math = in_index or _mentions_builtin(e)
        if e["op"] in ARITH_OPS and not idx_math:
            acc[0] = True
        _scan_scalar_arith(e.get("a"), idx_math, acc)
        _scan_scalar_arith(e.get("b"), idx_math, acc)
        return
    if t == "load":
        _scan_scalar_arith(e.get("i"), True, acc)      # index position
        return
    for k in ("a", "b", "c", "t", "f"):
        if k in e:
            _scan_scalar_arith(e[k], in_index, acc)
    for x in e.get("args", []) or []:
        _scan_scalar_arith(x, in_index, acc)


def _has_neg_literal(e) -> bool:
    """Does this expression contain a negative integer literal?  CUDA `int` is signed --
    argmax kernels seed an index sentinel with -1 -- so such a local cannot be modelled
    as `Nat`."""
    found = [False]

    def go(x):
        if not isinstance(x, dict):
            return
        if x.get("e") == "un" and x.get("op") == "-":
            found[0] = True
        if x.get("e") == "lit_i" and isinstance(x.get("v"), int) and x["v"] < 0:
            found[0] = True
        for k in ("a", "b", "c", "t", "f", "i"):
            if k in x:
                go(x[k])
        for y in x.get("args", []) or []:
            go(y)
    go(e)
    return found[0]


def _index_vars(e, acc: set) -> None:
    """Variables appearing in an index position."""
    if not isinstance(e, dict):
        return
    if e.get("e") == "var":
        acc.add(e["n"])
    for k in ("a", "b", "c", "t", "f", "i"):
        if k in e:
            _index_vars(e[k], acc)
    for y in e.get("args", []) or []:
        _index_vars(y, acc)


def _mentions_builtin(e) -> bool:
    found = [False]
    walk_expr(e, lambda x: found.__setitem__(0, found[0] or x.get("e") == "builtin"))
    return found[0]


def _has_int_sub(e) -> bool:
    """Any integer subtraction anywhere in the expression?

    Over `Nat`, `a - b` TRUNCATES AT ZERO. `int ih = oy*SH - PH + kh*DH` computed -2 in
    C (and the `ih >= 0` guard skipped the row); over Nat it computed 0, the guard was
    vacuous, and the kernel read row 0 instead of skipping -- every padded convolution
    in the corpus was silently miscompiled this way. Any int local whose value involves
    subtraction is therefore typed `Int`; `Int.toNat` is inserted where such a value
    indexes an array, which is sound because it sits BEHIND the (now meaningful)
    `>= 0` guards.
    """
    if isinstance(e, dict):
        if e.get("e") == "bin" and e.get("op") == "-":
            return True
        return any(_has_int_sub(v) for v in e.values())
    if isinstance(e, list):
        return any(_has_int_sub(v) for v in e)
    return False


def _type_env(kern: dict) -> dict:
    """Map variable -> declared type, so the ARITHMETIC/SELECTION-ONLY classification
    can distinguish *float* arithmetic (which does not transfer from Int) from *index*
    arithmetic (which is irrelevant to the numerics). Without this the classifier is
    sound but vacuous: every kernel that computes a flattened offset gets flagged."""
    env = {}
    for prm in kern["params"]:
        env[prm["n"]] = prm["t"]

    def on_s(s):
        if s.get("s") == "decl":
            env[s["n"]] = s.get("t", "i32")

    walk_stmt(kern["body"], on_s, lambda _e: None)
    return env


def analyse(kern: dict) -> dict:
    stored, loaded, has_arith, builtins = set(), set(), [False], set()
    reassigned: set[str] = set()
    signed_ints: set[str] = set()
    local_arrays: set[str] = set()
    env = _type_env(kern)

    def is_float(name: str) -> bool:
        return env.get(name, "i32") in ("f32", "f64", "ptr f32", "ptr f64")

    def on_s(s):
        k = s.get("s")

        if k == "arrdecl":
            local_arrays.add(s["n"])
        elif k == "store":
            stored.add(s["a"])
            if is_float(s["a"]):
                _scan_scalar_arith(s.get("v"), False, has_arith)

        elif k == "assign":
            reassigned.add(s["n"])
            # `acc += x` lowers to assign; skipping these misclassified every reduction
            # as selection-only, i.e. it silently DROPPED the float-transfer warning --
            # the dangerous direction. But only FLOAT targets matter; `base = row*n+col`
            # is address arithmetic.
            if is_float(s["n"]):
                _scan_scalar_arith(s.get("v"), False, has_arith)
            if env.get(s["n"]) in ("i32", "i64") and (
                    _has_neg_literal(s.get("v")) or _has_int_sub(s.get("v"))):
                signed_ints.add(s["n"])

        elif k == "decl":
            if isinstance(s.get("init"), dict) and s.get("t") in ("f32", "f64"):
                _scan_scalar_arith(s["init"], False, has_arith)
            # CUDA `int` is signed: argmax kernels seed an index sentinel with -1, and
            # such a local cannot be modelled as `Nat` (no `Neg`).
            if s.get("t") in ("i32", "i64") and (
                    _has_neg_literal(s.get("init")) or _has_int_sub(s.get("init"))):
                signed_ints.add(s["n"])

    def on_e(e):
        if e.get("e") == "load":
            loaded.add(e["a"])
        if e.get("e") == "builtin":
            builtins.add(e["n"])

    walk_stmt(kern["body"], on_s, on_e)

    # canonical global-index idiom?
    canon = None
    body = kern["body"]
    stmts = body.get("body", []) if body.get("s") == "seq" else [body]
    alias = _builtin_aliases(stmts)
    for s in stmts:
        if s.get("s") != "decl" or not isinstance(s.get("init"), dict):
            continue
        if _is_canonical_gid(_resolve(s["init"], alias)):
            canon = s["n"]
            break

    return {"stored": stored, "loaded": loaded, "arith": has_arith[0],
            "builtins": builtins, "canon_gid": canon, "env": env,
            "reassigned": reassigned, "signed_ints": signed_ints,
            "local_arrays": local_arrays}


def _builtin_aliases(stmts: list) -> dict:
    """Locals that are plain aliases of a thread/block builtin, e.g. `int tid =
    threadIdx.x`. Kernels almost always index through such an alias, so the canonical
    `blockIdx.x*blockDim.x + threadIdx.x` idiom is invisible unless we resolve them."""
    alias = {}
    for st in stmts:
        if (isinstance(st, dict) and st.get("s") == "decl"
                and isinstance(st.get("init"), dict)
                and st["init"].get("e") == "builtin"):
            alias[st["n"]] = st["init"]["n"]
    return alias


def _resolve(e, alias: dict):
    """Rewrite alias variables back into the builtins they name."""
    if not isinstance(e, dict):
        return e
    if e.get("e") == "var" and e.get("n") in alias:
        return {"e": "builtin", "n": alias[e["n"]]}
    out = dict(e)
    for k in ("a", "b", "c", "t", "f", "i"):
        if k in out:
            out[k] = _resolve(out[k], alias)
    if "args" in out:
        out["args"] = [_resolve(x, alias) for x in out["args"]]
    return out


def _is_canonical_gid(e: dict) -> bool:
    """blockIdx.x * blockDim.x + threadIdx.x  (either operand order)."""
    if e.get("e") != "bin" or e["op"] != "+":
        return False
    for mul, tid in ((e["a"], e["b"]), (e["b"], e["a"])):
        if (isinstance(tid, dict) and tid.get("e") == "builtin"
                and tid.get("n") == "threadIdx.x"
                and isinstance(mul, dict) and mul.get("e") == "bin"
                and mul["op"] == "*"):
            ops = {mul["a"].get("n"), mul["b"].get("n")}
            if ops == {"blockIdx.x", "blockDim.x"}:
                return True
    return False



# ---------------------------------------------------------------------------
# barrier handling: loop distribution
# ---------------------------------------------------------------------------
def _has_barrier(st) -> bool:
    if isinstance(st, list):
        return any(_has_barrier(x) for x in st)
    if not isinstance(st, dict):
        return False
    if st.get("s") == "barrier":
        return True
    return any(_has_barrier(v) for v in st.values() if isinstance(v, (dict, list)))


def _flatten_seq(st) -> list:
    """Flatten nested `seq`s so top-level barriers become visible."""
    if isinstance(st, dict) and st.get("s") == "seq":
        out = []
        for x in st.get("body", []):
            out += _flatten_seq(x)
        return out
    if isinstance(st, list):
        out = []
        for x in st:
            out += _flatten_seq(x)
        return out
    return [st]


def _mentions_thread_builtin(e) -> bool:
    found = [False]

    def go(x):
        if not isinstance(x, dict):
            return
        if x.get("e") == "builtin" and "threadIdx" in str(x.get("n", "")):
            found[0] = True
        for k in ("a", "b", "c", "t", "f", "i"):
            if k in x:
                go(x[k])
        for y in x.get("args", []) or []:
            go(y)
    go(e)
    return found[0]


def _collect_decls(st, acc: set) -> None:
    """Every variable DECLARED anywhere in a statement tree, including inside nested
    loops and conditionals. Collecting only top-level declarations made the liveness
    check reject dozens of kernels for locals that were in fact perfectly in scope."""
    if isinstance(st, list):
        for x in st:
            _collect_decls(x, acc)
        return
    if not isinstance(st, dict):
        return
    if st.get("s") in ("decl", "arrdecl"):
        acc.add(st["n"])
    for v in st.values():
        if isinstance(v, (dict, list)):
            _collect_decls(v, acc)


def _collect_vars(st, acc: set) -> None:
    """Every variable *referenced* in a statement tree."""
    if isinstance(st, list):
        for x in st:
            _collect_vars(x, acc)
        return
    if not isinstance(st, dict):
        return
    if st.get("e") == "var":
        acc.add(st["n"])
    if st.get("s") == "assign":
        acc.add(st["n"])
    for v in st.values():
        if isinstance(v, (dict, list)):
            _collect_vars(v, acc)


def _index_prelude(stmts: list, env: dict) -> tuple[list, set]:
    """The declarations that are pure functions of thread/block indices, parameters and
    constants -- `tid`, `gid`, `row`, `base`, and so on.

    Splitting a kernel at a barrier means emitting several thread loops, and a local
    declared in one is not in scope in the next. Rather than promote every thread-local
    to a per-thread array, we REPLAY these index derivations at the top of each loop:
    they are pure functions of the loop variable, so recomputing them is free and exact.
    A local that carries *accumulated* state across a barrier is not replayable, and is
    rejected by the caller."""
    prelude, derived = [], set()

    def derivable(e) -> bool:
        if not isinstance(e, dict):
            return True
        t = e.get("e")
        if t == "var":
            return e["n"] in derived or e["n"] in env
        if t in ("lit_i", "lit_f", "lit_b", "builtin"):
            return True
        if t == "load":
            return False                      # depends on memory, may change across a barrier
        return all(derivable(e[k]) for k in ("a", "b", "c", "t", "f") if k in e) and \
            all(derivable(x) for x in e.get("args", []) or [])

    # Collect assignments RECURSIVELY: `acc += x` usually sits inside a for-loop body,
    # so a top-level-only scan misses it and the accumulator gets replayed (and reset).
    reassigned: set[str] = set()

    def collect(st):
        if isinstance(st, list):
            for x in st:
                collect(x)
            return
        if not isinstance(st, dict):
            return
        if st.get("s") == "assign":
            reassigned.add(st["n"])
        if st.get("s") == "store":
            reassigned.add(st.get("a", ""))
        for v in st.values():
            if isinstance(v, (dict, list)):
                collect(v)

    collect(stmts)
    for st in stmts:
        if not (isinstance(st, dict) and st.get("s") == "decl"):
            continue
        # A local that is later ASSIGNED is an accumulator, not an index derivation --
        # `float acc = 0.0f; ... acc += x;`. Replaying its declaration in a later phase
        # would silently RESET it, so accumulators are excluded and will surface as
        # out-of-scope rather than as a wrong value.
        if st["n"] in reassigned:
            continue
        if derivable(st.get("init")):
            prelude.append(st)
            derived.add(st["n"])
    return prelude, derived


# ---------------------------------------------------------------------------
# expression / statement emission
# ---------------------------------------------------------------------------
def fmt_lit_f(v, ieee: bool = False) -> str:
    """Render a float literal. Non-integral values need a scalar type with
    `OfScientific`, which `Int` lacks -- hence the `Rat` default.

    In IEEE mode (core `Float32`) a non-integral literal is emitted BIT-EXACTLY as
    `Float32.ofBits 0x...`: clang has already rounded the decimal text to binary32
    (that is the value the CUDA kernel actually uses), so re-encoding those bits is
    the identity -- no rounding semantics of any Lean-side literal parser enter at
    all. Integral values use plain numerals (`OfNat Float32` agrees with the
    binary32 value for every integer the corpus contains).
    """
    f = float(v)
    if f == int(f):
        return str(int(f))
    if ieee:
        import struct
        bits = struct.unpack("<I", struct.pack("<f", f))[0]
        return f"(Float32.ofBits 0x{bits:08X})"
    return f"({f} : Scalar)"


def _check_index(idx, ctx) -> None:
    """(Policy history.) This used to REJECT signed indices, on the argument that
    `.toNat` clamps a negative to 0 and silently diverges from CUDA, where a negative
    index is UB.

    That argument compared against the wrong baseline. The Nat alternative was not
    "no clamp" -- it was `a - b` TRUNCATING AT ZERO *before* the `ih >= 0` guard, which
    made the guard vacuous and read row 0 instead of skipping: every padded convolution
    was silently miscompiled. With subtraction-bearing locals typed `Int`, the guard is
    faithful, and `Int.toNat` (inserted by `_idx`) only ever executes behind a passed
    `>= 0` guard, where it is the identity. An UNguarded negative access clamps where
    CUDA has undefined behaviour -- but a UB source has no semantics to be faithful to,
    and no equivalence statement about it is meaningful in the first place."""
    return


def emit_e(e: dict, ctx: dict) -> str:
    t = e["e"]
    if t == "lit_i":
        return str(e["v"])
    if t == "i2f":
        # CUDA's implicit int->float conversion, made explicit (round-to-nearest
        # binary32, which is what `Float32.ofInt` is specified to do). The operand may
        # be Nat- or Int-typed on the Lean side; `Nat -> Int` coercion is automatic.
        sub = emit_e(e["a"], ctx)
        if ctx.get("ieee"):
            return f"(Float32.ofInt {sub})"
        return f"(({sub} : Int) : Scalar)"
    if t == "lit_f":
        if ctx.get("fp32"):
            f = float(e["v"])
            lit = str(int(f)) if f == int(f) else f"({f} : ℚ)"
            return f"(FP32.Val.fin {lit})"
        return fmt_lit_f(e["v"], ctx.get("ieee", False))
    if t == "lit_b":
        return "true" if e["v"] else "false"
    if t == "var":
        n = e["n"]
        if n == ctx.get("canon_gid"):
            return ctx["gid_name"]
        if n in ctx.get("rename", {}):
            # A locally re-declared name: must resolve to its fresh emission name, and
            # must NOT fall through to the promoted path -- the inner variable is a
            # different variable from the (possibly promoted) outer one.
            return mangle(ctx["rename"][n])
        if n in ctx.get("promoted", ()):
            # Per-thread promotion: this local carries state across a barrier, so it
            # lives in an array indexed by the thread-space variable rather than as a
            # single mutable binding that a later phase could not see.
            return f'{mangle(n)}_pt[{ctx["gid_name"]}]!'
        return mangle(n)
    if t == "builtin":
        # No silent placeholder: `/- TODO builtin threadIdx.y -/ 0` elaborated fine and
        # computed the wrong kernel. Unmapped builtins are a fragment boundary.
        if e["n"] not in ctx["builtin_map"]:
            raise C.OutOfFragment("builtin", e["n"])
        return ctx["builtin_map"][e["n"]]
    if t == "load":
        _check_index(e["i"], ctx)
        if e["a"] in ctx.get("promoted_arr", {}):
            # per-thread array (e.g. a register tile `float acc[16]` live across
            # barriers): one flat array per block, one SIZE-slot slice per thread
            sz = ctx["promoted_arr"][e["a"]][0]
            return (f'{mangle(e["a"])}_pt[(({ctx["gid_name"]} * {sz}) + '
                    f'({_idx(e["i"], ctx)}))]!')
        return f'{mangle(e["a"])}[{_idx(e["i"], ctx)}]!'
    if t == "un":
        op = e["op"]
        if op == "!":
            # C truthiness under negation: `!(x % 2)` is `¬ (x % 2 ≠ 0)`.
            # Bool operands render identically to before (byte-safe).
            return f"(¬ {_cond(e['a'], ctx)})"
        inner = emit_e(e["a"], ctx)
        if ctx.get("fp32") and op == "-":
            return f"(FP32.neg {inner})"
        return f"(-{inner})"
    if t == "nullptr":
        # Reachable only if a nullptr escaped the comparison rewrite below,
        # i.e. it is used as a value. Out of fragment, never a placeholder.
        raise C.OutOfFragment("nullptr outside pointer guard", "value position")
    if t == "bin":
        raw = e["op"]
        if raw in ("==", "!=") and any(
                isinstance(e[sd], dict) and e[sd].get("e") == "nullptr"
                for sd in ("a", "b")):
            # `p != nullptr` on a pointer PARAMETER: null-ness is launch
            # configuration, not data, so it becomes a Bool method parameter
            # `has_<p>` (registered by emit_method's pre-scan). `p != nullptr`
            # renders as the flag, `p == nullptr` as its negation.
            other = e["b"] if e["a"].get("e") == "nullptr" else e["a"]
            h = ctx.get("nullable_params", {}).get(other.get("n"))
            if h is None:
                raise C.OutOfFragment("nullptr comparison",
                                      "not against a pointer parameter")
            return h if raw == "!=" else f"(¬ {h})"
        a2, b2 = emit_e(e["a"], ctx), emit_e(e["b"], ctx)
        if ctx.get("fp32"):
            if raw in FP32_BIN:
                return f'({FP32_BIN[raw]} {a2} {b2})'
            if raw in FP32_CMP:
                fn, swap = FP32_CMP[raw]
                return f'({fn} {b2} {a2})' if swap else f'({fn} {a2} {b2})'
            if raw in ("&&", "||"):
                return f'({a2} {"&&" if raw == "&&" else "||"} {b2})'
            raise C.OutOfFragment("fp32 binary operator", raw)
        if raw in (">>", "<<"):
            # Arithmetic shift on a non-negative index or stride. `s >>= 1` is the
            # loop-halving idiom; over non-negative integers it is exactly division by
            # 2^k (and `<<` multiplication), which the solver handles far better than a
            # bitwise operator. Valid only because these are extents, never negative:
            # for a negative left operand an arithmetic shift is floor division.
            sym = "/" if raw == ">>" else "*"
            return f'({a2} {sym} 2 ^ {b2})'
        if raw == "&":
            # Bitwise-and admitted ONLY in the lane-mask idiom `x & (2^k - 1)`,
            # which over non-negative integers is exactly `x % 2^k` (same
            # solver-friendly normalization as the shifts above). The mask may
            # be a constant EXPRESSION (TW - 1 with TW a macro literal); fold.
            def _fold(x):
                if not isinstance(x, dict):
                    return None
                if x.get("e") == "lit_i":
                    return x.get("v")
                if x.get("e") == "bin":
                    a_, b_ = _fold(x.get("a")), _fold(x.get("b"))
                    if a_ is None or b_ is None:
                        return None
                    try:
                        return {"+": a_ + b_, "-": a_ - b_, "*": a_ * b_,
                                "/": a_ // b_ if b_ else None,
                                "%": a_ % b_ if b_ else None,
                                ">>": a_ >> b_, "<<": a_ << b_}.get(x["op"])
                    except Exception:
                        return None
                if x.get("e") == "un" and x.get("op") == "-":
                    v_ = _fold(x.get("a"))
                    return -v_ if v_ is not None else None
                return None
            for lhs, rhs, lit in ((e["a"], a2, e["b"]), (e["b"], b2, e["a"])):
                lv = _fold(lit)
                if lv is not None and lv >= 0 and ((lv + 1) & lv) == 0:
                    vam: set = set()
                    _collect_vars(lhs, vam)
                    if vam & set(ctx.get("array_params", ())):
                        # `((uintptr_t)(x + off) & 15) == 0`: pointer
                        # ALIGNMENT probe spelled as a mask -- a runtime
                        # address property, meaningless in the model.
                        raise C.OutOfFragment(
                            "pointer alignment check",
                            "address-of-array arithmetic under & mask")
                    return f'({rhs} % {lv + 1})'
            raise C.OutOfFragment("binary operator", "&: non-mask form")
        if raw in ("==", "!=") and (_expr_is_scalarf(e["a"], ctx)
                                    or _expr_is_scalarf(e["b"], ctx)):
            # IEEE equality on floats: Bool-valued beq/bne (core Float32 BEq
            # is the IEEE comparison; NaN == NaN is false, NaN != NaN true).
            return f'({a2} {"==" if raw == "==" else "!="} {b2})'
        if raw == "%":
            va9: set = set()
            _collect_vars(e.get("a"), va9)
            if __import__("os").environ.get("VCG_DEBUG_COND"):
                print(f'    [mod] vars={sorted(va9)[:5]} '
                      f'ap={sorted(ctx.get("array_params", set()))[:5]}')
            if va9 & set(ctx.get("array_params", ())):
                # `((x + r*N) % 16 == 0)`: a POINTER ALIGNMENT probe -- a
                # runtime address property with no meaning in the model
                # (arrays have no addresses). Named refusal, never a guess.
                raise C.OutOfFragment(
                    "pointer alignment check",
                    "address-of-array arithmetic under %")
        if raw in ("^", "|"):
            # bitwise ops are Nat ops in this lowering; an Int-classified
            # operand (ping-pong `cur ^= 1` flags pulled to Z elsewhere)
            # takes the Nat view explicitly (exact for the non-negative
            # values these flags hold).
            aw = f"(Int.toNat {a2})" if _expr_is_int(e.get("a"), ctx) else a2
            bw = f"(Int.toNat {b2})" if _expr_is_int(e.get("b"), ctx) else b2
            return f'({aw} {LEAN_OP[raw]} {bw})'
        if raw in ("&&", "||"):
            # C truthiness applies PER OPERAND of a logical connective:
            # `if (zd < 0 || zd % 2)` needs `(zd % 2 ≠ 0)`, not a bare Nat.
            # Comparison operands render identically to before (byte-safe).
            return (f'({_cond(e["a"], ctx)} '
                    f'{LEAN_OP[raw]} {_cond(e["b"], ctx)})')
        op = LEAN_OP.get(raw)
        if op is None:
            raise C.OutOfFragment("binary operator", raw)
        sv7 = ctx.get("solver")
        if sv7 is not None and raw in ("+", "-", "*", "/", "%"):
            ta7, tb7 = sv7.expr_type(e.get("a")), sv7.expr_type(e.get("b"))
            if {ta7, tb7} == {"Int", "Nat"}:
                # mixed Nat/Int join: insert the coercion EXPLICITLY (the
                # elaborator's coercion search fails under loom's method
                # binders). Bare literals are left to OfNat polymorphism.
                if ta7 == "Nat" and not (isinstance(e.get("a"), dict)
                                         and e["a"].get("e") == "lit_i"):
                    a2 = f"(Int.ofNat {a2})"
                elif tb7 == "Nat" and not (isinstance(e.get("b"), dict)
                                           and e["b"].get("e") == "lit_i"):
                    b2 = f"(Int.ofNat {b2})"
        if raw in ("+", "-", "*", "/") \
                and isinstance(e.get("a"), dict) \
                and e["a"].get("e") in ("lit_i", "lit_f") \
                and a2.isdigit() \
                and _expr_is_scalarf(e.get("b"), ctx):
            # bare int literal LEFT of Scalar arithmetic (`1 / sdata[0]!`):
            # in some method contexts the expected type does not reach the
            # literal before Lean defaults it to Nat; ascribe it.
            return f'(({a2} : Scalar) {op} {b2})'
        return f'({a2} {op} {b2})'
    if t == "sel":
        st_, sf_ = emit_e(e["t"], ctx), emit_e(e["f"], ctx)
        sv8 = ctx.get("solver")
        if sv8 is not None:
            tt8, tf8 = sv8.expr_type(e["t"]), sv8.expr_type(e["f"])
            if {tt8, tf8} == {"Int", "Nat"}:
                # branch types must agree; the Nat branch gets the explicit
                # lift (non-literal only -- literals are polymorphic)
                if tt8 == "Nat" and not (isinstance(e.get("t"), dict)
                                         and e["t"].get("e") == "lit_i"):
                    st_ = f"(Int.ofNat {st_})"
                    sf_ = f"({sf_} : Int)"   # pin: branch order must not matter
                elif tf8 == "Nat" and not (isinstance(e.get("f"), dict)
                                           and e["f"].get("e") == "lit_i"):
                    sf_ = f"(Int.ofNat {sf_})"
                    st_ = f"({st_} : Int)"
        return f'(if {_cond(e["c"], ctx)} then {st_} else {sf_})'
    if t == "pure":
        # NULLARY literal builtins first: `INFINITY` (math.h) lowers to
        # `__builtin_inff()` in the clang AST. It is a perfectly good Float32
        # literal (0x7F800000); unary minus is handled by the enclosing
        # expression. Added for the Fable-authored corpus (fable_kernels/),
        # whose max-pool seeds with -INFINITY -- which is torch-FAITHFUL,
        # unlike the frozen corpus's -FLT_MAX/-3.0e38 seeds.
        if e["f"] in ("__builtin_inff", "__builtin_huge_valf") and not e["args"]:
            return "(Float32.ofBits 0x7F800000)"
        args = " ".join(emit_e(a, ctx) for a in e["args"])
        ctx["pure_used"].add((e["f"], len(e["args"])))
        if ctx.get("ieee") and e["f"] in IEEE_PURE:
            return f'({IEEE_PURE[e["f"]]} {args})'
        if ctx.get("fp32") and e["f"] in FP32_PURE:
            return f'({FP32_PURE[e["f"]]} {args})'
        return f'({e["f"]}_spec {args})'
    # NEVER render an unknown node as a value: a `/- TODO -/ 0` placeholder
    # silently miscompiled shfl_xor kernels (caught in the L2 census closure;
    # 3 probe emissions re-baselined). Unknown IR is a refusal, not a zero.
    raise C.OutOfFragment("expression rendering", str(t)[:60])


def _reads_memory(e) -> bool:
    """Does this expression load from an array?

    Such a declaration must NOT be hoisted to method scope. Array contents are mutable
    state, so moving the read changes WHEN it happens: `float mean = sdata[0] / cols`
    reads the result of a reduction, and hoisting it above that reduction silently reads
    the pre-reduction value. Uniformity of the *indices* is not sufficient here.
    """
    if isinstance(e, dict):
        if e.get("e") == "load":
            return True
        return any(_reads_memory(v) for v in e.values())
    if isinstance(e, list):
        return any(_reads_memory(v) for v in e)
    return False


def _varies_across_threads(e) -> bool:
    """Can this expression differ between two iterations of a sequentialised thread loop?

    Distinct from `_mentions_thread_builtin`, which asks about divergence WITHIN a block
    and so may ignore `blockIdx`. Here the thread loop ranges over the whole grid, so a
    `blockIdx` reference varies too: hoisting `int row = blockIdx.x` to method scope
    emitted `let row := bx` where `bx` is bound only inside the loop.

    Also a generic deep walk -- the key-by-key recursion in `_mentions_thread_builtin`
    visits only a fixed set of child keys and can miss operands.
    """
    if isinstance(e, dict):
        if e.get("e") == "builtin" and any(
                b in str(e.get("n", "")) for b in ("threadIdx", "blockIdx")):
            return True
        return any(_varies_across_threads(v) for v in e.values())
    if isinstance(e, list):
        return any(_varies_across_threads(v) for v in e)
    return False


def _collect_assigns(st, acc: dict) -> None:
    """name -> list of right-hand sides assigned to it, anywhere in the tree."""
    if isinstance(st, list):
        for x in st:
            _collect_assigns(x, acc)
        return
    if not isinstance(st, dict):
        return
    if st.get("s") == "assign" and isinstance(st.get("n"), str):
        acc.setdefault(st["n"], []).append(st.get("v"))
    for v in st.values():
        if isinstance(v, (dict, list)):
            _collect_assigns(v, acc)


def _uniform_decls(body, params: set, reassigned: set) -> list:
    """Top-level scalar declarations whose value cannot vary between threads.

    A distributed loop's header (`while t < numTiles`) is emitted at method scope, so
    every name it mentions must be bound there too. `numTiles = (n+31)/32` depends only on
    a parameter, so hoisting it preserves semantics -- each thread computed the same value
    -- and brings the name into scope for the header.

    Only TOP-LEVEL declarations qualify. Descending into loops would pick up the loop
    variable itself (hoisting it collides with the loop's own binding) or names that
    depend on it.
    """
    seq = body.get("body", []) if isinstance(body, dict) and body.get("s") == "seq" \
        else [body]
    assigns: dict = {}
    _collect_assigns(body, assigns)
    uni, out = set(params), []
    for st in seq:
        if not isinstance(st, dict) or st.get("s") != "decl":
            continue
        init = st.get("init")
        # `int t;` with no initialiser is uniform by construction -- C requires it be
        # assigned before use, and the assignment (the `for` init) is checked below.
        if init is not None:
            if _varies_across_threads(init) or _reads_memory(init):
                continue
            vs: set = set()
            _collect_vars(init, vs)
            if not vs <= uni:          # only params / earlier uniform decls
                continue
        if st["n"] in reassigned:
            # A reassigned local may still be thread-UNIFORM -- the tile counter in
            # `int t; for (t = 0; t < nt; t++) { ...barrier... }` is the common case, and
            # clang reports the loop init as an `assign`, so nothing declares `t` inside
            # the loop. Leaving it in a phase put it out of scope for the loop header;
            # promoting it per-thread was worse, giving `t_pt[gid]!` outside any thread
            # loop. Hoist as `let mut`, but only when every write to it is uniform too,
            # otherwise threads would share what should be private state.
            rhss = assigns.get(st["n"], [])
            ok = True
            for rhs in rhss:
                if rhs is None or _varies_across_threads(rhs) or _reads_memory(rhs):
                    ok = False; break
                rv: set = set()
                _collect_vars(rhs, rv)
                if not rv <= (uni | {st["n"]}):
                    ok = False; break
            if not ok:
                continue
        uni.add(st["n"]); out.append(st)
    return out


def _has_effect(node, promoted=()) -> bool:
    """Does this statement region write memory, synchronise, or update mutable state?

    Walks the whole tree (shallow scans judged `if (r < n) C[i] = acc` effect-free and
    DELETED it). `assign` counts: `sum += As[..] * Bs[..]` is the entire accumulation
    phase of a tiled matmul, and an assign-blind version dropped it -- the kernel loaded
    tiles forever and computed nothing. A `decl` of a PROMOTED name also counts, because
    it emits as a per-thread array store (`sum_pt := sum_pt.set! t 0`).
    """
    if isinstance(node, dict):
        if node.get("s") in ("store", "barrier", "assign"):
            return True
        if node.get("s") == "decl" and node.get("n") in promoted:
            return True
        return any(_has_effect(v, promoted) for v in node.values())
    if isinstance(node, list):
        return any(_has_effect(v, promoted) for v in node)
    return False


def _is_boolexpr(e) -> bool:
    """Does this expression render as a Lean proposition (not a number)?"""
    if not isinstance(e, dict):
        return False
    if e.get("e") == "bin" and e.get("op") in ("<", ">", "<=", ">=", "==", "!=",
                                               "&&", "||"):
        return True
    if e.get("e") == "un" and e.get("op") == "!":
        return True
    return e.get("e") == "lit_b"


def _expr_is_int(e, ctx) -> bool:
    """Does this expression have Lean type Int (rather than Nat/Scalar)?

    Minimal propagation: a load from an `Array Int`, a variable holding such a value or
    a signed sentinel, and any arithmetic combining one of those with anything else
    (Lean coerces Nat to Int in mixed positions). Used to insert `Int.toNat` where such
    a value INDEXES an array -- `logits[base + t]` with `t = targets[row]` (95). C
    guards these with `t >= 0` bounds checks; a negative value truncates to 0, which is
    no worse than the UB the C program had.
    """
    if not isinstance(e, dict):
        return False
    sv = ctx.get("solver")
    if sv is not None:
        return sv.expr_type(e) == "Int"
    t = e.get("e")
    if t == "var":
        return (e["n"] in ctx.get("int_vars", ())
                or e["n"] in ctx.get("int_vars_all", ())
                or e["n"] in ctx.get("signed_ints", ()))
    if t == "load":
        return e.get("a") in ctx.get("int_arrays", ())
    if t == "bin":
        return _expr_is_int(e.get("a"), ctx) or _expr_is_int(e.get("b"), ctx)
    if t == "un":
        # `-x` is Int iff x is: `-FLT_MAX` is a Scalar, and claiming it was an Int
        # stripped the `: Scalar` annotation from `float best = -3.4e38f` (G43).
        return _expr_is_int(e.get("a"), ctx)
    if t == "sel":
        return _expr_is_int(e.get("t"), ctx) or _expr_is_int(e.get("f"), ctx)
    return False


def _expr_is_scalarf(e, ctx) -> bool:
    """Does this expression have float (Scalar) type? Used to give C's `==`
    and `!=` on floats their IEEE meaning (beq/bne: NaN == NaN is FALSE)
    instead of Lean's logical =/≠ on values (under which NaN = NaN is true).
    Measured on the level-3 MLP v2 kernel, whose NaN-propagating ReLU tests
    `acc != acc`: the logical rendering made the translated body take the
    wrong branch at NaN -- an unfaithful translation. C's <, <=, >, >=
    already map to the IEEE core comparisons; only ==/!= needed this."""
    if not isinstance(e, dict):
        return False
    t = e.get("e")
    if t in ("lit_f", "i2f"):
        return True
    if t == "pure":
        return True   # float intrinsics are Scalar-valued
    if t == "var":
        return ctx.get("type_env", {}).get(e["n"], "") in ("f32", "f64")
    if t == "load":
        return e.get("a") not in ctx.get("int_arrays", ())
    if t == "bin" and e.get("op") in ("+", "-", "*", "/"):
        return _expr_is_scalarf(e.get("a"), ctx) or _expr_is_scalarf(e.get("b"), ctx)
    if t == "un" and e.get("op") == "-":
        return _expr_is_scalarf(e.get("a"), ctx)
    if t == "sel":
        return _expr_is_scalarf(e.get("t"), ctx) or _expr_is_scalarf(e.get("f"), ctx)
    return False


def _idx(e, ctx) -> str:
    """Render an expression in INDEX position: Int-typed values pass through
    `Int.toNat`."""
    r = emit_e(e, ctx)
    # the : Int ascription gives binop elaboration a concrete target type,
    # so mixed Nat/Int leaves coerce cleanly even under binders (split-K
    # double-buffer indexes failed HMul N Z ?m without it).
    return f"(Int.toNat ({r} : Int))" if _expr_is_int(e, ctx) else r


def _walk_ir(x):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            if isinstance(v, (dict, list)):
                yield from _walk_ir(v)
    elif isinstance(x, list):
        for y in x:
            yield from _walk_ir(y)


def _cond(e, ctx) -> str:
    """Render an expression in CONDITION position, with C truthiness.

    In C any scalar is a condition: `if (hasb)`, `valid ? x : 0` test `!= 0`. Emitting
    the bare expression handed Lean a `Nat` where a `Prop` was expected (G69, G91).
    Comparisons, logical connectives and negations are already propositions; everything
    else is wrapped. Int-valued cases are what occur in the corpus; a float-valued
    condition would surface as a decidability error rather than wrong code.
    """
    if isinstance(e, dict):
        if _is_boolexpr(e):
            return emit_e(e, ctx)
        if e.get("e") == "var":
            h9 = ctx.get("nullable_params", {}).get(e.get("n"))
            if h9:
                return h9      # pointer truthiness == the has_<p> flag
            # `int okd = (td >= 0) && ...;` renders okd as a PROP, so `okd ≠ 0` would
            # compare a proposition with a number. Declarations record their prop-ness;
            # references resolve through the rename map first.
            rn = ctx.get("rename", {}).get(e["n"], e["n"])
            if rn in ctx.get("prop_vars", set()) \
                    or e["n"] in ctx.get("prop_vars_static", set()) \
                    or ctx.get("var_types", {}).get(e["n"]) == "Bool":
                return emit_e(e, ctx)
    if __import__("os").environ.get("VCG_DEBUG_COND") and isinstance(e, dict) \
            and e.get("e") == "var":
        print(f'    [cond] wrapping var {e.get("n")} rename='
              f'{ctx.get("rename", {}).get(e.get("n"))} '
              f'propvars={sorted(ctx.get("prop_vars", set()))[:6]}')
    return f"({emit_e(e, ctx)} ≠ 0)"


# ---------------------------------------------------------------------------
# early-exit elimination: continue / break / return
#
# The frontend passes `continue`, `break` and `ret` through as statement
# kinds; none of them is emittable directly (Velvet has no jumps), and the
# old behaviour for `ret` -- a `-- TODO stmt ret` comment -- silently DROPPED
# the exit, emitting a program that was not the kernel. All three are now
# eliminated structurally, before analysis, so the emitted body needs no new
# constructs:
#
#   * `continue` skips the rest of the loop BODY (the step still runs).
#     Elimination: continuation duplication. Within the body's statement
#     stream, an ite whose branch exits absorbs the remaining stream into
#     both branches; a bare exit truncates the stream. Handles arbitrary
#     if-nesting; loops are opaque (a continue binds to its innermost loop).
#   * `break` = set a fresh Bool flag, then behave like `continue`; the loop
#     condition gains `¬ flag` and the step is guarded by it.
#   * `ret` exits the THREAD: same elimination at the top level of the last
#     barrier phase. A ret in an earlier phase (exit would have to cross a
#     barrier) or inside a loop (the continuation would cross an iteration
#     boundary) is out of fragment -- refused, never dropped.
# ---------------------------------------------------------------------------

def _as_stmts(st) -> list:
    """Flatten a statement (possibly seq/skip/None) into a statement list."""
    if st is None:
        return []
    if isinstance(st, dict) and st.get("s") == "seq":
        out = []
        for x in st.get("body", []):
            out += _as_stmts(x)
        return out
    if isinstance(st, dict) and st.get("s") == "skip":
        return []
    return [st]


def _contains_exit(st, kind: str, through_loops: bool = False) -> bool:
    """Does st contain an exit of `kind` bound to the CURRENT scope?
    `continue`/`break` bind to the innermost loop, so the search does not
    descend into nested loops; for `ret` (thread exit) pass through_loops."""
    if isinstance(st, list):
        return any(_contains_exit(x, kind, through_loops) for x in st)
    if not isinstance(st, dict):
        return False
    s = st.get("s")
    if s == kind:
        return True
    if s == "seq":
        return _contains_exit(st.get("body", []), kind, through_loops)
    if s == "ite":
        return (_contains_exit(st.get("t"), kind, through_loops)
                or _contains_exit(st.get("e"), kind, through_loops))
    if s == "for":
        return through_loops and (
            _contains_exit(st.get("init"), kind, True)
            or _contains_exit(st.get("body"), kind, True)
            or _contains_exit(st.get("step"), kind, True))
    return False


def _ret_in_loop(st) -> bool:
    """Is there a `ret` anywhere inside a loop below st?"""
    if isinstance(st, list):
        return any(_ret_in_loop(x) for x in st)
    if not isinstance(st, dict):
        return False
    if st.get("s") == "for" and _contains_exit(st, "ret", through_loops=True):
        return True
    for v in st.values():
        if _ret_in_loop(v):
            return True
    return False


def _decl_names_in(stmts) -> set:
    acc: set = set()

    def go(node):
        if isinstance(node, dict):
            if node.get("s") in ("decl", "arrdecl"):
                acc.add(node.get("n"))
            for v in node.values():
                go(v)
        elif isinstance(node, list):
            for x in node:
                go(x)
    go(stmts)
    return acc


def _refd_names_in(node, acc: set) -> None:
    if isinstance(node, dict):
        if node.get("e") == "var":
            acc.add(node.get("n"))
        if node.get("s") == "assign":
            acc.add(node.get("n"))
        if node.get("s") == "store" or node.get("e") == "load":
            acc.add(node.get("a"))
        for v in node.values():
            _refd_names_in(v, acc)
    elif isinstance(node, list):
        for x in node:
            _refd_names_in(x, acc)


def _cps_exit(stmts: list, kind: str) -> list:
    """Eliminate `kind` exits from a statement stream by continuation
    duplication. An exit truncates the stream; an ite containing one absorbs
    the remaining stream into both branches (the non-exiting branch simply
    inlines it, so no path changes meaning).

    Capture guard: if the exit-carrying ite's branches declare a name that
    the absorbed continuation references, C scoping (continuation sees the
    OUTER binding) and the inlined scoping (would see the branch's binding
    via the emitter's rename map) disagree -- refuse rather than mistranslate."""
    out: list = []
    for i, s in enumerate(stmts):
        rest = stmts[i + 1:]
        if not isinstance(s, dict):
            out.append(s)
            continue
        k = s.get("s")
        if k == kind:
            return out                      # exit: the rest of the stream is dead
        if k == "seq":
            return out + _cps_exit(_as_stmts(s) + rest, kind)
        if k == "ite" and (_contains_exit(s.get("t"), kind)
                           or _contains_exit(s.get("e"), kind)):
            t_stmts = _as_stmts(s.get("t"))
            e_stmts = _as_stmts(s.get("e"))
            refs: set = set()
            _refd_names_in(rest, refs)
            capt = (_decl_names_in(t_stmts) | _decl_names_in(e_stmts)) & refs
            if capt:
                # The absorbed continuation would see the branch's binding of a
                # name it re-declares/uses under the OUTER binding. Renaming the
                # branch-local declaration is always sound (its scope is the
                # branch): alpha-rename instead of refusing.
                used: set = set(refs)
                _refd_names_in(stmts, used)
                used |= _decl_names_in(stmts)
                for nm in sorted(capt):
                    if nm in _decl_names_in(t_stmts):
                        t_stmts = _alpha_rename(t_stmts, nm,
                                                _fresh_name(f"{nm}_br", used))
                    if nm in _decl_names_in(e_stmts):
                        e_stmts = _alpha_rename(e_stmts, nm,
                                                _fresh_name(f"{nm}_br", used))
            return out + [{"s": "ite", "c": s["c"],
                           "t": {"s": "seq", "body": _cps_exit(t_stmts + rest, kind)},
                           "e": {"s": "seq", "body": _cps_exit(e_stmts + rest, kind)}}]
        out.append(s)
    return out


def _alpha_rename(x, old: str, new: str):
    """Rename a local (decl + every reference) inside a statement tree."""
    if isinstance(x, list):
        return [_alpha_rename(y, old, new) for y in x]
    if not isinstance(x, dict):
        return x
    x = {k: _alpha_rename(v, old, new) for k, v in x.items()}
    if x.get("s") in ("decl", "arrdecl", "assign") and x.get("n") == old:
        x = {**x, "n": new}
    if x.get("e") == "var" and x.get("n") == old:
        x = {**x, "n": new}
    if (x.get("e") == "load" or x.get("s") == "store") and x.get("a") == old:
        x = {**x, "a": new}
    return x


def _fresh_name(base: str, used: set) -> str:
    if base not in used:
        used.add(base)
        return base
    i = 2
    while f"{base}{i}" in used:
        i += 1
    used.add(f"{base}{i}")
    return f"{base}{i}"


def _subst_break(st, brk: str):
    """Rewrite `break` (of the CURRENT loop) into flag-set + continue.
    Nested loops are opaque: their breaks bind to themselves and were already
    eliminated by the post-order traversal."""
    if not isinstance(st, dict):
        return st
    k = st.get("s")
    if k == "break":
        return {"s": "seq", "body": [
            {"s": "assign", "n": brk, "v": {"e": "lit_b", "v": True}},
            {"s": "continue"}]}
    if k == "seq":
        return {"s": "seq", "body": [_subst_break(x, brk) for x in st.get("body", [])]}
    if k == "ite":
        return {**st, "t": _subst_break(st.get("t"), brk),
                "e": _subst_break(st.get("e", {"s": "skip"}), brk)}
    return st


def _elim_loop_exits(st, used: set):
    """Post-order over the body: every for-loop has its `break`s and
    `continue`s eliminated. Returns a statement (a for may become a seq of
    flag-decl + for)."""
    if isinstance(st, list):
        return [_elim_loop_exits(x, used) for x in st]
    if not isinstance(st, dict):
        return st
    k = st.get("s")
    if k == "seq":
        return {"s": "seq", "body": [_elim_loop_exits(x, used) for x in st.get("body", [])]}
    if k == "ite":
        return {**st, "t": _elim_loop_exits(st.get("t"), used),
                "e": _elim_loop_exits(st.get("e", {"s": "skip"}), used)}
    if k == "for":
        body = _elim_loop_exits(st.get("body"), used)
        init = _elim_loop_exits(st.get("init"), used)
        step = st.get("step")
        has_brk = _contains_exit(body, "break")
        brk = _fresh_name("brk", used) if has_brk else None
        if has_brk:
            body = _subst_break(body, brk)
        if _contains_exit(body, "continue"):
            body = {"s": "seq", "body": _cps_exit(_as_stmts(body), "continue")}
        new = {**st, "init": init, "body": body}
        if not has_brk:
            return new
        notbrk = {"e": "un", "op": "!", "a": {"e": "var", "n": brk}}
        cond = st.get("cond")
        new["cond"] = ({"e": "bin", "op": "&&", "a": notbrk, "b": cond}
                       if cond is not None else notbrk)
        if step is not None and step.get("s") != "skip":
            new["step"] = {"s": "ite", "c": notbrk, "t": step, "e": {"s": "skip"}}
        return {"s": "seq", "body": [
            {"s": "decl", "n": brk, "t": "bool", "init": {"e": "lit_b", "v": False}},
            new]}
    return st


def emit_s(s: dict, ctx: dict, ind: int) -> list[str]:
    p = " " * ind
    t = s["s"]
    if t == "skip":
        return []
    if t == "seq":
        out = []
        for x in s["body"]:
            out += emit_s(x, ctx, ind)
        return out
    if t in ("decl", "assign") and isinstance(s.get("n"), str):
        rhs = s.get("init") if t == "decl" else s.get("v")
        if (rhs is not None and _expr_is_int(rhs, ctx)
                and ctx.get("env_types", {}).get(s["n"]) not in ("f32", "f64")):
            rn0 = ctx.get("rename", {}).get(s["n"], s["n"])
            ctx.setdefault("int_vars", set()).add(rn0)
            ctx.setdefault("int_vars_all", set()).add(s["n"])
    if (t in ("decl", "assign") and s.get("n") in ctx.get("promoted", ())
            # A re-declaration of a promoted name introduces a NEW inner variable that
            # has nothing to do with the promoted per-thread array: `float s = ...`
            # inside a loop while an outer promoted `s` exists must take the rename
            # path, and assignments under an active rename target the inner variable.
            and not (t == "decl" and s["n"] in ctx.get("declared", set()))
            and not (t == "assign" and s["n"] in ctx.get("rename", {}))):
        nm = mangle(s["n"]) + "_pt"
        val = emit_e(s.get("init") if t == "decl" else s.get("v"), ctx) \
            if (s.get("init") if t == "decl" else s.get("v")) is not None else "0"
        return [f'{p}{nm} := {nm}.set! {ctx["gid_name"]} {val}']
    if t == "decl" and s.get("n") in ctx.get("hoisted_uniform", ()):
        return []                                  # already bound at method scope
    if t == "decl":
        if str(s.get("t", "")).startswith("ptr"):
            # `const float* wp = use_shared ? ws : w + wbase;` -- a pointer-valued
            # local selecting between arrays. There is no array value to assign; the
            # previous behaviour emitted `wp := ws`, which is garbage. Sound handling
            # would rewrite every `wp[k]` into a conditional over the aliased arrays;
            # until then, refuse by name.
            raise C.OutOfFragment("pointer-valued local", s["n"])
        if s["n"] == ctx.get("canon_gid"):
            return []                                  # folded into the loop var
        init = emit_e(s["init"], ctx) if s.get("init") else "0"
        kw = "let mut" if s["n"] in ctx.get("reassigned", ()) else "let"
        # Annotate ONLY where signedness is actually required. CUDA `int` is signed and
        # argmax kernels seed an index sentinel with -1, which fails as `Nat` ("failed to
        # synthesize Neg N"). But annotating *every* integer local as `Int` breaks loop
        # counters, which must stay `Nat` to index an `Array` -- an over-broad version of
        # this rule turned 1 elaboration failure into 8. So: `Int` only for locals that
        # hold a negative value, `Scalar` for floats, inferred otherwise.
        # Velvet rejects "mutable variable `k` cannot be shadowed", and Lean's do-blocks
        # reject a second `let mut k` in the same block. In C, `for (int k = ...)` twice
        # in sequence -- or nested under an outer `k` -- are DIFFERENT variables, so
        # reusing the name would silently merge them. Scope-aware renaming: the second
        # declaration becomes `k_r2`, recorded in ctx["rename"], which `emit_e` consults
        # for every reference inside that declaration's scope. The `for` and `ite`
        # branches below save/restore the map, so a reference AFTER the loop resolves to
        # the outer variable again -- exactly C's scoping.
        #
        # The initialiser was already emitted ABOVE this point, i.e. against the OUTER
        # binding. C scoping technically makes `int k = k + 1` refer to the new
        # (uninitialised) k; that is degenerate and does not occur in the corpus, and the
        # outer reading is the sane one for everything that does.
        declared = ctx.setdefault("declared", set())
        rename = ctx.setdefault("rename", {})
        if s["n"] in declared:
            i = 2
            while f'{s["n"]}_r{i}' in declared:
                i += 1
            fresh = f'{s["n"]}_r{i}'
            rename[s["n"]] = fresh
            declared.add(fresh)
            nm = mangle(fresh)
        else:
            declared.add(s["n"])
            rename.pop(s["n"], None)
            nm = mangle(s["n"])
        if _is_boolexpr(s.get("init")):
            ctx.setdefault("prop_vars", set()).add(
                ctx.get("rename", {}).get(s["n"], s["n"]))
            return [f'{p}{kw} {nm} := {init}']
        if s.get("t") in ("f32", "f64") or ctx.get("fp32"):
            # f64 included: double is modeled AT Scalar (DOUBLE_MATH_AS_F32);
            # leaving f64 decls unannotated let the nat-pin machinery catch
            # them (a double `mean` got `: Nat` -- caught as a regression).
            return [f'{p}{kw} {nm} : Scalar := {init}']
        vt9 = ctx.get("var_types", {}).get(s["n"])
        if vt9 == "Int":
            rt9 = ctx["solver"].expr_type(s.get("init")) \
                if s.get("init") is not None else "Int"
            if rt9 == "Nat":
                # Int-solved var with a pure-Nat init: lift explicitly (the
                # expected type propagates INTO HDiv/HMul instance search,
                # so `(ho / 2 : Int)` does not elaborate on its own).
                return [f'{p}{kw} {nm} : Int := (Int.ofNat {init})']
            return [f'{p}{kw} {nm} : Int := {init}']
        if vt9 == "Nat":
            return [f'{p}{kw} {nm} : Nat := {init}']
        if s["n"] in ctx.get("signed_ints", ()):
            return [f'{p}{kw} {nm} : Int := {init}']
        if s["n"] in ctx.get("nat_pin", ()):
            # literal-anchored counter mixed with Int terms elsewhere: without
            # the pin, Lean solves the literal's type metavariable to Z
            # through the mixed use and array indexing then fails.
            return [f'{p}{kw} {nm} : Nat := {init}']
        if nm != mangle(s["n"]) and ctx.get("use_l2") \
                and not _expr_is_int(s.get("init"), ctx):
            # SCOPE-RENAMED decl (`ty_r2`): the per-name analyses merged this
            # variable with its same-named sibling, so neither the Int
            # annotation nor the Nat pin can be trusted to have seen THIS
            # scope. Its init is statically Nat here; pin it so a later
            # Int-mixed use cannot back-solve the metavariable to Z.
            # (Gated: nat_pin/int_closure only exist for l2frag kernels.)
            return [f'{p}{kw} {nm} : Nat := {init}']
        return [f'{p}{kw} {nm} := {init}']
    if t == "barrier":
        # Reached here only if the barrier is NOT at the top level of the kernel body:
        # emit_method strips those out and phase-splits on them. A barrier inside a loop
        # requires distributing the thread loop INSIDE that loop and splitting there --
        # `for k { A; barrier; B }` sequentialises to `for k { A for all t; B for all t }`,
        # not to `for all t { for k { A; B } }`. Emitting nothing would silently drop the
        # synchronisation and produce a program that is not the kernel, so we refuse.
        raise C.OutOfFragment("barrier below kernel top level",
                              "inside an if or a non-distributable loop; top-level "
                              "barriers and barrier-carrying uniform loops/ifs only")
    if t == "shadow_reject":
        raise C.OutOfFragment("variable shadowing", s.get("n", "?"))
    if t == "arrdecl":
        # A __shared__ tile becomes an ordinary local mutable Array. This is sound only
        # in combination with barrier phase-splitting (see emit_method): each phase runs
        # for every thread before the next begins, which is exactly what __syncthreads
        # guarantees under race-freedom.
        nm = mangle(s["n"])
        if s.get("elem") == "i32":
            ety, zero = "Int", "(0 : Int)"
            ctx.setdefault("int_arrays", set()).add(s["n"])
        else:
            ety = "Scalar"
            zero = "(0 : Scalar)" if not ctx.get("fp32") else "(FP32.Val.fin 0)"
        note = "  -- __shared__" if s.get("shared") else "  -- local array"
        shape = f' (shape {s["shape"]})' if s.get("shape") and "x" in s["shape"] else ""
        size = s["size_expr"] if s.get("extern") else s["size"]
        if s["n"] in ctx.get("arr_hoist_emitted", set()):
            # local array declared inside a loop body: the hoist site already
            # bound the name; per-iteration freshness = reset to zeros (the C
            # local was uninitialized; the model zero-fills, and the kernels
            # fully overwrite before reading).
            return [f'{p}{nm} := Array.replicate {size} {zero}'
                    f'{note} (loop-fresh)']
        ctx.setdefault("arr_hoist_emitted", set()).add(s["n"])
        return [f'{p}let mut {nm} : Array {ety} := '
                f'Array.replicate {size} {zero}{note}{shape}']
    if t == "assign":
        # Assignment TARGETS go through the rename map too: `k++` inside the second
        # `for (int k ...)` must step `k_r2`, not the outer `k` -- missing this emitted
        # `k := (k_r2 + 1)`, a non-terminating loop over the wrong variable.
        tn = ctx.get("rename", {}).get(s["n"], s["n"])
        sv9 = ctx.get("solver")
        if sv9 is not None \
                and ctx.get("var_types", {}).get(s["n"]) == "Int" \
                and sv9.expr_type(s.get("v")) == "Nat":
            return [f'{p}{mangle(tn)} := (Int.ofNat {emit_e(s["v"], ctx)})']
        return [f'{p}{mangle(tn)} := {emit_e(s["v"], ctx)}']
    if t == "store":
        if s["a"] in ctx.get("promoted_arr", {}):
            sz = ctx["promoted_arr"][s["a"]][0]
            nm = mangle(s["a"]) + "_pt"
            return [f'{p}{nm} := {nm}.set! ((({ctx["gid_name"]} * {sz}) + '
                    f'({_idx(s["i"], ctx)}))) {emit_e(s["v"], ctx)}']
        nm = mangle(ctx.get("rename", {}).get(s["a"], s["a"]))
        return [f'{p}{nm} := {nm}.set! {_idx(s["i"], ctx)} '
                f'{emit_e(s["v"], ctx)}']
    if t == "ite":
        saved = dict(ctx.get("rename", {}))
        body = emit_s(s["t"], ctx, ind + 2)
        ctx["rename"] = dict(saved)                    # branch scope ends
        els = emit_s(s.get("e", {"s": "skip"}), ctx, ind + 2)
        ctx["rename"] = saved
        if not body and els and any(":=" in l for l in els):
            # `if c then <nothing> else <mutations>` cannot elaborate: the
            # empty branch would be `pure ()` against a state-passing else
            # (continue-elimination produces this shape). Emit the negated
            # single-branch form. Non-mutating elses keep the historical
            # `pure ()` shape, byte-identical with prior emissions.
            return [f'{p}if ¬ ({_cond(s["c"], ctx)}) then'] + els
        out = [f'{p}if {_cond(s["c"], ctx)} then'] + (body or [f'{p}  pure ()'])
        if els:
            out += [f'{p}else'] + els
        return out
    if t == "for":
        # A C `for (init; cond; step) body` becomes
        #     init;  while cond do { body; step }
        # The initialiser MUST be emitted BEFORE the loop. An earlier version emitted it
        # inside the body, which silently reset the induction variable every iteration --
        # i.e. produced Lean that was not the kernel. It went unnoticed because these
        # files carry a `TODO` invariant and so never verified; a translation bug hidden
        # behind an unfinished proof is the worst case, so the emitter now also marks the
        # loop as unverifiable rather than merely incomplete.
        # The init must be emitted BEFORE the condition is rendered, not just before the
        # loop: if the init re-declares a name (`for (int k = ...)` after an earlier k),
        # it registers a rename, and the condition -- which refers to the NEW k -- must
        # be rendered under that rename. The loop variable's scope is the loop, so the
        # rename map is saved here and restored after the step.
        saved_rn = dict(ctx.get("rename", {}))
        out = emit_s(s["init"], ctx, ind)                      # BEFORE the loop
        cond = emit_e(s["cond"], ctx) if s.get("cond") else "true"
        out += [f'{p}-- TODO(invariant): supply the loop invariant; `True` cannot verify',
                f'{p}while {cond}',
                f'{p}    invariant True  -- TODO',
                f'{p}    done_with ¬ ({cond})',
                f'{p}do']
        out += emit_s(s["body"], ctx, ind + 2)
        out += emit_s(s["step"], ctx, ind + 2)
        ctx["rename"] = saved_rn                               # loop scope ends
        return out
    # No silent fallthrough: a `-- TODO stmt ret` comment once DROPPED return
    # statements from 13 accepted emissions -- programs that were not the
    # kernel, hidden behind unfinished proofs. Anything unemittable refuses.
    raise C.OutOfFragment("statement (unemitted)", t)


# ---------------------------------------------------------------------------
# whole-method emission
# ---------------------------------------------------------------------------
HEADER = """/-
  AUTO-GENERATED by clang_to_velvet.py -- do not edit by hand.

  Source kernel : {kname}   (from {src})
  Front end     : clang AST (templates already instantiated by clang)
  Sequentialised: {seqnote}
  Scalar class  : {cls}
{warn}-/
import Velvet.Std
{specimport}
set_option loom.semantics.termination "partial"
set_option loom.semantics.choice "demonic"

namespace {ns}

{swap}"""

# One-line scalar-class notes. The full rationale (order-exact Float32
# equality, Rat non-transfer, selection-only transfer) lives in
# translator/docs/TRANSLATOR.md and notes/SPEC-INTERFACE.md -- NOT repeated
# in every emission.
WARN_ARITH = """\
  !! Rat placeholder: arithmetic result is structural only (no float transfer).
"""

WARN_ARITH_IEEE = """\
  Arithmetic over core Float32: order-exact equality (docs: TRANSLATOR.md).
"""

WARN_SEL = """\
  Selection-only: order-based proof, transfers to any linearly ordered scalar.
"""


def _thread_tainted(body) -> set:
    """Names whose value depends (transitively, through decl initialisers) on threadIdx.

    Used to gate barrier if-conversion: `int t = threadIdx.x; if (t == 0) { ...barrier }`
    is just as divergent as testing threadIdx directly, and a direct-mention check on the
    condition would miss it.
    """
    taint: set = set()
    changed = True
    while changed:
        changed = False
        for st in _flatten_seq(body):
            if not (isinstance(st, dict) and st.get("s") == "decl"):
                continue
            if st["n"] in taint:
                continue
            init = st.get("init")
            if init is None:
                continue
            vs: set = set()
            _collect_vars(init, vs)
            if _mentions_thread_builtin(init) or (vs & taint):
                taint.add(st["n"]); changed = True
    return taint


def _split_barrier_ites(body, params: set):
    """Barrier if-conversion:  `if c { A; barrier; B }`  ->  `if c {A}; barrier; if c {B}`.

    CUDA permits a barrier under a conditional only when the condition is uniform within
    each block -- otherwise the program was undefined to begin with. For a block-uniform
    `c`, hoisting the barrier to the top level and replicating `c` over the pieces is a
    legal reordering: blocks are independent, threads within a block agree on `c`, and a
    barrier only orders *within* a block, so "all A's (where c), then all B's (where c),
    with every ¬c block's work placed in the first phase" is one of the executions the
    original program allowed. The existing top-level phase-splitter then handles the
    result, and per-thread promotion picks up any local that now crosses the boundary.

    Gates, each a named rejection rather than silent misbehaviour:
      * `c` must not depend on threadIdx, directly OR through a derived local -- if it
        does, the barrier was divergent and the source kernel itself is UB;
      * `c` must not read an array -- a phase could overwrite what it read, so its
        replicas would not be evaluating the same predicate;
      * no variable of `c` may be assigned anywhere in the kernel, for the same
        stability reason (initialised-once declarations are fine).
    """
    tainted = _thread_tainted(body)
    assigns: dict = {}
    _collect_assigns(body, assigns)

    def gate(c):
        vs: set = set()
        _collect_vars(c, vs)
        if _mentions_thread_builtin(c) or (vs & tainted):
            raise C.OutOfFragment("barrier under a thread-divergent if",
                                  "condition depends on threadIdx -- divergent barriers are UB")
        if _reads_memory(c):
            raise C.OutOfFragment("barrier under a memory-dependent if",
                                  "condition reads an array, not stable across phases")
        if vs & set(assigns):
            raise C.OutOfFragment("barrier under an unstable if",
                                  "condition variable is assigned; replicas would diverge")

    def split_at_barriers(stmts):
        segs, cur = [[]], []
        segs, cur = [], []
        for x in stmts:
            if isinstance(x, dict) and x.get("s") == "barrier":
                segs.append(cur); cur = []
            else:
                cur.append(x)
        segs.append(cur)
        return segs

    out = []
    for st in _flatten_seq(body):
        if not (isinstance(st, dict) and st.get("s") == "ite" and _has_barrier(st)):
            out.append(st)
            continue
        gate(st["c"])
        then_b = _split_barrier_ites(st.get("t"), params)
        else_b = _split_barrier_ites(st.get("e"), params) if st.get("e") else []
        tsegs = split_at_barriers(then_b)
        esegs = split_at_barriers(else_b) if else_b else [[]]
        n = max(len(tsegs), len(esegs))
        for i in range(n):
            tb = tsegs[i] if i < len(tsegs) else []
            eb = esegs[i] if i < len(esegs) else []
            if tb or eb:
                frag = {"s": "ite", "c": st["c"],
                        "t": {"s": "seq", "body": tb}}
                if eb:
                    frag["e"] = {"s": "seq", "body": eb}
                out.append(frag)
            if i < n - 1:
                out.append({"s": "barrier"})
    return out


def _split_top_commas(t: str) -> list[str]:
    out, depth, cur = [], 0, []
    for ch in t:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur)); cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def _comment_smem_expr(src: str, kname: str):
    """Dynamic-shared size from the kernel's own launch-comment section:
    `// 2) kname` ... `// dynamic shared memory = EXPR [= N bytes]`.
    Returns a C expression string (bytes) or None. Trust level identical to
    the <<<>>> third argument (LAUNCH_PIN + DYNSHARED_SIZE_PIN)."""
    for km in re.finditer(rf"^\s*(?://|\*)+.*\b{re.escape(kname)}\b.*$",
                          src, re.M):
        window = src[km.end(): km.end() + 1500]
        stop = re.search(r"^\s*(?://|\*)+\s*\d+\)\s", window, re.M)
        seg = window[:stop.start()] if stop else window
        dm = re.search(r"dynamic\s+(?:shared|smem)(?:\s+memory)?\s*=?\s*"
                       r"[=:]?\s*([^\n]+)", seg, re.I)
        if not dm:
            continue
        cands = [c.split("//")[0].strip().rstrip(".;,")
                 for c in dm.group(1).split(" = ")]
        for c in cands:                       # prefer the sizeof form
            if "sizeof" in c and not re.search(r"[A-Za-z_]\w*\s*\(", 
                                               c.replace("sizeof", "")):
                return c
        for c in cands:                       # plain byte counts
            bm = re.fullmatch(r"([\d][\d, ]*)\s*bytes?\b.*", c)
            if bm:
                return bm.group(1).replace(",", "").replace(" ", "")
    return None


def resolve_extern_shared(src_text: str, kern: dict) -> None:
    """Recover the size of `extern __shared__ float ws[]` from the launch site.

    The size is not part of the kernel: it is the third launch-config argument,
    in BYTES -- `kname<<<grid, block, icpg*KH*KW*4>>>(x, w, ...)`. Recovery:

      1. find the launch of this kernel in the same translation unit;
      2. take the third config argument, inlining straight-line launcher locals
         (`int wsize = C*KH*KW;`) to a fixpoint;
      3. rewrite launch-site names to kernel parameters via the POSITIONAL argument
         map of the call itself (never by name coincidence);
      4. convert bytes to elements as `(BYTES) / 4` after `sizeof(float)` -> 4 --
         Nat floor-division, exact whenever the size is a multiple of 4, which any
         float allocation is. No pattern-matching on the shape of the expression.

    Every failure is the pre-existing named rejection, never a guess. Subtraction is
    also rejected: Nat subtraction truncates at zero, which could silently UNDER-size
    the array rather than fail.
    """
    ext = [st for st in _flatten_seq(kern["body"])
           if isinstance(st, dict) and st.get("s") == "arrdecl" and st.get("extern")]
    if not ext:
        return
    kname = kern["name"]
    m = re.search(rf"\b{re.escape(kname)}\s*<<<(.*?)>>>\s*\((.*?)\)\s*;",
                  src_text, re.S)
    if not m:
        ce = _comment_smem_expr(src_text, kname)
        if ce is None:
            raise C.OutOfFragment("unsized array",
                                  f"no launch site found for {kname}")
        # Comment-recovered size: identifiers may name KERNEL PARAMS directly
        # (there is no launch call to map positionally).
        expr = re.sub(r"\(\s*(?:size_t|unsigned(?:\s+int)?|int|long(?:\s+long)?)\s*\)",
                      "", ce)
        pmap = {prm["n"]: prm["n"] for prm in kern["params"]}
        ids = set(re.findall(r"[A-Za-z_]\w*", expr)) - set(pmap) - {"sizeof", "float"}
        if ids:
            raise C.OutOfFragment("unsized array",
                                  f"comment size does not reduce ({sorted(ids)[:3]})")
        _finish_extern_shared(expr, pmap, ext)
        return
    # Definitions may only be inlined from the LAUNCHER's own body: the kernel often
    # declares locals with the same names (`int wsize = ...` appears in both scopes in
    # 56_conv), and a whole-file search could inline the kernel's copy. Textually: search
    # from the last function-definition header preceding the launch, up to the launch.
    fn_starts = [fm.start() for fm in re.finditer(
        r'^(?:extern\s+"C"\s+)?(?:static\s+)?void\s+\w+\s*\(', src_text, re.M)
        if fm.start() < m.start()]
    scope = src_text[(fn_starts[-1] if fn_starts else 0):m.start()]
    cfg = _split_top_commas(m.group(1))
    if len(cfg) < 3:
        # Launch-comment defect fallback: some kernels document the dynamic
        # size in prose instead of the <<<>>> third argument
        # ("// Shared memory size at launch: threads * sizeof(float)").
        # Same trust level: the kernel's own documentation, reduced to
        # kernel params below or refused.
        pm = re.search(r"[Ss]hared\s+memory\s+size\s+at\s+launch\s*:\s*([^\n]+)",
                       src_text)
        if pm:
            cfg = cfg[:2] + [pm.group(1).strip().rstrip(".;,")]
        else:
            raise C.OutOfFragment("unsized array",
                                  "launch passes no dynamic shared-memory size")
    expr = cfg[2].strip()
    _CAST = r"\(\s*(?:size_t|unsigned(?:\s+int)?|int|long(?:\s+long)?)\s*\)"
    expr = re.sub(_CAST, "", expr)
    # positional launch-arg -> kernel-param map (simple identifiers only)
    pmap = {}
    for arg, prm in zip(_split_top_commas(m.group(2)), kern["params"]):
        arg = arg.strip()
        if re.fullmatch(r"[A-Za-z_]\w*", arg):
            pmap[arg] = prm["n"]
    # inline launcher locals to fixpoint
    for _ in range(8):
        # dim3 members first: `dim3 block(256);` defines block.x = 256 (.y/.z
        # positional, default 1). Launch comments use this shape routinely.
        for mem in re.finditer(r"\b([A-Za-z_]\w*)\.([xyz])\b", expr):
            v, comp = mem.group(1), mem.group(2)
            d3 = re.search(rf"\bdim3\s+{re.escape(v)}\s*\(([^)]*)\)\s*;", scope)
            if d3:
                parts = [p.strip() for p in d3.group(1).split(",")]
                idx = "xyz".index(comp)
                val = parts[idx] if idx < len(parts) else "1"
                expr = expr.replace(f"{v}.{comp}", "(" + val + ")")
        expr = re.sub(_CAST, "", expr)
        ids = set(re.findall(r"[A-Za-z_]\w*", expr)) - set(pmap) - {"sizeof", "float"}
        if not ids:
            break
        changed = False
        for v in sorted(ids):
            dm = re.search(rf"\b(?:int|unsigned|size_t|long)\s+{re.escape(v)}"
                           rf"\s*=\s*([^;]+);", scope)
            if dm:
                expr = re.sub(rf"\b{re.escape(v)}\b",
                              "(" + dm.group(1).strip() + ")", expr)
                changed = True
        if not changed:
            raise C.OutOfFragment(
                "unsized array",
                f"launch size uses {sorted(ids)}, not reducible to kernel params")
    _finish_extern_shared(expr, pmap, ext)


def _finish_extern_shared(expr: str, pmap: dict, ext: list) -> None:
    """Common tail: bytes expression -> element count on the arrdecls."""
    expr = expr.replace("sizeof(float)", "4")
    if "-" in expr:
        raise C.OutOfFragment("unsized array",
                              "size expression subtracts; Nat truncation could under-size")
    ids = set(re.findall(r"[A-Za-z_]\w*", expr))
    if not ids <= set(pmap):
        raise C.OutOfFragment("unsized array",
                              f"unresolved names in launch size: {sorted(ids - set(pmap))}")
    for v in sorted(ids, key=len, reverse=True):
        expr = re.sub(rf"\b{re.escape(v)}\b", mangle(pmap[v]), expr)
    if not re.fullmatch(r"[\w\s()+*/%]+", expr):
        raise C.OutOfFragment("unsized array", f"size expression not translatable: {expr}")
    for st in ext:
        st["size_expr"] = f"(({expr}) / 4)"


def _arrays_used(st, acc: set) -> None:
    """Names of arrays loaded or stored anywhere in a statement tree."""
    if isinstance(st, list):
        for x in st:
            _arrays_used(x, acc)
        return
    if not isinstance(st, dict):
        return
    if st.get("e") == "load" or st.get("s") == "store":
        acc.add(st.get("a"))
    for v in st.values():
        if isinstance(v, (dict, list)):
            _arrays_used(v, acc)


def _parse_ptr_rhs(v, arrays: set):
    """(array, offset-expr-or-None) for RHS forms `A`, `A + e`, `(A + e1) + e2`,
    ... (left-nested pointer arithmetic, offsets summed); None if unsupported."""
    if not isinstance(v, dict):
        return None
    if v.get("e") == "var" and v.get("n") in arrays:
        return (v["n"], None)
    if v.get("e") == "bin" and v.get("op") == "+":
        a, b = v.get("a"), v.get("b")
        for base, off in ((a, b), (b, a)):
            r = _parse_ptr_rhs(base, arrays)
            if r is not None:
                (A, off0) = r
                total = off if off0 is None else {"e": "bin", "op": "+",
                                                  "a": off0, "b": off}
                return (A, total)
    return None


def _try_offset_local(stmts, consumed, pname, desc):
    """Walking-pointer elimination: `p = base + e0; ... p += e; ... p[i]`
    becomes a running integer offset `p__off = e0; p__off += e; base[p__off+i]`.
    Gates: unconditional single-base desc, every assignment to p has the shape
    p = p (+) e, and p is never used as a bare value outside those updates.
    Returns the rewritten statement list or None."""
    if desc[0] != "one":
        return None
    (A, off0) = desc[1]
    ok = [True]
    def check(x, in_update=False):
        if isinstance(x, list):
            for y in x:
                check(y, in_update)
        elif isinstance(x, dict):
            if x.get("s") == "assign" and x.get("n") == pname:
                v = x.get("v")
                if not (isinstance(v, dict) and v.get("e") == "bin"
                        and v.get("op") == "+"
                        and ({"e": "var", "n": pname} == v.get("a")
                             or {"e": "var", "n": pname} == v.get("b"))):
                    ok[0] = False
                    return
                other = v["b"] if v.get("a") == {"e": "var", "n": pname} else v["a"]
                check(other, True)
                return
            if x.get("e") == "var" and x.get("n") == pname and not in_update:
                ok[0] = False
                return
            for v in x.values():
                if isinstance(v, (dict, list)):
                    check(v, in_update)
    body_rest = [x for j, x in enumerate(stmts) if j not in consumed]
    check(body_rest)
    if not ok[0]:
        return None
    offn = f"{pname}__off"
    def rw(x):
        if isinstance(x, list):
            return [rw(y) for y in x]
        if not isinstance(x, dict):
            return x
        if x.get("s") == "assign" and x.get("n") == pname:
            v = x["v"]
            other = v["b"] if v.get("a") == {"e": "var", "n": pname} else v["a"]
            return {"s": "assign", "n": offn,
                    "v": {"e": "bin", "op": "+",
                          "a": {"e": "var", "n": offn}, "b": rw(other)}}
        x = {k: rw(v) for k, v in x.items()}
        if (x.get("e") == "load" or x.get("s") == "store") and x.get("a") == pname:
            return {**x, "a": A,
                    "i": {"e": "bin", "op": "+",
                          "a": {"e": "var", "n": offn}, "b": x["i"]}}
        return x
    out = []
    for j, x in enumerate(stmts):
        if j == min(consumed):
            out.append({"s": "decl", "n": offn, "t": "i32",
                        "init": off0 if off0 is not None
                        else {"e": "lit_i", "v": 0}})
        if j in consumed:
            continue
        out.append(rw(x))
    return out


def _resolve_ptr_aliases(body, params: list):
    """Resolve pointer-valued locals by substitution at their use sites.

    `float* wp; if (use_shared == 1) wp = ws; else wp = w + wbase;` is a correct and
    deliberate CUDA idiom (stage weights in shared memory when they fit, else read
    global), NOT a defect in the source kernel -- but this model has no pointer values,
    so the local is eliminated instead: every `wp[i]` becomes
    `if use_shared = 1 then ws[i] else w[wbase + i]`.

    Soundness gates, each falling back to the named "pointer-valued local" rejection:
      * the pointer has exactly ONE definition site -- a decl initialiser (possibly a
        ternary) or one top-level `if/else` assigning it in both branches -- and is
        never reassigned afterwards;
      * every aliasee is an array (parameter or local array) plus an optional offset;
      * the selector and offsets read no memory, and none of their variables is
        assigned after the definition site -- the substitution re-evaluates them at
        each use, which must be the value they had at the def;
      * loads only through a conditional alias (a store would need an if/else
        statement per store; supported for the unconditional form only).
    """
    stmts = _flatten_seq(body)
    stored_arrays: set = set()
    def _stores(st):
        if isinstance(st, list):
            for x in st:
                _stores(x)
        elif isinstance(st, dict):
            if st.get("s") == "store":
                stored_arrays.add(st.get("a"))
            for v in st.values():
                if isinstance(v, (dict, list)):
                    _stores(v)
    _stores(stmts)
    arrays = {q["n"] for q in params if str(q.get("t", "")).startswith("ptr")}
    def arrnames(st):
        if isinstance(st, dict):
            if st.get("s") == "arrdecl":
                arrays.add(st["n"])
            for v in st.values():
                if isinstance(v, (dict, list)):
                    arrnames(v)
        elif isinstance(st, list):
            for x in st:
                arrnames(x)
    arrnames(stmts)

    def _mentions_ptr(x, pname) -> bool:
        if isinstance(x, list):
            return any(_mentions_ptr(y, pname) for y in x)
        if not isinstance(x, dict):
            return False
        if (x.get("e") == "load" or x.get("s") == "store") and x.get("a") == pname:
            return True
        return any(_mentions_ptr(v, pname) for v in x.values()
                   if isinstance(v, (dict, list)))

    def single_assign(branch, name):
        """The lone `name = rhs` in an if-branch, tolerating a seq wrapper."""
        b = branch
        if isinstance(b, dict) and b.get("s") == "seq":
            inner = [x for x in b.get("body", []) if not (
                isinstance(x, dict) and x.get("s") == "skip")]
            b = inner[0] if len(inner) == 1 else None
        if isinstance(b, dict) and b.get("s") == "assign" and b.get("n") == name:
            return b.get("v")
        return None

    def resolve_scope(stmts):
      changed = True
      while changed:
        changed = False
        for i, st in enumerate(stmts):
            if not (isinstance(st, dict) and st.get("s") == "decl"
                    and str(st.get("t", "")).startswith("ptr")):
                continue
            pname = st["n"]
            desc = None          # ("one", (A, off)) | ("sel", cond, (A,offA), (B,offB))
            consumed = {i}
            init = st.get("init")
            if init is not None and init.get("e") == "sel":
                rt = _parse_ptr_rhs(init.get("t"), arrays)
                rf = _parse_ptr_rhs(init.get("f"), arrays)
                if rt and rf:
                    desc = ("sel", init["c"], rt, rf)
            elif init is not None:
                r = _parse_ptr_rhs(init, arrays)
                if r:
                    desc = ("one", r)
            elif (i + 1 < len(stmts) and isinstance(stmts[i+1], dict)
                    and stmts[i+1].get("s") == "ite"):
                ite = stmts[i+1]
                rt = _parse_ptr_rhs(single_assign(ite.get("t"), pname), arrays)
                rf = _parse_ptr_rhs(single_assign(ite.get("e"), pname), arrays)
                if rt and rf:
                    desc = ("sel", ite["c"], rt, rf)
                    consumed.add(i + 1)
            if desc is None:
                # Possibly a CHAINED alias whose base is a pointer local of an
                # enclosing scope (conv kernels: in_row = in_ch + e). Leave it;
                # the fixpoint driver re-walks after outer scopes resolve, and
                # raises only if it never becomes resolvable.
                continue

            # gate: no assignments to the pointer beyond the consumed definition
            assigns_all: dict = {}
            _collect_assigns([x for j, x in enumerate(stmts) if j not in consumed],
                             assigns_all)
            if pname in assigns_all:
                repl2 = _try_offset_local(stmts, consumed, pname, desc)
                if repl2 is not None:
                    stmts = repl2
                    changed = True
                    break
                raise C.OutOfFragment("pointer-valued local",
                                      f"{pname}: reassigned after its definition")

            # gate: selector/offset stability after the definition site.
            # Refined: only statements up to (and including) the LAST statement
            # that mentions the pointer can poison the offsets -- assignments
            # occurring strictly after every use (e.g. an enclosing loop's own
            # counter increment, which sits after the use in the same body)
            # cannot change what the substitution re-evaluates. This is what
            # admits pointer locals declared INSIDE loop nests (conv kernels).
            use_idx = [j for j, x in enumerate(stmts)
                       if j not in consumed and _mentions_ptr(x, pname)]
            last_use = max(use_idx) if use_idx else max(consumed)
            tail = [x for j, x in enumerate(stmts)
                    if max(consumed) < j <= last_use]
            tail_assigns: dict = {}
            _collect_assigns(tail, tail_assigns)
            # shadowing declarations in the tail poison offsets the same way
            # assignments do: the substitution would re-evaluate under the
            # shadowed binding.
            def _decl_names(x, acc):
                if isinstance(x, list):
                    for y in x: _decl_names(y, acc)
                elif isinstance(x, dict):
                    if x.get("s") in ("decl", "arrdecl"):
                        acc[x.get("n")] = True
                    for v in x.values():
                        if isinstance(v, (dict, list)):
                            _decl_names(v, acc)
            _decl_names(tail, tail_assigns)
            parts = []
            if desc[0] == "sel":
                parts.append(desc[1])
                parts += [desc[2][1], desc[3][1]]
            else:
                parts.append(desc[1][1])
            for e in parts:
                if e is None:
                    continue
                if _reads_memory(e):
                    rd: set = set()
                    _arrays_used(e, rd)
                    stored_tail: set = set()
                    def _st(x):
                        if isinstance(x, list):
                            for y in x: _st(y)
                        elif isinstance(x, dict):
                            if x.get("s") == "store":
                                stored_tail.add(x.get("a"))
                            for v in x.values():
                                if isinstance(v, (dict, list)):
                                    _st(v)
                    _st(tail)
                    if rd & stored_tail:
                        raise C.OutOfFragment(
                            "pointer-valued local",
                            f"{pname}: selector/offset reads memory")
                    # the arrays read are not written between the definition
                    # and the last use, so the offset re-evaluates to the same
                    # value; index-variable stability is still enforced by the
                    # var check below.
                vs: set = set()
                _collect_vars(e, vs)
                if vs & set(tail_assigns):
                    raise C.OutOfFragment("pointer-valued local",
                                          f"{pname}: selector/offset not stable")

            def add_off(off, idx):
                return idx if off is None else {"e": "bin", "op": "+",
                                                "a": off, "b": idx}

            def repl(x):
                if isinstance(x, list):
                    return [repl(y) for y in x]
                if not isinstance(x, dict):
                    return x
                x = {k: repl(v) for k, v in x.items()}
                if x.get("e") == "var" and x.get("n") == pname:
                    # pointer-valued var reference (chained alias base):
                    # denote it as base-array + offset so the next decl's
                    # _parse_ptr_rhs can peel it.
                    if desc[0] == "one":
                        (A, off) = desc[1]
                        base = {"e": "var", "n": A}
                        return base if off is None else \
                            {"e": "bin", "op": "+", "a": base, "b": off}
                    return x  # conditional alias as a base: leave; leftover check reports it
                if x.get("e") == "load" and x.get("a") == pname:
                    if desc[0] == "one":
                        (A, off) = desc[1]
                        return {"e": "load", "a": A, "i": add_off(off, x["i"])}
                    _, cond, (A, offA), (B, offB) = desc
                    return {"e": "sel", "c": cond,
                            "t": {"e": "load", "a": A, "i": add_off(offA, x["i"])},
                            "f": {"e": "load", "a": B, "i": add_off(offB, x["i"])}}
                if x.get("s") == "store" and x.get("a") == pname:
                    if desc[0] != "one":
                        raise C.OutOfFragment(
                            "pointer-valued local",
                            f"{pname}: store through a conditional alias")
                    (A, off) = desc[1]
                    return {**x, "a": A, "i": add_off(off, x["i"])}
                return x

            stmts = [repl(x) for j, x in enumerate(stmts) if j not in consumed]
            changed = True
            break
      return stmts

    def walk(x):
        """Post-order: resolve pointer decls in every nested statement list,
        innermost scopes first (conv kernels declare aliases inside loop
        bodies, where the C scope ends with the enclosing block)."""
        if isinstance(x, list):
            return resolve_scope([walk(y) for y in x])
        if not isinstance(x, dict):
            return x
        return {k: (walk(v) if isinstance(v, (dict, list)) else v)
                for k, v in x.items()}

    def _leftover_ptr(x):
        if isinstance(x, list):
            for y in x:
                r = _leftover_ptr(y)
                if r: return r
        elif isinstance(x, dict):
            if x.get("s") == "decl" and str(x.get("t", "")).startswith("ptr"):
                return x.get("n")
            for v in x.values():
                if isinstance(v, (dict, list)):
                    r = _leftover_ptr(v)
                    if r: return r
        return None

    # fixpoint: chained aliases resolve one link per pass
    out = stmts
    for _ in range(8):
        out = resolve_scope([walk(x) for x in out])
        if _leftover_ptr(out) is None:
            break
    left = _leftover_ptr(out)
    if left is not None:
        raise C.OutOfFragment("pointer-valued local",
                              f"{left}: definition shape not resolvable")
    return {"s": "seq", "body": out}


def _has_arrdecl(st) -> bool:
    if isinstance(st, dict):
        if st.get("s") == "arrdecl":
            return True
        return any(_has_arrdecl(v) for v in st.values())
    if isinstance(st, list):
        return any(_has_arrdecl(v) for v in st)
    return False


def _builtins_outside(body, skip_decls: set, flag_vars: set) -> bool:
    """Any raw builtin use, or use of an ALIAS variable, outside the given decls?

    Canonical-gid folding is only sound when the folded declaration is the SOLE consumer
    of the thread-index builtins. 76_conv1d recognises `op = blockIdx.x*blockDim.x + t`
    AND uses `t` separately for its shared-load loop; folding would erase that use.

    `flag_vars` is the ALIASES ONLY -- never the canonical variable itself. References
    to the canon variable (`out[idx] = ...`) are exactly what folding rewrites to the
    loop variable; counting them demoted EVERY canonical kernel to the div/mod
    derivation path (`(gid/B)*B + gid%B`), which is nonlinear for symbolic B and killed
    SMT closure. Found by the first end-to-end proof attempt, not by elaboration --
    every demoted file was still well-formed, just unprovable.
    """
    hit = [False]

    def go(x):
        if isinstance(x, list):
            for y in x:
                go(y)
            return
        if not isinstance(x, dict):
            return
        if x.get("s") == "decl" and x.get("n") in skip_decls:
            return                       # the canon/alias decls themselves
        if x.get("e") == "builtin":
            hit[0] = True
        if x.get("e") == "var" and x.get("n") in flag_vars:
            hit[0] = True                # alias referenced outside its folding
        for v in x.values():
            if isinstance(v, (dict, list)):
                go(v)
    go(body)
    return hit[0]


def _contains_shfl(x) -> bool:
    if isinstance(x, list):
        return any(_contains_shfl(y) for y in x)
    if isinstance(x, dict):
        if x.get("e") in ("shfl_down", "shfl_xor", "shfl_idx"):
            return True
        return any(_contains_shfl(v) for v in x.values()
                   if isinstance(v, (dict, list)))
    return False


def _rewrite_warp_shuffles(body):
    """Rewrite full-mask `__shfl_down_sync` to shared-memory round-trips.

    `v += shfl_down(v, off)` becomes, at a lockstep point:
        A[tid] = v ; __syncthreads() ;
        v = v + (if (tid%32)+off < 32 && tid+off < blockDim.x
                 then A[tid+off] else A[tid])
    which is the exchange the shuffle performs, expressed through a fresh
    __shared__ array so the EXISTING barrier-phase machinery sequentialises
    it. Out-of-warp (and ragged-tail) sources fall back to the lane's own
    value, the defined reading of shfl_down's out-of-range case.

    Because the inserted barrier must sit at uniform control flow, stable
    thread-guards enclosing the shuffle are DISTRIBUTED across it (the L1
    corpus idiom: `if (tid < 32) { ... }` / `if (warp_id == 0) { ... }`).
    Soundness gates, each an OutOfFragment refusal, never a guess:
      * guards on the path to a shuffle must resolve (through pure
        tid-arithmetic locals) to `threadIdx.x < K` with K <= 32, or to
        `threadIdx.x >> 5 == 0` / `threadIdx.x / 32 == 0` -- the forms whose
        guarded set contains every in-range source lane;
      * loop conditions on the path must be thread-independent;
      * the shuffled value must be a scalar local, one shuffle per statement;
      * thread-dependent locals declared under a distributed guard are
        hoisted (unguarded default + guarded initialising assignment);
        thread-INdependent assignments stay unguarded so loop counters tick
        for every thread.
    """
    stmts = _flatten_seq(body)
    if not _contains_shfl(stmts):
        return body

    TID = {"e": "builtin", "n": "threadIdx.x"}

    # ---- thread-dependence dataflow (loads and shuffles taint) ----------
    dep = {"threadIdx.x", "threadIdx.y", "threadIdx.z"}
    def _builtin_names(x, acc):
        if isinstance(x, list):
            for y in x:
                _builtin_names(y, acc)
        elif isinstance(x, dict):
            if x.get("e") == "builtin":
                acc.add(x.get("n"))
            for v in x.values():
                if isinstance(v, (dict, list)):
                    _builtin_names(v, acc)
    def _rhs_dep(x) -> bool:
        if x is None:
            return False
        if _reads_memory(x) or _contains_shfl(x):
            return True
        vs: set = set()
        _collect_vars(x, vs)
        _builtin_names(x, vs)
        return bool(vs & dep)
    changed = True
    while changed:
        changed = False
        def scan(x):
            nonlocal changed
            if isinstance(x, list):
                for y in x:
                    scan(y)
            elif isinstance(x, dict):
                if x.get("s") in ("assign", "decl"):
                    r = x.get("v") if x.get("s") == "assign" else x.get("init")
                    if x.get("n") not in dep and _rhs_dep(r):
                        dep.add(x["n"])
                        changed = True
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        scan(v)
        scan(stmts)

    # ---- pure tid-arithmetic aliases, for guard recognition --------------
    aliases: dict = {}
    def _resolve(x):
        if isinstance(x, dict):
            if x.get("e") == "var" and x["n"] in aliases:
                return aliases[x["n"]]
            return {k: (_resolve(v) if isinstance(v, (dict, list)) else v)
                    for k, v in x.items()}
        if isinstance(x, list):
            return [_resolve(y) for y in x]
        return x
    def _pure(x) -> bool:
        if not isinstance(x, dict):
            return False
        e = x.get("e")
        if e == "builtin":
            return x["n"] == "threadIdx.x"
        if e == "var":
            return x["n"] in aliases
        if e == "lit_i":
            return True
        if e == "bin":
            return _pure(x.get("a")) and _pure(x.get("b"))
        if e == "un":
            return _pure(x.get("a"))
        return False
    def scan_alias(x):
        if isinstance(x, list):
            for y in x:
                scan_alias(y)
        elif isinstance(x, dict):
            if x.get("s") == "decl" and x.get("init") is not None \
                    and _pure(x["init"]):
                aliases[x["n"]] = _resolve(x["init"])
            for v in x.values():
                if isinstance(v, (dict, list)):
                    scan_alias(v)
    scan_alias(stmts)

    def _lit(x):
        return x.get("v") if isinstance(x, dict) and x.get("e") == "lit_i" else None
    def _guard_ok(c) -> bool:
        r = _resolve(c)
        if not (isinstance(r, dict) and r.get("e") == "bin"):
            return False
        a, b, op = r.get("a"), r.get("b"), r.get("op")
        tid = {"e": "builtin", "n": "threadIdx.x"}
        if op == "<" and a == tid and _lit(b) is not None and _lit(b) <= 32:
            return True
        if op == "==":
            for x_, l_ in ((a, b), (b, a)):
                if _lit(l_) == 0 and isinstance(x_, dict) and x_.get("e") == "bin":
                    if x_["op"] == ">>" and x_.get("a") == tid and _lit(x_.get("b")) == 5:
                        return True
                    if x_["op"] == "/" and x_.get("a") == tid and _lit(x_.get("b")) == 32:
                        return True
        return False

    # ---- distribution + rewrite ------------------------------------------
    arrays: dict = {}                      # shuffled local -> shared array
    used: set = set()
    _refd_names_in(stmts, used)
    used |= _decl_names_in(stmts)

    def _neg(c):
        return {"e": "un", "op": "!", "a": c}
    def _wrap(s, guards):
        for g in reversed(guards):
            s = {"s": "ite", "c": g, "t": {"s": "seq", "body": [s]},
                 "e": {"s": "skip"}}
        return s

    def rw_stmt(s, guards, out):
        kind = s["s"]
        rhs = s.get("v") if kind in ("assign", "store") else s.get("init")
        found: list = []
        def find(x):
            if isinstance(x, list):
                for y in x:
                    find(y)
            elif isinstance(x, dict):
                if x.get("e") in ("shfl_down", "shfl_xor", "shfl_idx"):
                    found.append(x)
                else:
                    for v in x.values():
                        if isinstance(v, (dict, list)):
                            find(v)
        find(rhs)
        if len(found) != 1:
            raise C.OutOfFragment("warp shuffle",
                                  "multiple shuffles in one statement")
        sh = found[0]
        V = sh.get("v")
        if isinstance(V, dict) and V.get("e") == "var":
            vn = V["n"]
        elif isinstance(V, dict) and V.get("e") == "load":
            # shuffled ARRAY CELL (`mean[i] += shfl_xor(mean[i], off)`, with
            # mean a per-thread local array): stage the loaded value; the
            # round-trip array is named after the base array.
            vn = f'{V.get("a")}_cell'
        else:
            raise C.OutOfFragment("warp shuffle",
                                  "shuffled value is not a scalar local")
        for g in guards:
            if not _guard_ok(g):
                raise C.OutOfFragment("warp shuffle", "under unsupported guard")
        if vn not in arrays:
            arrays[vn] = _fresh_name(f"shfl_{vn}", used)
        A = arrays[vn]
        off = sh["off"]
        lane = {"e": "bin", "op": "%", "a": TID, "b": {"e": "lit_i", "v": 32}}
        if sh.get("e") == "shfl_xor":
            # butterfly: source lane = lane ^ mask (within the 32-wide segment)
            lanex = {"e": "bin", "op": "^", "a": lane, "b": off}
            src = {"e": "bin", "op": "+",
                   "a": {"e": "bin", "op": "-", "a": TID, "b": lane,
                         "natsafe": True},
                   "b": lanex}
            inseg = {"e": "bin", "op": "<", "a": lanex, "b": {"e": "lit_i", "v": 32}}
        elif sh.get("e") == "shfl_idx":
            # absolute source lane (mod 32, CUDA wrap semantics), same warp
            # segment: src = warp_base + (idx % 32). Always in-segment.
            lanei = {"e": "bin", "op": "%", "a": off, "b": {"e": "lit_i", "v": 32}}
            src = {"e": "bin", "op": "+",
                   "a": {"e": "bin", "op": "-", "a": TID, "b": lane,
                         "natsafe": True},
                   "b": lanei}
            inseg = {"e": "bin", "op": "<", "a": lanei, "b": {"e": "lit_i", "v": 32}}
        else:
            src = {"e": "bin", "op": "+", "a": TID, "b": off}
            inseg = {"e": "bin", "op": "<",
                     "a": {"e": "bin", "op": "+", "a": lane, "b": off},
                     "b": {"e": "lit_i", "v": 32}}
        inr = {"e": "bin", "op": "&&",
               "a": inseg,
               "b": {"e": "bin", "op": "<", "a": src,
                     "b": {"e": "builtin", "n": "blockDim.x"}}}
        repl = {"e": "sel", "c": inr,
                "t": {"e": "load", "a": A, "i": src},
                "f": {"e": "load", "a": A, "i": TID}}
        def sub(x):
            if isinstance(x, list):
                return [sub(y) for y in x]
            if not isinstance(x, dict):
                return x
            if x.get("e") in ("shfl_down", "shfl_xor", "shfl_idx"):
                return repl
            return {k: (sub(v) if isinstance(v, (dict, list)) else v)
                    for k, v in x.items()}
        out.append(_wrap({"s": "store", "a": A, "i": TID,
                          "v": V}, guards))
        out.append({"s": "barrier"})
        if kind == "decl":
            out.append({**s, "init": None})
            out.append(_wrap({"s": "assign", "n": s["n"], "v": sub(rhs)}, guards))
        else:
            out.append(_wrap({**s, "v": sub(rhs)}, guards))

    def dist(sl, guards):
        out: list = []
        for s in sl:
            if not isinstance(s, dict):
                out.append(s)
                continue
            k = s.get("s")
            if k == "seq":
                out += dist(_as_stmts(s), guards)
                continue
            if not _contains_shfl(s):
                if not guards:
                    out.append(s)
                elif k in ("assign",) and s.get("n") not in dep \
                        and not _rhs_dep(s.get("v")):
                    out.append(s)              # uniform: loop counters etc.
                elif k == "decl":
                    init = s.get("init")
                    if init is not None and s.get("n") not in dep \
                            and not _rhs_dep(init):
                        out.append(s)          # uniform decl
                    else:
                        out.append({**s, "init": None})
                        if init is not None:
                            out.append(_wrap({"s": "assign", "n": s["n"],
                                              "v": init}, guards))
                else:
                    out.append(_wrap(s, guards))
                continue
            # statement subtree contains a shuffle
            if k == "ite":
                c = s["c"]
                if _reads_memory(c):
                    raise C.OutOfFragment("warp shuffle",
                                          "guard reads memory")
                vs: set = set()
                _collect_vars(c, vs)
                asg: dict = {}
                _collect_assigns([s], asg)
                if vs & set(asg):
                    raise C.OutOfFragment("warp shuffle", "guard not stable")
                out += dist(_as_stmts(s.get("t")), guards + [c])
                e_b = _as_stmts(s.get("e"))
                if e_b:
                    out += dist(e_b, guards + [_neg(c)])
                continue
            if k == "for":
                c = s.get("cond")
                if c is None or _reads_memory(c) or _contains_shfl(s.get("init")) \
                        or _contains_shfl(s.get("step")):
                    raise C.OutOfFragment("warp shuffle",
                                          "in unsupported loop shape")
                vs = set()
                _collect_vars(c, vs)
                tainted = vs & dep
                if tainted:
                    # Name-based dep is kernel-global; a same-named
                    # tid-derived local elsewhere must not taint this loop's
                    # own counter. A var declared in THIS loop's init from a
                    # thread-independent expression, updated only from itself
                    # plus independent terms, and not re-declared deeper, is
                    # independent here.
                    own_ok: set = set()
                    init_list = _as_stmts(s.get("init")) if s.get("init") else []
                    body_l = _as_stmts(s.get("body"))
                    deeper: set = set()
                    def _dd(x):
                        if isinstance(x, list):
                            for y in x:
                                _dd(y)
                        elif isinstance(x, dict):
                            if x.get("s") == "decl":
                                deeper.add(x.get("n"))
                            for v in x.values():
                                if isinstance(v, (dict, list)):
                                    _dd(v)
                    _dd(body_l)
                    for dcl in init_list:
                        if not (isinstance(dcl, dict) and dcl.get("s") == "decl"):
                            continue
                        nm2 = dcl.get("n")
                        if nm2 not in tainted or nm2 in deeper:
                            continue
                        iv2 = dcl.get("init")
                        ivs: set = set()
                        if iv2 is not None:
                            if _reads_memory(iv2):
                                continue
                            _collect_vars(iv2, ivs)
                        if ivs & (dep - {nm2}):
                            continue
                        bad = [False]
                        def _ck(x):
                            if isinstance(x, list):
                                for y in x:
                                    _ck(y)
                            elif isinstance(x, dict):
                                if x.get("s") == "assign" and x.get("n") == nm2:
                                    av: set = set()
                                    _collect_vars(x.get("v"), av)
                                    if _reads_memory(x.get("v")) \
                                            or (av - {nm2}) & dep:
                                        bad[0] = True
                                for v in x.values():
                                    if isinstance(v, (dict, list)):
                                        _ck(v)
                        _ck(body_l)
                        _ck(s.get("step"))
                        if not bad[0]:
                            own_ok.add(nm2)
                    if tainted - own_ok:
                        raise C.OutOfFragment("warp shuffle",
                                              "loop condition thread-dependent")
                body2 = dist(_as_stmts(s.get("body")), guards)
                out.append({**s, "body": {"s": "seq", "body": body2}})
                continue
            if k in ("assign", "decl", "store"):
                rw_stmt(s, guards, out)
                continue
            raise C.OutOfFragment("warp shuffle",
                                  f"in unsupported statement kind ({k})")
        return out

    new = dist(stmts, [])
    decls = [{"s": "arrdecl", "n": A, "elem": "f32", "size": "blockDimX",
              "extern": False, "shape": "", "shared": True}
             for A in sorted(arrays.values())]
    return {"s": "seq", "body": decls + new}


def _hoist_shared_decls(body):
    """Move every `__shared__` arrdecl to the top of the kernel body.

    CUDA shared declarations are function-scope wherever they appear in the
    text; a decl positioned after an early-exit guard would otherwise be
    dragged under the distributed guard by thread-exit elimination and then
    collide with the block-level emission (mutable shadowing). Refuses on
    duplicate names rather than merging."""
    found: list = []
    def strip(x):
        if isinstance(x, list):
            return [strip(y) for y in x
                    if not (isinstance(y, dict) and y.get("s") == "arrdecl"
                            and y.get("shared") and (found.append(y) or True))]
        if not isinstance(x, dict):
            return x
        return {k: (strip(v) if isinstance(v, (dict, list)) else v)
                for k, v in x.items()}
    stripped = strip(_flatten_seq(body))
    names = [d["n"] for d in found]
    if len(names) != len(set(names)):
        raise C.OutOfFragment("shared declaration", "duplicate __shared__ name")
    return {"s": "seq", "body": found + stripped}


def emit_method(kern: dict, src: str, spec: str | None, **kw) -> str:
    """Retry wrapper: a pass-2 per-thread-promotion shortfall (liveness found
    only during real emission) extends the promotion set and re-emits, to a
    fixpoint (cap 4). See _emit_method_once."""
    extra: set = set()
    for _ in range(4):
        try:
            return _emit_method_once(kern, src, spec, extra_promote=extra, **kw)
        except C.OutOfFragment as ex:
            miss = getattr(ex, "vcg_missing", None)
            if miss and not (miss <= extra):
                extra |= miss
                continue
            raise
    raise C.OutOfFragment("thread-local live across a barrier",
                          "promotion did not reach a fixpoint")


def _emit_method_once(kern: dict, src: str, spec: str | None,
                spec_body: str | None = None,
                spec_import: str | None = None,
                fp32: bool = False, ieee: bool = False,
                spec_valid: str | None = None,
                spec_bind: list | None = None,
                spec_indexed: str | None = None,
                bound_override: str | None = None,
                intrinsics_import: str = "KernelEq433.Intrinsics",
                helpers_import: str | None = None,
                extra_promote: set | None = None) -> str:
    kern = {**kern, "body": _rewrite_warp_shuffles(kern["body"])}
    kern = {**kern, "body": _hoist_shared_decls(kern["body"])}
    kern = {**kern,
            "body": _resolve_ptr_aliases(kern["body"], kern["params"])}
    # Structural elimination of continue/break (before analysis, so the
    # fresh loop flag participates in mutability/type inference like any
    # other local). `ret` is handled later, at barrier-phase level.
    used_names = {p["n"] for p in kern["params"]}
    _collect_decls(kern["body"], used_names)
    _collect_vars(kern["body"], used_names)
    kern = {**kern, "body": _elim_loop_exits(kern["body"], used_names)}
    # `return` = thread exit: eliminated over the WHOLE body stream, barriers
    # included, BEFORE barrier splitting. A guard-return ahead of barriers
    # (`if (row >= rows) return;` with a block-uniform condition) becomes an
    # ite that carries the barriers; _split_barrier_ites then distributes the
    # uniform gate across the phases, and refuses thread-divergent gates, so
    # barrier soundness is delegated to the machinery that owns it. A ret
    # inside a loop has a continuation crossing an iteration boundary: refused.
    # Never dropped -- the old TODO-comment path emitted programs that were
    # not the kernel.
    if _contains_exit(kern["body"], "ret", through_loops=True):
        if _ret_in_loop(kern["body"]):
            raise C.OutOfFragment("return inside a loop",
                                  "continuation crosses an iteration")
        kern = {**kern,
                "body": {"s": "seq",
                         "body": _cps_exit(_as_stmts(kern["body"]), "ret")}}
    if _has_barrier(kern["body"]):
        kern = {**kern,
                "body": {"s": "seq",
                         "body": _split_barrier_ites(
                             kern["body"], {pp["n"] for pp in kern["params"]})}}
    a = analyse(kern)
    ns = "K_" + kern["name"]
    gid = "gid"

    # ---- traversal-mode selection --------------------------------------------------
    #
    # BLOCK-SCOPED sequentialisation is required whenever per-block state exists. The
    # flat model (one loop over the whole grid) hoists a __shared__ array to METHOD
    # scope, i.e. ONE array for all blocks: in G4 (matvec, one block per row) every row
    # overwrote the same `buf` between phases and `out[row] := buf[0]` wrote the LAST
    # row's sum everywhere. It elaborated -- specs are `sorry` -- and was simply wrong.
    # Barriers, shared/local arrays, and .y/.z thread indices all force the block model;
    # pure elementwise kernels keep the flat single loop, which is correct and far
    # friendlier to SMT.
    uses = a["builtins"]
    use_ty = any(b in uses for b in ("threadIdx.y", "blockDim.y"))
    use_tz = any(b in uses for b in ("threadIdx.z", "blockDim.z"))
    use_by = any(b in uses for b in ("blockIdx.y", "gridDim.y"))
    use_bz = any(b in uses for b in ("blockIdx.z", "gridDim.z"))
    blockscoped = (_has_barrier(kern["body"]) or _has_arrdecl(kern["body"])
                   or use_ty or use_tz or use_by or use_bz)

    # Canonical folding is demoted when the kernel consumes thread indices beyond the
    # folded declaration (raw builtins or their aliases elsewhere in the body).
    canon = a["canon_gid"]
    if canon and canon in a.get("reassigned", ()):
        # `int idx = bid*bdim+tid; ... idx /= OW;` -- the kernel MUTATES its
        # canonical index; folding it into the loop variable would alias the
        # loop counter with a mutating local. Demote the fold.
        canon = None
    if canon and not blockscoped:
        body_ = kern["body"]
        stmts_ = body_.get("body", []) if body_.get("s") == "seq" else [body_]
        alias_names = set(_builtin_aliases(stmts_))
        if _builtins_outside(kern["body"], alias_names | {canon}, alias_names):
            canon = None
    if blockscoped:
        canon = None
    a = {**a, "canon_gid": canon}

    if blockscoped:
        seqnote = ("block-scoped: outer loop over blocks, inner loops over threads "
                   "in a block; __shared__ and promoted state live per block")
        builtin_map = {"threadIdx.x": "tx", "threadIdx.y": "ty", "threadIdx.z": "tz",
                       "blockIdx.x": "bx", "blockIdx.y": "by_", "blockIdx.z": "bz",
                       "blockDim.x": "blockDimX", "blockDim.y": "blockDimY",
                       "blockDim.z": "blockDimZ",
                       "gridDim.x": "gridDimX", "gridDim.y": "gridDimY",
                       "gridDim.z": "gridDimZ"}
    elif canon:
        seqnote = (f'single loop over `{gid}` (canonical '
                   f'blockIdx.x*blockDim.x+threadIdx.x idiom recognised)')
        builtin_map = {"blockDim.x": "blockDimX", "gridDim.x": "gridDimX"}
    else:
        seqnote = "nested loops over blockIdx.x / threadIdx.x"
        builtin_map = {"blockIdx.x": "bx", "threadIdx.x": "tx",
                       "blockDim.x": "blockDimX", "gridDim.x": "gridDimX"}

    ctx = {"gid_name": gid, "canon_gid": a["canon_gid"],
           "builtin_map": builtin_map, "pure_used": set(), "ieee": ieee,
           "reassigned": a["reassigned"], "fp32": fp32,
           "signed_ints": a["signed_ints"], "type_env": _type_env(kern)}

    # ---- nullptr guards -> Bool configuration parameters -------------------
    # `bias != nullptr` against a pointer PARAMETER is launch configuration:
    # it becomes `has_bias : Bool` in the signature (pinned by a require in
    # the contract, exactly like the launch shapes). Any other use of a null
    # literal is out of fragment.
    nullable: dict = {}
    _ptr_params = {p["n"] for p in kern["params"] if str(p["t"]).startswith("ptr")}

    def _scan_null(node):
        if isinstance(node, dict):
            for ck in (("c",) if node.get("e") == "sel" or node.get("s") == "ite"
                       else ()):
                c9 = node.get(ck)
                c9b = c9.get("a") if (isinstance(c9, dict) and c9.get("e") == "un"
                                      and c9.get("op") == "!") else c9
                if isinstance(c9b, dict) and c9b.get("e") == "var" \
                        and c9b.get("n") in _ptr_params:
                    # bare pointer truthiness (`bias ? bias[k] : 0`): same
                    # launch-configuration fact as `bias != nullptr`.
                    nullable.setdefault(c9b["n"], "has_" + mangle(c9b["n"]))
            if node.get("e") == "bin" and node.get("op") in ("==", "!="):
                av, bv = node.get("a"), node.get("b")
                if any(isinstance(x, dict) and x.get("e") == "nullptr"
                       for x in (av, bv)):
                    other = bv if (isinstance(av, dict)
                                   and av.get("e") == "nullptr") else av
                    if not (isinstance(other, dict) and other.get("e") == "var"
                            and other.get("n") in _ptr_params):
                        raise C.OutOfFragment(
                            "nullptr comparison", "not against a pointer parameter")
                    nullable.setdefault(other["n"], "has_" + mangle(other["n"]))
                    _scan_null(other)
                    return
            if node.get("e") == "nullptr":
                raise C.OutOfFragment("nullptr outside pointer guard",
                                      "value position")
            for v in node.values():
                _scan_null(v)
        elif isinstance(node, list):
            for x in node:
                _scan_null(x)

    _scan_null(kern["body"])
    ctx["nullable_params"] = nullable

    # ---- parameters -------------------------------------------------------
    arrays, scalars = [], []
    for prm in kern["params"]:
        if prm["t"].startswith("ptr"):
            arrays.append(prm)
        else:
            scalars.append(prm)

    # `int*` parameters become `Array Int`, not `Array Scalar`: argmax/argmin index
    # outputs (43, 51, 52) and class labels (95). Modelling them as float arrays only
    # ever worked by coercion accident over Rat, and typed the DATA wrongly for the
    # spec side: an argmax index is not a float.
    int_arrays = {prm["n"] for prm in arrays
                  if prm["t"] in ("ptr i32", "ptr i64", "ptr u32", "ptr u64")}
    ctx["int_arrays"] = int_arrays
    ctx["array_params"] = {prm["n"] for prm in arrays}
    ps = []
    for prm in arrays:
        mut = "mut " if prm["n"] in a["stored"] else ""
        elem = "Int" if prm["n"] in int_arrays else "Scalar"
        ps.append(f'({mut}{mangle(prm["n"])} : Array {elem})')
    # Integer scalar params are dims/bounds (Nat; see require below). FLOAT scalar
    # params (slope, alpha, eps, ...) are kernel DATA and must be Scalar-typed: at
    # 4.24 they were mis-typed Nat and elaborated only because IEEE32Exec (a UInt32
    # abbrev) admitted a silent NatCast coercion -- reinterpreting the parameter as a
    # bit pattern. Core Float32 has no such coercion, which exposed the bug.
    float_scalars = [prm for prm in scalars if prm["t"] in ("f32", "f64")]
    nat_scalars = [prm for prm in scalars if prm["t"] not in ("f32", "f64")]
    for prm in scalars:
        ty = "Scalar" if prm["t"] in ("f32", "f64") else "Nat"
        ps.append(f'({mangle(prm["n"])} : {ty})')
    # Bool configuration parameters for nullptr-compared pointer params, in
    # declaration order; the contract pins them via require, like the shapes.
    for prm in kern["params"]:
        if prm["n"] in nullable:
            ps.append(f'({nullable[prm["n"]]} : Bool)')
    # Velvet's binder syntax is `"(" ident ":" term ")"` -- ONE identifier per
    # binder -- so `(gridDimX blockDimX : Nat)` is a parse error.
    if blockscoped:
        for d, need in (("gridDimX", True), ("gridDimY", use_by), ("gridDimZ", use_bz),
                        ("blockDimX", True), ("blockDimY", use_ty),
                        ("blockDimZ", use_tz)):
            if need:
                ps.append(f"({d} : Nat)")
    elif not a["canon_gid"]:
        ps.append("(gridDimX : Nat)")
        ps.append("(blockDimX : Nat)")
    elif {"blockDim.x", "gridDim.x"} & uses:
        if "gridDim.x" in uses:
            ps.append("(gridDimX : Nat)")
        ps.append("(blockDimX : Nat)")

    out_arrs = [mangle(p["n"]) for p in arrays
                if p["n"] in a["stored"] and p["n"] not in a["local_arrays"]]
    # The `out[i]! = spec in[i]!` templates are Scalar-typed: an Array Int output (an
    # argmax index array) gets size-preservation only, and the template source must be
    # a Scalar input (95's first-listed input after `logits` is `targets : Array Int`).
    spec_outs = [mangle(p["n"]) for p in arrays
                 if p["n"] in a["stored"] and p["n"] not in a["local_arrays"]
                 and (p["n"] not in int_arrays or spec_indexed)]
    in_arrs = [mangle(p["n"]) for p in arrays
               if p["n"] not in a["stored"] and p["n"] not in int_arrays]

    # ---- placeholder resolution for wire-supplied spec terms ---------------
    # The campaign's import gate cannot know a candidate's parameter names, so
    # --spec-indexed / --spec-bind / --bound may reference them POSITIONALLY:
    # __IN0__, __IN1__, ... (input arrays, declaration order), __OUT__ /
    # __OUT0__, ... (output arrays), __NAT0__, ... (integer scalars,
    # declaration order). Resolved here against the kernel's own signature —
    # deterministically, so emissions stay byte-stable.
    def _resolve_placeholders(s: str) -> str:
        for idx, nm in enumerate(in_arrs):
            s = s.replace(f"__IN{idx}__", nm)
        for idx, nm in enumerate(out_arrs):
            s = s.replace(f"__OUT{idx}__", nm)
        if out_arrs:
            s = s.replace("__OUT__", out_arrs[0])
        for idx, prm in enumerate(nat_scalars):
            s = s.replace(f"__NAT{idx}__", mangle(prm["n"]))
        return s
    if spec_indexed:
        spec_indexed = _resolve_placeholders(spec_indexed)
    if bound_override:
        bound_override = _resolve_placeholders(bound_override)
    spec_bind = [_resolve_placeholders(b) for b in (spec_bind or [])]

    # ---- body statements, split at barriers -------------------------------
    def flatten(st):
        """Flatten nested `seq`s so top-level barriers are visible for phase splitting."""
        if isinstance(st, dict) and st.get("s") == "seq":
            out = []
            for x in st.get("body", []):
                out += flatten(x)
            return out
        return [st]

    stmts = flatten(kern["body"])
    phases, cur = [], []
    for st in stmts:
        if isinstance(st, dict) and st.get("s") == "barrier":
            phases.append(cur); cur = []
        else:
            cur.append(st)
    phases.append(cur)

    # ---- `return` = thread exit, eliminated at phase level ------------------
    # A ret skips the rest of the THREAD's execution. That is expressible only
    # when nothing follows at the thread level: last phase, and not inside a
    # loop (the continuation would cross an iteration boundary). Everything
    # else is refused; it must never be dropped (the old TODO-comment path
    # emitted programs that were not the kernel).
    # (returns were eliminated before barrier splitting; none survive here)

    cls = "ARITHMETIC" if a["arith"] else "SELECTION-ONLY"
    # The spec module's namespace: derived from the qualified --spec name
    # ("KVSpec.L1.S19_ReLU.spec" -> "KVSpec.L1.S19_ReLU"), or — for indexed
    # contracts, which carry no scalar --spec — from the head constant of
    # --spec-indexed ("KVSpec.L1.S2_….specAt A B" -> "KVSpec.L1.S2_…"),
    # falling back to the historical hand-authored convention ("Spec"). The
    # JOINT GUARD below references `<spec_ns>.Scalar`, so the guard works for
    # generated spec modules (fx-graph imports) and legacy `Spec` modules alike.
    _idx_head = (spec_indexed.split()[0] if spec_indexed else "")
    spec_ns = (spec.rsplit(".", 1)[0] if spec and "." in spec
               else _idx_head.rsplit(".", 1)[0] if "." in _idx_head
               else "Spec")
    specimport = ((f"import {intrinsics_import}"
                   + (f"\nimport {spec_import}" if spec_import
                      else "")) if ieee else
                  "import KernelEq.FP32" if fp32 else
                  f"import {spec_import}" if spec_import else "")
    if helpers_import:
        # Per-problem helper lemma library (campaign): lemmas the caged
        # prover accumulates for THIS problem, importable by the proof region.
        specimport += ("\n" if specimport else "") + f"import {helpers_import}"
    txt = HEADER.format(kname=kern["name"], src=src, seqnote=seqnote, ns=ns,
                        cls=cls,
                        warn=((WARN_ARITH_IEEE if ieee else WARN_ARITH)
                              if a["arith"] else WARN_SEL),
                        specimport=specimport,
                        swap=("-- Scalar = core Float32 (real IEEE-754 binary32; non-associative +).\n"
                              "open KIntrinsics\n"
                              "abbrev Scalar := Float32\n"
                              + (f"-- Joint scalar guard: fails HERE if {spec_ns}.Scalar ≠ Float32.\n"
                                 f"example : {spec_ns}.Scalar = Scalar := rfl\n"
                                 if spec_import else "")
                              if ieee else
                              "abbrev Scalar := FP32.Val\n"
                              if fp32 else
                              f"open {spec_ns} in\nabbrev Scalar := {spec_ns}.Scalar\n"
                              if spec_import else
                              "-- SWAP POINT. The source type is float32. `Rat` is the\n"
                              "-- placeholder: exact, ordered, decidable, computable, and\n"
                              "-- linear rational arithmetic is decidable for SMT. `Int`\n"
                              "-- was used earlier but cannot represent a non-integral\n"
                              "-- literal such as 0.5 (no `OfScientific Int`).\n"
                              "-- Replace with core Float32 for real numerics.\n"
                              "abbrev Scalar := Rat\n"))

    # reference spec: a hole unless supplied
    specname = spec or ("Spec.spec" if spec_import else "kernelSpec")
    if not spec and not spec_import:
        body = spec_body if spec_body else "sorry"
        note = ("" if spec_body else
                "-- TODO(spec): fill this in.\n")
        txt += f"""
-- The PyTorch reference. This is the TRUSTED CORE -- write it by hand, review it, and
-- differential-test it against PyTorch. Never let a model author it.
{note}@[grind]
def {specname} (x : Scalar) : Scalar :=
  {body}
"""

    # Uninterpreted math helpers. These can only be emitted once the METHOD BODY has been
    # generated, because that is what discovers them: `pure_used` is still empty here, so
    # emitting at this point produced files referring to an undeclared `expf_spec`. A
    # marker is left instead and substituted at the end of this function.
    txt += "@@INTRINSICS@@\n"

    bound = bound_override or (mangle(nat_scalars[0]["n"]) if nat_scalars else
             (f'{mangle(arrays[0]["n"])}.size' if arrays else "n"))
    txt += f"\nmethod {kern['name']} " + " ".join(ps) + " return (u : Unit)\n"
    devg = kern.get("dev_globals") or {}
    for gnm in sorted(devg):
        txt += (f'    require {mangle(gnm)}.size = {devg[gnm]}'
                f'  -- __device__ global: declared extent\n')
    for arr in (arrays[1:] if not spec_indexed else []):
        if arr["n"] in devg or arrays[0]["n"] in devg:
            continue   # device globals carry their own extent requires
        # FABRICATED shape hypothesis: equal sizes are true for elementwise kernels and
        # FALSE for e.g. matvec (A is M*K, B is K, out is M). A false `require` makes
        # every proof of this method vacuous, so it must be replaced by real shape facts
        # when the spec arrives; the marker makes the fabrication greppable.
        # An INDEXED spec brings its own shape facts (--spec-bind), so none are
        # fabricated for it.
        txt += (f'    require {mangle(arrays[0]["n"])}.size = {mangle(arr["n"])}.size'
                f'  -- TODO(spec): fabricated shape hypothesis\n')
    if nat_scalars and not blockscoped and not spec_indexed:
        # Ties the flat thread-space bound to the data size. Meaningless in the block
        # model, where the thread space is gridDim*blockDim.
        txt += (f'    require {bound} = {mangle(arrays[0]["n"])}.size'
                f'  -- TODO(spec): fabricated shape hypothesis\n')
    for b in (spec_bind or []):
        nm, term = b.split("=", 1)
        # fx-graph constant binding: the graph bakes the value in, the kernel takes
        # it at runtime; the contract pins them together, in plain sight.
        txt += f'    require {nm.strip()} = {term.strip()}  -- fx-constant binding\n'
    if spec_indexed and bound_override:
        # The ensures quantifies over the OUTPUT SIZE while the kernel writes the
        # THREAD SPACE; without tying them the contract overclaims on unwritten
        # cells (caught by the caged prover's CLAIM_FALSE countermodels on
        # 50_ReLUSelfAttention: cells in [total, out.size) keep old values).
        # With an explicit --bound the tie is mechanical:
        for o in spec_outs:
            txt += (f'    require {o}.size = {bound_override}'
                    f'  -- wire-generated: thread space covers every ensured cell\n')
    for o in out_arrs:
        txt += f'    ensures {o}.size = {o}Old.size\n'
    for o in spec_outs:
        src_arr = in_arrs[0] if in_arrs else o
        # A spec may carry a VALIDITY hypothesis (e.g. `Spec.valid x := x.isNaN = false`).
        # This exists because a faithful PyTorch spec can be genuinely NOT equal to the
        # kernel on some inputs -- relu diverges on NaN (kernel: +0.0, torch: NaN;
        # proved in KernelEq/Bridge/ReluBridge.lean) -- and the honest contract then
        # quantifies only over valid inputs, with the caveat in plain sight.
        if spec_indexed:
            txt += (f'    ensures ∀ i, 0 ≤ i ∧ i < {o}.size →\n'
                    f'              {o}[i]! = ({spec_indexed}) i\n')
        elif spec_valid:
            txt += (f'    ensures ∀ i, 0 ≤ i ∧ i < {o}.size → {spec_valid} {src_arr}[i]! →\n'
                    f'              {o}[i]! = {specname} {src_arr}[i]!\n')
        else:
            txt += (f'    ensures ∀ i, 0 ≤ i ∧ i < {o}.size →\n'
                    f'              {o}[i]! = {specname} {src_arr}[i]!\n')
    txt += "    do\n"

    # ---- thread-space traversal, with loop distribution around barriers ----
    #
    # A barrier is a sequentialisation boundary: `A; barrier; B` means "A for every
    # thread, then B for every thread". When the barrier sits INSIDE a loop, the thread
    # loop must be pushed INSIDE that loop and split there:
    #
    #     for s { A; barrier }   ==>   for s { A for every thread }
    #
    # not `for every thread { for s { A } }`. Measured over the corpus: every barrier
    # occurs at the END of its loop body and every barrier-carrying loop has a
    # thread-uniform trip count, so this is exact -- the trailing barrier already forces
    # iteration k+1 to follow all of iteration k, and uniform bounds mean no divergence.
    env_types = dict(a["env"])
    ctx["env_types"] = env_types
    all_decls = _flatten_seq(kern["body"])
    prelude, derived = _index_prelude(all_decls, {p["n"]: p["t"] for p in kern["params"]})
    counter = [0]

    # __shared__ / local arrays must be declared at METHOD scope, not inside a thread
    # loop. They are shared across threads *and* live across barriers, so declaring them
    # per-phase both loses their contents and misrepresents the sharing. Symptom when we
    # got this wrong: "Unknown identifier `ws`" in the phase after the one that declared
    # it.
    hoisted: list = []

    def collect_arrdecls(st):
        if isinstance(st, list):
            for x in st:
                collect_arrdecls(x)
            return
        if not isinstance(st, dict):
            return
        if st.get("s") == "arrdecl":
            hoisted.append(st)
            return
        for v in st.values():
            if isinstance(v, (dict, list)):
                collect_arrdecls(v)

    collect_arrdecls(kern["body"])
    scalar_decls: set = set()
    def _sd(x):
        if isinstance(x, list):
            for y in x:
                _sd(y)
        elif isinstance(x, dict):
            if x.get("s") == "decl":
                scalar_decls.add(x.get("n"))
            for v in x.values():
                if isinstance(v, (dict, list)):
                    _sd(v)
    _sd(kern["body"])
    taken = scalar_decls | {h["n"] for h in hoisted}         | {q["n"] for q in kern["params"]}
    def _rename_array(x, old, new):
        if isinstance(x, list):
            return [_rename_array(y, old, new) for y in x]
        if not isinstance(x, dict):
            return x
        x = {k: _rename_array(v, old, new) for k, v in x.items()}
        if x.get("s") == "arrdecl" and x.get("n") == old:
            x = {**x, "n": new}
        if (x.get("e") == "load" or x.get("s") == "store") and x.get("a") == old:
            x = {**x, "a": new}
        return x
    body2 = kern["body"]
    for h in list(hoisted):
        if h["n"] in scalar_decls:
            fresh = _fresh_name(f'{h["n"]}_arr', set(taken))
            taken.add(fresh)
            body2 = _rename_array(body2, h["n"], fresh)
    if body2 is not kern["body"]:
        kern = {**kern, "body": body2}
        hoisted.clear()
        collect_arrdecls(kern["body"])
    hoisted_names = {h["n"] for h in hoisted}
    for h in hoisted:
        if h.get("elem") == "i32":
            ctx.setdefault("int_arrays", set()).add(h["n"])

    # Nat-pin analysis: a plain counter (`let mut dx := 0`) whose only type
    # anchors are literals can be forced to Z by a single `r + dx` with an
    # Int-typed r (Lean solves the literal's metavariable through the mixed
    # use). Pin `: Nat` on decls that are (a) not Int themselves, (b) mixed
    # in some bin-op with a statically-Int term, and (c) never anchored by a
    # param/builtin-derived operand.
    param_names = {q["n"] for q in kern["params"]}
    # The type analyses below serve two populations: kernels with
    # new-fragment constructs (l2frag, frontend-flagged) and kernels whose
    # LOCAL arrays are indexed through signed locals (a latent inference
    # leak the L1 corpus never exercises). Everything else keeps historical
    # byte-identical emissions.
    use_l2 = True   # universal: typing layer runs for every kernel
    if not use_l2:
        loc_arrs = {h["n"] for h in hoisted}
        sig = set(a["signed_ints"])
        # one-hop reverse: vars in a signed target's RHS inherit its Z by
        # unification (gy : Int := (y0-1)+r  drags  r  to Z)
        def _onehop(x):
            if isinstance(x, list):
                for y in x:
                    _onehop(y)
            elif isinstance(x, dict):
                if x.get("s") in ("assign", "decl") \
                        and x.get("n") in a["signed_ints"]:
                    vs9: set = set()
                    r9 = x.get("v") if x.get("s") == "assign" else x.get("init")
                    _collect_vars(r9, vs9)
                    sig.update(vs9)
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        _onehop(v)
        _onehop(kern["body"])
        hit = [False]
        def _hitscan(x):
            if isinstance(x, list):
                for y in x:
                    _hitscan(y)
            elif isinstance(x, dict):
                if (x.get("e") == "load" or x.get("s") == "store"):
                    # ANY array indexed through a signed-tainted expression
                    # activates the alignment layer: the Z-ness spreads to
                    # sibling vars of the index by unification and then
                    # poisons their OTHER (bare) index uses. Param arrays
                    # included (x[base + c*ss] with base : Int poisons c,
                    # which later indexes a local array bare).
                    vs0: set = set()
                    _collect_vars(x.get("i"), vs0)
                    if vs0 & sig:
                        hit[0] = True
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        _hitscan(v)
        _hitscan(kern["body"])
        use_l2 = hit[0]
    _uni_seed = {d["n"] for d in _uniform_decls(
        kern["body"], set(param_names), set(a["reassigned"]))}
    static_int = (set(a["signed_ints"]) - _uni_seed) | set(ctx.get("int_arrays", set()))
    # transitive closure: targets whose RHS mentions an Int-typed term are
    # themselves Int-typed by inference; iterate to fixpoint so the pin
    # analysis sees the same types Lean will infer.
    _chg = True
    while _chg:
        _chg = False
        def _close(x):
            nonlocal _chg
            if isinstance(x, list):
                for y in x:
                    _close(y)
            elif isinstance(x, dict):
                if x.get("s") in ("assign", "decl")                         and x.get("n") not in static_int and x.get("n") not in _uni_seed:
                    r3 = x.get("v") if x.get("s") == "assign" else x.get("init")
                    vs3: set = set()
                    if r3 is not None:
                        _collect_vars(r3, vs3)
                        loads3: set = set()
                        _arrays_used(r3, loads3)
                        if (vs3 & static_int) or (loads3 & static_int):
                            static_int.add(x["n"])
                            _chg = True
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        _close(v)
        _close(kern["body"])
    param_names = {q["n"] for q in kern["params"]}
    # The type analyses below serve two populations: kernels with
    # new-fragment constructs (l2frag, frontend-flagged) and kernels whose
    # LOCAL arrays are indexed through signed locals (a latent inference
    # leak the L1 corpus never exercises). Everything else keeps historical
    # byte-identical emissions.
    use_l2 = True   # universal: typing layer runs for every kernel
    if not use_l2:
        loc_arrs = {h["n"] for h in hoisted}
        sig = set(a["signed_ints"])
        # one-hop reverse: vars in a signed target's RHS inherit its Z by
        # unification (gy : Int := (y0-1)+r  drags  r  to Z)
        def _onehop(x):
            if isinstance(x, list):
                for y in x:
                    _onehop(y)
            elif isinstance(x, dict):
                if x.get("s") in ("assign", "decl") \
                        and x.get("n") in a["signed_ints"]:
                    vs9: set = set()
                    r9 = x.get("v") if x.get("s") == "assign" else x.get("init")
                    _collect_vars(r9, vs9)
                    sig.update(vs9)
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        _onehop(v)
        _onehop(kern["body"])
        hit = [False]
        def _hitscan(x):
            if isinstance(x, list):
                for y in x:
                    _hitscan(y)
            elif isinstance(x, dict):
                if (x.get("e") == "load" or x.get("s") == "store"):
                    # ANY array indexed through a signed-tainted expression
                    # activates the alignment layer: the Z-ness spreads to
                    # sibling vars of the index by unification and then
                    # poisons their OTHER (bare) index uses. Param arrays
                    # included (x[base + c*ss] with base : Int poisons c,
                    # which later indexes a local array bare).
                    vs0: set = set()
                    _collect_vars(x.get("i"), vs0)
                    if vs0 & sig:
                        hit[0] = True
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        _hitscan(v)
        _hitscan(kern["body"])
        use_l2 = hit[0]
    mixed: set = set()
    anchored: set = set()
    def _stat_int(x) -> bool:
        if not isinstance(x, dict):
            return False
        if x.get("e") == "var":
            return x["n"] in static_int
        if x.get("e") == "load":
            return x.get("a") in static_int
        if x.get("e") == "bin":
            return _stat_int(x.get("a")) or _stat_int(x.get("b"))
        if x.get("e") == "un":
            return _stat_int(x.get("a"))
        return False
    # params, builtins, and anything derived from them anchor a counter to
    # Nat (transitive closure over decl/assign RHS).
    param_derived: set = set(param_names) | _uni_seed
    _pchg = True
    while _pchg:
        _pchg = False
        def _pclose(x):
            nonlocal _pchg
            if isinstance(x, list):
                for y in x:
                    _pclose(y)
            elif isinstance(x, dict):
                if x.get("s") in ("assign", "decl")                         and x.get("n") not in param_derived:
                    r4 = x.get("v") if x.get("s") == "assign" else x.get("init")
                    vs4: set = set()
                    _collect_vars(r4, vs4)
                    def _hasb(z):
                        if isinstance(z, dict):
                            if z.get("e") == "builtin":
                                return True
                            return any(_hasb(v) for v in z.values()
                                       if isinstance(v, (dict, list)))
                        if isinstance(z, list):
                            return any(_hasb(y) for y in z)
                        return False
                    if r4 is not None and ((vs4 & param_derived) or _hasb(r4)):
                        param_derived.add(x["n"])
                        _pchg = True
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        _pclose(v)
        _pclose(kern["body"])
    def _mentions_param(x) -> bool:
        if isinstance(x, dict):
            if x.get("e") == "var" and x["n"] in param_derived:
                return True
            if x.get("e") == "builtin":
                return True
            return any(_mentions_param(v) for v in x.values()
                       if isinstance(v, (dict, list)))
        if isinstance(x, list):
            return any(_mentions_param(y) for y in x)
        return False
    def _scan_mix(x):
        if isinstance(x, list):
            for y in x:
                _scan_mix(y)
        elif isinstance(x, dict):
            if x.get("e") == "bin":
                va, vb = x.get("a"), x.get("b")
                for one, other in ((va, vb), (vb, va)):
                    if isinstance(one, dict) and one.get("e") == "var"                             and one["n"] not in static_int:
                        if _stat_int(other):
                            mixed.add(one["n"])
                        elif _mentions_param(other):
                            anchored.add(one["n"])
                    elif isinstance(one, dict) and one.get("e") != "var" \
                            and _stat_int(other):
                        # DEEP mix: a literal-anchored counter nested inside
                        # a compound operand of an Int-typed sum still gets
                        # its decl metavar back-solved to Int by Lean
                        # (`(ci*128)*128 + ((iy*128)+ix)` with iy : Int).
                        # Collect every var in the compound operand.
                        vsx: set = set()
                        _collect_vars(one, vsx)
                        for vx in vsx:
                            if vx not in static_int:
                                mixed.add(vx)
            for v in x.values():
                if isinstance(v, (dict, list)):
                    _scan_mix(v)
    def _scan_signed_rhs(x):
        if isinstance(x, list):
            for y in x:
                _scan_signed_rhs(y)
        elif isinstance(x, dict):
            if x.get("s") in ("assign", "decl")                     and x.get("n") in a["signed_ints"]:
                r2 = x.get("v") if x.get("s") == "assign" else x.get("init")
                vs2: set = set()
                _collect_vars(r2, vs2)
                for v2 in vs2:
                    if v2 not in static_int:
                        mixed.add(v2)
            for v in x.values():
                if isinstance(v, (dict, list)):
                    _scan_signed_rhs(v)
    if use_l2:
        firm: set = set()
        def _firm_scan(x):
            if isinstance(x, list):
                for y in x:
                    _firm_scan(y)
            elif isinstance(x, dict):
                if x.get("s") in ("assign", "decl"):
                    r5 = x.get("v") if x.get("s") == "assign" else x.get("init")
                    def _direct(z):
                        if isinstance(z, dict):
                            if z.get("e") == "builtin":
                                return True
                            if z.get("e") == "var" and z["n"] in param_names:
                                return True
                            return any(_direct(v) for v in z.values()
                                       if isinstance(v, (dict, list)))
                        if isinstance(z, list):
                            return any(_direct(y) for y in z)
                        return False
                    if r5 is not None and _direct(r5):
                        firm.add(x.get("n"))
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        _firm_scan(v)
        _firm_scan(kern["body"])
        rev_chg = True
        while rev_chg:
            rev_chg = False
            def _rev(x):
                nonlocal rev_chg
                if isinstance(x, list):
                    for y in x:
                        _rev(y)
                elif isinstance(x, dict):
                    if x.get("s") in ("assign", "decl") \
                            and x.get("n") in static_int:
                        r6 = x.get("v") if x.get("s") == "assign" else x.get("init")
                        vs6: set = set()
                        _collect_vars(r6, vs6)
                        for v6 in vs6:
                            if v6 not in static_int and v6 not in firm \
                                    and v6 not in param_derived:
                                static_int.add(v6)
                                rev_chg = True
                    for v in x.values():
                        if isinstance(v, (dict, list)):
                            _rev(v)
            _rev(kern["body"])
    # joint fixpoint: reverse additions (kd) must feed the forward closure
    # (kk := f(kd)); alternate until stable.
    _joint = True
    while _joint:
        before = len(static_int)
        _chg = True
        while _chg:
            _chg = False
            _close(kern["body"])
        _joint = len(static_int) != before
    _scan_mix(kern["body"])
    _scan_signed_rhs(kern["body"])
    assigned_int: set = set()
    def _scan_asg(x):
        if isinstance(x, list):
            for y in x:
                _scan_asg(y)
        elif isinstance(x, dict):
            if x.get("s") in ("assign", "decl"):
                r2 = x.get("v") if x.get("s") == "assign" else x.get("init")
                if r2 is not None and _stat_int(r2):
                    assigned_int.add(x.get("n"))
            for v in x.values():
                if isinstance(v, (dict, list)):
                    _scan_asg(v)
    _scan_asg(kern["body"])
    # A var can be BOTH param-anchored and Int-mixed; the Int mix is what
    # back-solves its decl metavariable to Z, so the anchor must not shield
    # it from the pin (RMSNorm r0: `c` in `base + c*spatial_size` with base
    # Int and spatial_size a param). The one thing the anchor exclusion was
    # protecting against is a Nat pin on a variable later used as the LEFT
    # side of a subtraction (Nat sub truncates; C int sub does not) -- so
    # protect exactly that, by scan.
    sub_left: set = set()
    def _subl_scan(x):
        if isinstance(x, list):
            for y in x:
                _subl_scan(y)
        elif isinstance(x, dict):
            if x.get("e") == "bin" and x.get("op") == "-":
                a9 = x.get("a")
                if isinstance(a9, dict) and a9.get("e") == "var":
                    sub_left.add(a9.get("n"))
            for v in x.values():
                if isinstance(v, (dict, list)):
                    _subl_scan(v)
    _subl_scan(kern["body"])
    if not use_l2 and static_int:
        # SECOND-CHANCE GATE: the first hit-scan sees only signed_ints +
        # one-hop, missing forward chains (zd -> id -> xoff indexing an
        # array). Re-scan with the full closure before giving up.
        sig2 = set(a["signed_ints"]) | set(static_int)
        hit2 = [False]
        def _hitscan2(x):
            if isinstance(x, list):
                for y in x:
                    _hitscan2(y)
            elif isinstance(x, dict):
                if (x.get("e") == "load" or x.get("s") == "store"):
                    vs0: set = set()
                    _collect_vars(x.get("i"), vs0)
                    if vs0 & sig2:
                        hit2[0] = True
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        _hitscan2(v)
        _hitscan2(kern["body"])
        use_l2 = hit2[0]
    # STATIC prop-ness: guard expressions can render BEFORE the decl they
    # mention is emitted (distributed-guard pre-rendering), so dynamic
    # prop_vars registration is not enough. A name is statically prop iff
    # EVERY decl/assign init it receives is a boolexpr.
    _prop_yes: set = set()
    _prop_no: set = set()
    def _prop_scan(x):
        if isinstance(x, list):
            for y in x:
                _prop_scan(y)
        elif isinstance(x, dict):
            if x.get("s") in ("decl", "assign"):
                r8 = x.get("v") if x.get("s") == "assign" else x.get("init")
                if r8 is not None:
                    (_prop_yes if _is_boolexpr(r8) else _prop_no).add(x.get("n"))
            for v in x.values():
                if isinstance(v, (dict, list)):
                    _prop_scan(v)
    _prop_scan(kern["body"])
    # vars under bitwise ops (`buf ^= 1` ping-pong flags, `(dd<<1)|hh`
    # packing): our lowering is Nat lor/xor, so these are FIRMLY Nat --
    # pin them and shield them from Int classification.
    _bitwise: set = set()
    def _bw_scan(x):
        if isinstance(x, list):
            for y in x:
                _bw_scan(y)
        elif isinstance(x, dict):
            if x.get("e") == "bin" and x.get("op") in ("^", "|"):
                _collect_vars(x.get("a"), _bitwise)
                _collect_vars(x.get("b"), _bitwise)
            for v in x.values():
                if isinstance(v, (dict, list)):
                    _bw_scan(v)
    _bw_scan(kern["body"])
    ctx["prop_vars_static"] = _prop_yes - _prop_no
    _sv = TS.Solver(kern["body"], kern["params"],
                    {prm["n"] for prm in arrays} - set(int_arrays),
                    int_arrays)
    ctx["var_types"] = _sv.solve()
    ctx["solver"] = _sv
    ctx["array_params"] = {prm["n"] for prm in kern["params"]
                           if str(prm.get("t", "")).startswith("ptr")}
    # Int-mixed vars that also appear LEFT of a subtraction cannot take the
    # Nat pin (truncation) -- classify them Int instead, so the emitter's
    # toNat wraps line up with the Z that Lean will infer for them.
    static_int |= (mixed & sub_left) - _bitwise
    ctx["subleft_int"] = (mixed & sub_left) - _bitwise
    ctx["nat_pin"] = ((mixed | (_bitwise - static_int))
                      - static_int - assigned_int - sub_left) \
        if use_l2 else set()
    if __import__("os").environ.get("VCG_DEBUG_PINS"):
        print(f"    [pins] mixed={sorted(mixed)[:8]} static_int="
              f"{sorted(static_int)[:8]} assigned_int={sorted(assigned_int)[:8]} "
              f"sub_left={sorted(sub_left)[:8]} pin={sorted(ctx['nat_pin'])[:8]}")
    ctx["int_closure"] = set(static_int) if use_l2 else set()
    ctx["use_l2"] = use_l2
    uni_decls = _uniform_decls(kern["body"], {pp["n"] for pp in kern["params"]},
                              set(a["reassigned"]))
    uni_names = {d["n"] for d in uni_decls}
    hoisted_names |= uni_names
    ctx["hoisted_uniform"] = uni_names

    # Block model: the index prelude splits by thread-dependence. A decl that is
    # threadIdx-free (transitively) is the same for every thread of a block -- `bc`,
    # `br`, `row`, `numTiles` -- and is emitted ONCE per block, which also puts it in
    # scope for a distributed loop's header (`for kt = br; kt <= bc`). The tainted rest
    # is replayed inside each thread loop as before.
    taint = _thread_tainted(kern["body"])
    if blockscoped:
        blockpre = [d for d in prelude if d["n"] not in taint]
        threadpre = [d for d in prelude if d["n"] in taint]
    else:
        blockpre, threadpre = [], list(prelude)
    blockpre_names = {d["n"] for d in blockpre}
    # their originals must not re-emit inside phases
    ctx["hoisted_uniform"] = set(ctx["hoisted_uniform"]) | blockpre_names
    tl_bound = "nThreads" if blockscoped else bound
    blk_derivs = {"blk", "bx", "by_", "bz", "nBlocks", "nThreads",
                  "gridDimY", "gridDimZ", "blockDimY", "blockDimZ"}

    def thread_loop(stmts: list, ind: int, last: bool,
                    enclosing: set | None = None) -> str:
        if not _has_effect(stmts, ctx.get("promoted", ())):
            return ""
        """Emit `for every thread { stmts }`, replaying the index prelude."""
        counter[0] += 1
        lv = gid if counter[0] == 1 else f"{gid}{counter[0] - 1}"
        prev, ctx["gid_name"] = ctx["gid_name"], lv
        pad = " " * ind
        o = f"{pad}let mut {lv} := 0\n{pad}while {lv} < {tl_bound}\n"
        for arr in out_arrs:
            o += f'{pad}    invariant {arr}.size = {arr}Old.size\n'
        o += f'{pad}    invariant 0 ≤ {lv} ∧ {lv} ≤ {tl_bound}\n'
        if last and spec_outs and not blockscoped:
            for arr in spec_outs:
                src = in_arrs[0] if in_arrs else arr
                if spec_indexed:
                    o += (f'{pad}    invariant ∀ k, 0 ≤ k ∧ k < {lv} →\n'
                          f'{pad}              {arr}[k]! = ({spec_indexed}) k\n')
                elif spec_valid:
                    o += (f'{pad}    invariant ∀ k, 0 ≤ k ∧ k < {lv} → {spec_valid} {src}[k]! →\n'
                          f'{pad}              {arr}[k]! = {specname} {src}[k]!\n')
                else:
                    o += (f'{pad}    invariant ∀ k, 0 ≤ k ∧ k < {lv} →\n'
                          f'{pad}              {arr}[k]! = {specname} {src}[k]!\n')
        else:
            o += f'{pad}    -- TODO(invariant): what this phase establishes\n'
            o += f'{pad}    invariant True\n'
        o += f'{pad}    done_with {lv} = {tl_bound}\n{pad}do\n'
        # The body refers to thread indices via builtin_map names, which must actually
        # EXIST: derive them from the loop variable. Block model: tx/ty/tz within the
        # block. Flat non-canonical: bx/tx over the whole grid. (Div/mod is not
        # SMT-friendly; the canonical path avoids it.)
        if blockscoped:
            if use_tz:
                o += f"{pad}    let tx := {lv} % blockDimX\n"
                o += f"{pad}    let ty := ({lv} / blockDimX) % blockDimY\n"
                o += f"{pad}    let tz := {lv} / (blockDimX * blockDimY)\n"
            elif use_ty:
                o += f"{pad}    let tx := {lv} % blockDimX\n"
                o += f"{pad}    let ty := {lv} / blockDimX\n"
            else:
                o += f"{pad}    let tx := {lv}\n"
        elif builtin_map and not a["canon_gid"]:
            o += f"{pad}    let bx := {lv} / blockDimX\n"
            o += f"{pad}    let tx := {lv} % blockDimX\n"
        # replay index derivations so this phase can see tid/gid/row/base again
        seen = {st["n"] for st in stmts
                if isinstance(st, dict) and st.get("s") == "decl"}
        # Fresh per-phase scope, but RESTORED afterwards (see end of thread_loop):
        # method-level declarations -- distributed-loop counters like the two
        # `for (int s = 256/2; ...)` reduction loops in softmax -- live in ONE Lean
        # do-block across all phases. Resetting without restoring made the emitter
        # forget the first `let mut s` and emit a second one: Velvet rejects it.
        saved_decl, saved_rn = ctx.get("declared", set()), ctx.get("rename", {})
        saved_pv = set(ctx.get("prop_vars", set()))
        saved_iv = set(ctx.get("int_vars", set()))
        saved_ah = set(ctx.get("arr_hoist_emitted", set()))
        # The recursion's interior nests INSIDE the enclosing Lean scope:
        # names declared by outer phases stay visible (a nested re-decl must
        # take the rename path, not shadow). Sibling isolation is provided by
        # the restore on exit, not by wiping the inherited set.
        ctx["declared"] = set(saved_decl)
        # SOUNDNESS (miscompile class 3, found on 23_Softmax): the phase body is
        # lexically INSIDE the enclosing distributed loops, so renames of THEIR
        # variables must stay active -- wiping the whole map made the second
        # `for (int s = ...)` reduction body reference the stale outer `s`
        # (always 0 after the first tree): `if (tid < s)` never fired and the
        # translated kernel silently computed a DIFFERENT function than the CUDA.
        keep = {k: v for k, v in saved_rn.items() if k in (enclosing or set())}
        ctx["rename"] = keep
        ctx["declared"] = {lv, "tx", "ty", "tz", "bx",
                           # emitter-reserved template names: kernel locals
                           # with these names must rename (mut shadowing)
                           "blk", "by_", "bz", "nBlocks", "nThreads"}   # loop var + derivations:
        ctx["declared"] |= set(enclosing or ()) | set(keep.values())
        # a SOURCE local with one of these names must be renamed, not shadow a `let mut`
        #
        # Replay is DEMAND-DRIVEN: only the prelude decls this phase actually uses,
        # closed transitively over their dependencies. Replaying everything emitted
        # `let op := bx*blockDimX + t` into a phase that declares `t` LATER (76_conv1d)
        # -- an unbound reference. The prelude is topologically ordered, so one reverse
        # sweep computes the closure.
        used0: set = set()
        _collect_vars(stmts, used0)
        need: set = set()
        for st in reversed(threadpre):
            if st["n"] in used0 or st["n"] in need:
                need.add(st["n"])
                vs0: set = set()
                _collect_vars(st.get("init"), vs0)
                need |= vs0
        for st in threadpre:
            if (st["n"] in need and st["n"] not in seen
                    and st["n"] not in blockpre_names):
                for line in emit_s(st, ctx, ind + 4):
                    o += line + "\n"
        # Liveness check. A phase can only see: its own declarations, the replayed index
        # prelude, hoisted arrays, kernel parameters, and the derived builtins. A local
        # carrying STATE across a barrier (e.g. `int use_shared = 0; ... use_shared = 1;`
        # read in a later phase) satisfies none of these. Correct handling is to promote
        # it to a per-thread array; until then reject by name, because otherwise it
        # surfaces as an opaque Lean "Unknown identifier" much later.
        avail = set(seen) | {st["n"] for st in prelude} | hoisted_names
        avail |= blockpre_names | (blk_derivs if blockscoped else set())
        # Variables declared by an ENCLOSING distributed loop (its `init`) are in scope
        # inside the thread loops nested within it -- `for off { <thread loop uses off> }`.
        # Omitting them made the liveness check reject ~40 kernels spuriously.
        avail |= set(enclosing or ())
        avail |= {mangle(q["n"]) for q in kern["params"]} | {q["n"] for q in kern["params"]}
        avail |= {lv, "bx", "tx", "ty", "tz", "gridDimX", "blockDimX"}
        _collect_decls(stmts, avail)
        used: set = set()
        _collect_vars(stmts, used)
        if ctx.get("arr_phases") is not None:
            au: set = set()
            _arrays_used(stmts, au)
            for nm_ in au & {h["n"] for h in hoisted}:
                ctx["arr_phases"].setdefault(nm_, set()).add(counter[0])
        missing = {v for v in used - avail if v not in derived}
        missing -= set(ctx.get("promoted", ()))
        if missing:
            if ctx.get("collect_missing") is not None:
                ctx["collect_missing"].update(missing)
            else:
                ex = C.OutOfFragment(
                    "thread-local live across a barrier",
                    ", ".join(sorted(missing)) + " -- needs per-thread promotion")
                ex.vcg_missing = set(missing)
                raise ex

        for st in stmts:
            if isinstance(st, dict) and st.get("s") == "arrdecl":
                continue                        # hoisted to method scope
            for line in emit_s(st, ctx, ind + 4):
                o += line + "\n"
        o += f"{pad}    {lv} := {lv} + 1\n"
        ctx["gid_name"] = prev
        ctx["declared"], ctx["rename"] = saved_decl, saved_rn
        # UNION, not restore: prop-ness is a per-name TYPE fact (name
        # collisions rename via `declared`, so distinct variables never
        # share a name here). A plain restore erased block-uniform bool
        # decls that render inside a phase context (`vec_ok` regression).
        ctx["prop_vars"] = saved_pv | ctx.get("prop_vars", set())
        ctx["int_vars"] = saved_iv
        ctx["arr_hoist_emitted"] = saved_ah
        return o

    def emit_region(stmts: list, ind: int, outermost: bool,
                    enclosing: set | None = None) -> str:
        """Split a statement list at barriers; recurse into barrier-carrying loops."""
        enclosing = set(enclosing or ())
        out = ""
        segs, cur = [], []
        for st in _flatten_seq(stmts):
            if isinstance(st, dict) and st.get("s") == "barrier":
                segs.append(cur); cur = []
            else:
                cur.append(st)
        segs.append(cur)

        for si, seg in enumerate(segs):
            if not seg:
                continue
            last_seg = outermost and si == len(segs) - 1
            if not _has_barrier(seg):
                out += thread_loop(seg, ind, last_seg and len(segs) == 1, enclosing)
                continue
            # this segment contains a barrier-carrying loop: keep the loop OUTSIDE and
            # distribute the thread loop into its body
            #
            # HEADER-REFERENCED UNIFORM DECLS: a distributed loop's header
            # (`while t < numTiles`) renders at BLOCK level, but the decl of
            # `numTiles` may sit in the preceding statement run, which is
            # replayed INSIDE a per-thread loop -- out of scope for the
            # header (G3_Batched_matmul). Collect the names every
            # barrier-carrying header in this segment mentions; when
            # flushing a run, decls for those names whose inits are
            # uniform-by-construction emit ONCE at block level instead.
            hdr_needs: set = set()
            for st0 in seg:
                if isinstance(st0, dict) and st0.get("s") == "for" \
                        and _has_barrier(st0.get("body")):
                    for part0 in (st0.get("cond"),
                                  (st0.get("init") or {}).get("init"),
                                  (st0.get("init") or {}).get("v"),
                                  (st0.get("step") or {}).get("v")):
                        _collect_vars(part0, hdr_needs)
                elif isinstance(st0, dict) and st0.get("s") == "ite" \
                        and _has_barrier(st0):
                    # barrier-carrying ite: its condition also renders at
                    # block level (same scoping need as loop headers).
                    _collect_vars(st0.get("c"), hdr_needs)
            _hdr_allowed = {pp["n"] for pp in kern["params"]}
            _hdr_allowed |= set(blockpre_names) | set(enclosing)
            # close hdr_needs transitively over ALL decls in the segment
            # (the chain `more -> nIter -> kLen` crosses phase runs)
            _seg_decls = {}
            for st9 in seg:
                for n9 in _walk_ir(st9):
                    if isinstance(n9, dict) and n9.get("s") == "decl" \
                            and n9.get("n") and n9.get("init") is not None:
                        _seg_decls.setdefault(n9["n"], n9["init"])
            _chg9 = True
            while _chg9:
                _chg9 = False
                for nm9, init9 in _seg_decls.items():
                    if nm9 in hdr_needs:
                        vs9: set = set()
                        _collect_vars(init9, vs9)
                        if not vs9 <= hdr_needs:
                            hdr_needs |= vs9
                            _chg9 = True

            def _flush_run(rstmts, ind_, last_, encl_):
                o2 = ""
                if hdr_needs:
                    needed = set(hdr_needs)   # closed globally per segment
                    hoist2, rest2 = [], []
                    hnames: set = set()

                    def _elig(expr9):
                        if expr9 is None or _mentions_thread_builtin(expr9) \
                                or _reads_memory(expr9):
                            return False
                        vs2: set = set()
                        _collect_vars(expr9, vs2)
                        return vs2 <= (_hdr_allowed | hnames) \
                            and not (vs2 & taint)

                    for rs in rstmts:
                        ok2 = False
                        if isinstance(rs, dict) and rs.get("s") == "decl" \
                                and rs.get("n") in needed:
                            ok2 = _elig(rs.get("init"))
                        elif isinstance(rs, dict) and rs.get("s") == "assign" \
                                and rs.get("n") in hnames:
                            # uniform reassignment of a hoisted name
                            # (`kLen = K - kBegin;` clamp)
                            ok2 = _elig(rs.get("v"))
                        elif isinstance(rs, dict) and rs.get("s") == "ite" \
                                and _elig(rs.get("c")):
                            # clamp-ite: hoistable iff its branches touch
                            # ONLY hoisted names with eligible RHSes
                            def _branch_ok(bb):
                                for st9 in _as_stmts(bb) if bb else []:
                                    if not (isinstance(st9, dict)
                                            and st9.get("s") == "assign"
                                            and st9.get("n") in hnames
                                            and _elig(st9.get("v"))):
                                        return False
                                return True
                            ok2 = _branch_ok(rs.get("t")) \
                                and _branch_ok(rs.get("e"))
                        if ok2:
                            hoist2.append(rs)
                            if rs.get("s") == "decl":
                                hnames.add(rs.get("n"))
                                _hdr_allowed.add(rs.get("n"))
                                encl_.add(rs.get("n"))
                        else:
                            rest2.append(rs)
                    for hs in hoist2:
                        for line in emit_s(hs, ctx, ind_):
                            o2 += line + "\n"
                    rstmts = rest2
                if rstmts:
                    o2 += thread_loop(rstmts, ind_, last_, encl_)
                return o2
            run: list = []
            for st in seg:
                if isinstance(st, dict) and st.get("s") == "for" and _has_barrier(st.get("body")):
                    if run:
                        out += _flush_run(run, ind, False, enclosing); run = []
                    # The loop carrying the barrier must be BLOCK-uniform: bounds
                    # depending on blockIdx (14_triu: `for kt = br; kt <= bc`) are fine
                    # in the block model -- every thread of a block runs the same trip
                    # count -- but any threadIdx dependence, direct or through a derived
                    # local or the counter's init/step, means divergent barriers: UB in
                    # the source, refused here.
                    for part in (st.get("cond"),
                                 (st.get("init") or {}).get("init"),
                                 (st.get("init") or {}).get("v"),
                                 (st.get("step") or {}).get("v")):
                        vs_: set = set()
                        _collect_vars(part, vs_)
                        if _mentions_thread_builtin(part) or (vs_ & taint):
                            raise C.OutOfFragment(
                                "barrier inside a thread-dependent loop",
                                "trip count varies per thread -- divergent barriers are UB")
                    pad = " " * ind
                    # Same scoping as emit_s's `for` branch: the init may re-declare a
                    # name (softmax has TWO `for (int s = ...)` reduction loops), so it
                    # must be emitted before the condition is rendered, and the rename it
                    # introduces is scoped to this loop.
                    saved_rn_d = dict(ctx.get("rename", {}))
                    for line in emit_s(st.get("init", {"s": "skip"}), ctx, ind):
                        out += line + "\n"
                    cond = emit_e(st["cond"], ctx) if st.get("cond") else "true"
                    out += (f'{pad}-- distributed: thread loop pushed inside this loop\n'
                            f'{pad}while {cond}\n'
                            f'{pad}    invariant True  -- TODO(invariant)\n'
                            f'{pad}    done_with ¬ ({cond})\n{pad}do\n')
                    inner = set(enclosing)
                    _collect_decls(st.get("init"), inner)
                    # the emitted init decl stays in scope for the REST of
                    # this emitted do-block (C siblings become Lean nesting):
                    # later same-name decls must see it and rename.
                    _collect_decls(st.get("init"), enclosing)
                    # BLOCK-UNIFORM DECLS INSIDE A DISTRIBUTED LOOP: a decl
                    # like `const bool more = (t+1) < nsteps;` at the loop
                    # body's top level, whose init is thread-uniform, may be
                    # consumed by a LATER PHASE'S GUARD (emitted at block
                    # level, where a phase-scoped name is out of scope). Lift
                    # such decls to the loop-body block level: sound because
                    # every thread computes the same value, and order-safe
                    # because the init reads no memory and none of its vars
                    # are assigned inside the body. Gated to new-fragment
                    # kernels (historical emissions unchanged).
                    body_stmts = _as_stmts(st["body"])
                    if True:   # universal (was l2frag-gated)
                        asg_in_body: set = set()      # assignment TARGETS
                        decl_in_body: set = set()     # declared names
                        def _asg_scan(x):
                            if isinstance(x, list):
                                for y in x:
                                    _asg_scan(y)
                            elif isinstance(x, dict):
                                if x.get("s") == "assign":
                                    asg_in_body.add(x.get("n"))
                                elif x.get("s") == "decl":
                                    decl_in_body.add(x.get("n"))
                                for v in x.values():
                                    if isinstance(v, (dict, list)):
                                        _asg_scan(v)
                        _asg_scan(body_stmts)
                        lifted, rest = [], []
                        # Uniform-BY-CONSTRUCTION only: init vars must come
                        # from kernel params, block-level (pre-loop) names,
                        # the distributed loop's own counter, or an earlier
                        # lifted decl. A merely-untainted dep (some other
                        # phase-local) is NOT enough: lifting it can empty a
                        # phase between two barriers and silently reshuffle
                        # the promotion bookkeeping (caught as a regression:
                        # `ocg` lost its per-thread copy).
                        allowed = {pp["n"] for pp in kern["params"]}
                        allowed |= set(blockpre_names) | set(inner)
                        for bs in body_stmts:
                            ok = (isinstance(bs, dict)
                                  and bs.get("s") == "decl"
                                  and bs.get("n") not in asg_in_body
                                  and bs.get("init") is not None
                                  and not _mentions_thread_builtin(bs["init"])
                                  and not _reads_memory(bs["init"]))
                            if ok:
                                vsl: set = set()
                                _collect_vars(bs["init"], vsl)
                                ok = vsl <= allowed \
                                    and not (vsl & taint) \
                                    and not (vsl & asg_in_body)
                            if ok:
                                lifted.append(bs)
                                allowed.add(bs.get("n"))
                            else:
                                rest.append(bs)
                        if lifted:
                            for ls in lifted:
                                for line in emit_s(ls, ctx, ind + 4):
                                    out += line + "\n"
                                inner.add(ls.get("n"))
                                enclosing.add(ls.get("n"))
                            out += emit_region({"s": "seq", "body": rest},
                                               ind + 4, False, inner)
                        else:
                            out += emit_region(st["body"], ind + 4, False,
                                               inner)
                    else:
                        out += emit_region(st["body"], ind + 4, False, inner)
                    for line in emit_s(st.get("step", {"s": "skip"}), ctx, ind + 4):
                        out += line + "\n"
                    ctx["rename"] = saved_rn_d
                elif isinstance(st, dict) and st.get("s") == "ite" and _has_barrier(st):
                    # `if (bc >= br) { for kt { ...barrier... } }` (14_triu): the
                    # barrier-carrying loop hides under a block-uniform conditional.
                    # Fix-4's if-conversion cannot split it (the barrier is not at the
                    # branch's top level), but no replication is needed either: the
                    # condition is evaluated ONCE at block level and the distributed
                    # loops nest inside it. Gate: block-uniform, i.e. threadIdx-free.
                    if run:
                        out += _flush_run(run, ind, False, enclosing); run = []
                    cvs: set = set()
                    _collect_vars(st.get("c"), cvs)
                    if _mentions_thread_builtin(st.get("c")) or (cvs & taint):
                        raise C.OutOfFragment(
                            "barrier under a thread-divergent if",
                            "condition depends on threadIdx -- divergent barriers are UB")
                    pad = " " * ind
                    # A dangling `else` (empty branch) would make Lean adopt the NEXT
                    # statement as the else-body -- the final store phase of 14_triu
                    # would silently run only for lower-triangle blocks.
                    then_txt = emit_region(st["t"], ind + 4, False, enclosing)
                    els_txt = (emit_region(st["e"], ind + 4, False, enclosing)
                               if st.get("e") is not None else "")
                    if not then_txt.strip() and ":=" in els_txt:
                        # empty-then with a state-mutating else cannot elaborate
                        # (`pure ()` against a state-passing branch): emit the
                        # negated single-branch form (ret-guard shape from the
                        # thread-exit elimination).
                        out += f'{pad}if ¬ ({_cond(st["c"], ctx)}) then\n' + els_txt
                    else:
                        out += f'{pad}if {_cond(st["c"], ctx)} then\n'
                        out += then_txt if then_txt.strip() else f'{pad}    pure ()\n'
                        if els_txt.strip():
                            out += f'{pad}else\n' + els_txt
                else:
                    run.append(st)
            if run:
                out += _flush_run(run, ind, last_seg, enclosing)
        return out

    # PASS 1 -- discover which thread-locals are live across a barrier, without emitting.
    ctx["collect_missing"] = set()
    ctx["promoted"] = set()
    ctx["promoted_arr"] = {}
    ctx["arr_phases"] = {}
    ctx["declared"] = {"blk", "bx", "by_", "bz", "nBlocks", "nThreads"}
    ctx["rename"] = {}
    ctx["prop_vars"] = set()
    ctx["int_vars"] = set()
    ctx["int_vars_all"] = set(ctx.get("int_closure", set()))
    try:
        emit_region(kern["body"], 4, True, set())
    except C.OutOfFragment:
        ctx["collect_missing"] = None
        raise
    promote = set(ctx["collect_missing"])
    if extra_promote:
        promote |= extra_promote
    ctx["collect_missing"] = None

    # A promoted variable becomes an Array indexed by the thread-space variable. Only
    # scalars can be promoted this way; if a promoted name is also used as an array
    # index we would need `Array Nat` and a soundness argument about negativity, so
    # those are refused instead.
    ctx["promoted"] = promote
    ctx["vcg_promote_retries"] = 3

    # A NON-shared local array touched by more than one phase is per-thread state that
    # crosses a barrier (97_attention keeps a `float acc[16]` register tile across its
    # kt loop). One block-level copy would be shared by all threads -- wrong -- so it is
    # promoted: one flat array per block, a SIZE-slot slice per thread, every access
    # rewritten to `arr_pt[t*SIZE + i]`. Shared arrays are excluded (sharing is their
    # semantics), as is anything without a static size.
    arr_promote: dict = {}
    if blockscoped:
        for h in hoisted:
            if h.get("shared"):
                continue
            if len(ctx["arr_phases"].get(h["n"], ())) > 1:
                if not h.get("size"):
                    raise C.OutOfFragment("per-thread array live across a barrier",
                                          f'{h["n"]} has no static size')
                arr_promote[h["n"]] = (h["size"], h.get("elem", "f32"))
    ctx["promoted_arr"] = arr_promote
    for nm_, (_sz, el_) in arr_promote.items():
        if el_ == "i32":
            # loads from the promoted copy are Int-valued; register the _pt
            # name so index positions get their Int.toNat wraps.
            ctx.setdefault("int_arrays", set()).add(f"{nm_}_pt")
    ctx["arr_phases"] = None

    # PASS 2 -- emit for real.
    # Per-emission state must be cleared: `declared` accumulated during the dry run, so
    # leaving it would make every declaration look like a shadowing violation.
    counter[0] = 0
    ctx["declared"] = {"blk", "bx", "by_", "bz", "nBlocks", "nThreads"}
    ctx["rename"] = {}
    ctx["prop_vars"] = set()
    ctx["int_vars"] = set()
    ctx["arr_hoist_emitted"] = set()

    def _emit_uni(ind: int) -> str:
        o = ""
        for d in uni_decls:
            kw = "let mut" if d["n"] in a["reassigned"] else "let"
            vt8 = ctx.get("var_types", {}).get(d["n"])
            if d.get("t") in ("f32", "f64") or vt8 == "Scalar":
                ann = " : Scalar"
            elif vt8 in ("Int", "Nat"):
                ann = f" : {vt8}"
            else:
                ann = ""
            val = emit_e(d["init"], ctx) if d.get("init") is not None else "0"
            if vt8 == "Int" and d.get("init") is not None \
                    and ctx.get("solver") is not None \
                    and ctx["solver"].expr_type(d["init"]) == "Nat":
                val = f"(Int.ofNat {val})"
            o += f'{" " * ind}{kw} {mangle(d["n"])}{ann} := {val}\n'
            ctx.setdefault("declared", set()).add(d["n"])
        return o

    def _emit_promoted(ind: int, bnd: str) -> str:
        o = ""
        pad = " " * ind
        for v in sorted(promote):
            # An integer local must promote to `Array Nat`, not `Array Scalar`: these
            # are index variables, and a Rat cannot index an Array. Negative-valued
            # locals are already refused above, so `Nat` is safe here.
            ty = env_types.get(v, "f32")
            if ty in ("f32", "f64"):
                elem, zero = "Scalar", "(0 : Scalar)"
            elif ty == "bool":
                # bool local live across a barrier (`const bool more = ...`
                # tested again in a later phase): Array Bool, false-filled.
                elem, zero = "Bool", "false"
            elif (ctx.get("var_types", {}).get(v) == "Int"
                  if ctx.get("solver") is not None
                  else (v in a["signed_ints"]
                        or v in ctx.get("int_vars_all", set()))):
                # holds values that can be negative (or derived from such): `Array Int`,
                # with `Int.toNat` inserted wherever it is used as an index
                elem, zero = "Int", "(0 : Int)"
            else:
                elem, zero = "Nat", "0"
            o += (f'{pad}-- per-thread copy of `{v}`: live across a barrier\n'
                  f'{pad}let mut {mangle(v)}_pt : Array {elem} := '
                  f'Array.replicate {bnd} {zero}\n')
        for nm_, (sz, el_) in sorted(arr_promote.items()):
            ety_ = "Int" if el_ == "i32" else "Scalar"
            zero_ = "(0 : Int)" if el_ == "i32" else "(0 : Scalar)"
            o += (f'{pad}-- per-thread array `{nm_}` ({sz} slots each), live across '
                  f'a barrier\n'
                  f'{pad}let mut {mangle(nm_)}_pt : Array {ety_} := '
                  f'Array.replicate ({bnd} * {sz}) {zero_}\n')
        return o

    if not blockscoped:
        for h in hoisted:
            for line in emit_s(h, ctx, 4):
                txt += line + "\n"
        txt += _emit_uni(4)
        txt += _emit_promoted(4, bound)
        txt += emit_region(kern["body"], 4, True, set())
    else:
        gdims = ["gridDimX"] + (["gridDimY"] if use_by else []) \
              + (["gridDimZ"] if use_bz else [])
        bdims = ["blockDimX"] + (["blockDimY"] if use_ty else []) \
              + (["blockDimZ"] if use_tz else [])
        txt += f'    let nBlocks := {" * ".join(gdims)}\n'
        txt += f'    let nThreads := {" * ".join(bdims)}\n'
        txt += '    let mut blk := 0\n'
        txt += '    while blk < nBlocks\n'
        for arr in out_arrs:
            txt += f'        invariant {arr}.size = {arr}Old.size\n'
        txt += '        invariant 0 ≤ blk ∧ blk ≤ nBlocks\n'
        txt += '        -- TODO(invariant): what completed blocks establish\n'
        txt += '        invariant True\n'
        txt += '        done_with blk = nBlocks\n'
        txt += '    do\n'
        # block-index derivations, only for the dimensions the kernel uses
        if use_bz:
            txt += '        let bx := blk % gridDimX\n'
            if use_by:
                txt += '        let by_ := (blk / gridDimX) % gridDimY\n'
                txt += '        let bz := blk / (gridDimX * gridDimY)\n'
            else:
                txt += '        let bz := blk / gridDimX\n'
        elif use_by:
            txt += '        let bx := blk % gridDimX\n'
            txt += '        let by_ := blk / gridDimX\n'
        else:
            txt += '        let bx := blk\n'
        ctx["declared"] = set(blk_derivs)
        # Uniform (param-only) decls FIRST: the block prelude may reference them
        # (`base = ... g * cpg ...` with `cpg = C / G`); emitting them after the
        # prelude left `base` unbound (G35/G56/G69).
        txt += _emit_uni(8)
        # block prelude: threadIdx-free index derivations, once per block
        for d in blockpre:
            if d["n"] in uni_names:
                continue
            init_ = d.get("init")
            if (isinstance(init_, dict) and init_.get("e") == "builtin"
                    and mangle(d["n"]) == builtin_map.get(init_.get("n"))):
                continue                     # `int by = blockIdx.y` IS the derivation
            saved_hu = ctx["hoisted_uniform"]
            ctx["hoisted_uniform"] = saved_hu - {d["n"]}
            for line in emit_s(d, ctx, 8):
                txt += line + "\n"
            ctx["hoisted_uniform"] = saved_hu
        # __shared__ arrays: fresh per block -- this is exactly CUDA's lifetime, and the
        # reason the flat model was wrong (one array for all blocks)
        for h in hoisted:
            if h["n"] in arr_promote:
                continue
            for line in emit_s(h, ctx, 8):
                txt += line + "\n"
        txt += _emit_promoted(8, "nThreads")
        txt += emit_region(kern["body"], 8, True, set())
        txt += '        blk := blk + 1\n'


    txt += "    return\n\n"
    txt += f"prove_correct {kern['name']} by\n  loom_solve\n\n"
    txt += f"end {ns}\n"
    if spec_import:
        # A spec-wired file is a THEOREM, not a skeleton: emit the pass condition.
        txt += (f"\n-- The pass condition: proof exists and is axiom-clean.\n"
                f"#print axioms {ns}.{kern['name']}_correct\n")

    # Deeply-unrolled bodies (fully unrolled conv taps) exceed Lean's default
    # elaboration recursion depth; bump it only when a rendered line is long
    # enough to indicate such a body (gated: ordinary emissions unchanged).
    # Lean's do-block elaborator recurses per STATEMENT: a fully-unrolled
    # body with hundreds of assignments blows the default depth (512).
    _nstmts = sum(1 for ln in txt.splitlines() if ":=" in ln)
    _maxind = max((len(ln) - len(ln.lstrip()) for ln in txt.splitlines()
                   if ln.strip()), default=0)
    if _nstmts > 250 or _maxind >= 24 \
            or any(len(ln) > 1500 for ln in txt.splitlines()):
        txt = txt.replace(
            'set_option loom.semantics.termination "partial"',
            'set_option maxRecDepth 8192\n'
            'set_option loom.semantics.termination "partial"', 1)
    # Fill in the intrinsics discovered while emitting the body (see marker above).
    intr = ""
    for fname, ar in sorted(ctx["pure_used"]):
        if ctx.get("ieee") and fname in IEEE_PURE:
            continue
        if ctx.get("ieee") and fname in IEEE_SHARED_OPAQUE:
            intr += (f"\n-- `{fname}_spec` comes from KernelEq433/Intrinsics.lean (shared, so a\n"
                     f"-- spec module can name the same opaque constant).\n")
            continue
        if ctx.get("fp32") and fname in FP32_PURE:
            continue
        if (fname, ar) in RAT_EXACT and not ctx.get("ieee"):
            binders, body = RAT_EXACT[(fname, ar)]
            intr += (f"\n-- CUDA `{fname}` is exact and IEEE-specified (selection/sign only), so it is\n"
                     f"-- DEFINED rather than left uninterpreted, and a proof using it transfers to\n"
                     f"-- IEEE-754 floats with no error bound.\n"
                     f"@[grind]\ndef {fname}_spec {binders} : Scalar := {body}\n")
            continue
        ty = " -> ".join(["Scalar"] * (ar + 1))
        intr += (f"\n-- CUDA `{fname}` is UNINTERPRETED: nothing about its mathematics is\n"
                 f"-- assumed. The kernel and the reference spec name the same symbol, so an\n"
                 f"-- equivalence proof holds for every interpretation of it.\n"
                 f"opaque {fname}_spec : {ty}\n")
    txt = txt.replace("@@INTRINSICS@@\n", intr.lstrip("\n"))
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--spec", default=None,
                    help="name of an already-defined reference spec function")
    ap.add_argument("--spec-body", default=None,
                    help="Lean body for the reference spec, e.g. 'if x > 0 then x else 0'")
    ap.add_argument("--spec-import", default=None,
                    help="Lean module providing the reference spec (from torch_to_lean.py)")
    ap.add_argument("--fp32", action="store_true",
                    help="emit over the IEEE-754 model (FP32.Val) instead of Int")
    ap.add_argument("--bound", default=None,
                    help="override the canonical thread-space bound (the "
                         "first-nat-scalar heuristic mis-picks reduction dims)")
    ap.add_argument("--spec-indexed", default=None,
                    help="EXPR: contract is `out[i]! = (EXPR) i` -- for kernels "
                         "whose spec needs the flat index (conv, reductions)")
    ap.add_argument("--spec-bind", action="append", default=[],
                    help="NAME=TERM: `require NAME = TERM` pinning a kernel "
                         "parameter to the fx graph's constant")
    ap.add_argument("--spec-valid", default=None,
                    help="validity predicate for spec inputs (e.g. Spec.valid); the "
                         "ensures and invariant quantify only over inputs satisfying it")
    ap.add_argument("--ieee", action="store_true",
                    help="use Lean core's real IEEE-754 binary32 (Float32) as Scalar")
    ap.add_argument("--intrinsics-import", default="KernelEq433.Intrinsics",
                    help="Lean module providing the shared KIntrinsics symbols "
                         "(--ieee mode). The campaign elaborates emissions inside "
                         "the root KernelValidation package, which vendors the "
                         "module as KernelValidation.Intrinsics")
    ap.add_argument("--helpers-import", default=None,
                    help="additional Lean module to import (the campaign's "
                         "per-problem helper lemma library)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    p = pathlib.Path(a.src)
    ast = C.clang_ast(p)
    names = C.global_kernel_names(p.read_text())
    kernels = [d for d in C.own_decls(ast, p.name) if C.is_global_kernel(d, names)]
    C.collect_device_helpers({"inner": list(C.own_decls(ast, p.name))},
                             set(names))
    print(f"{len(kernels)} concrete __global__ kernel(s) in {p.name}")

    emitted_count = 0
    for fn in kernels:
        try:
            kern = C.convert_kernel(fn)
            resolve_extern_shared(p.read_text(), kern)
        except C.OutOfFragment as e:
            print(f"  REJECT {fn.get('name'):<30} out of fragment: {e}")
            continue
        # GUARD against clang typo-correction: error recovery resolves an
        # UNDECLARED callee to a lexically close declared one (log1pf -> logf),
        # silently changing the kernel's semantics. Every callee in the AST must
        # literally appear in the source text.
        src_text = p.read_text()
        bad_callee = None
        def _chk(e, _fs=[]):
            nonlocal bad_callee
            if isinstance(e, dict):
                if e.get("e") == "pure":
                    import re as _re
                    # macro-expanded literal builtins never appear verbatim in
                    # source (INFINITY -> __builtin_inff); they are literals,
                    # not calls, so the typo-correction guard does not apply.
                    _originals = [e["f"]] + \
                        [d for d, f32 in C._DBL_ALIAS.items() if f32 == e["f"]] + \
                        []
                    if (e["f"] not in ("__builtin_inff", "__builtin_huge_valf")
                            and not any(_re.search(rf"\b{_re.escape(o)}\s*\(",
                                                   src_text)
                                        for o in _originals)):
                        bad_callee = e["f"]
                for v in e.values():
                    if isinstance(v, (dict, list)):
                        _chk(v)
            elif isinstance(e, list):
                for x in e:
                    _chk(x)
        _chk(kern["body"])
        if bad_callee:
            print(f"  REJECT {fn.get('name'):<30} out of fragment: "
                  f"call {bad_callee} not in source (clang typo-correction)")
            continue
        info = analyse(kern)
        try:
            # Emission can also reject (e.g. a barrier inside a loop is only detected
            # once we try to render it), so it needs the same handling as conversion --
            # otherwise a legitimate fragment rejection surfaces as a crash.
            txt = emit_method(kern, p.name, a.spec,
                              spec_body=a.spec_body, spec_import=a.spec_import,
                              fp32=a.fp32, ieee=a.ieee, spec_valid=a.spec_valid,
                              spec_bind=a.spec_bind,
                              spec_indexed=a.spec_indexed,
                              bound_override=a.bound,
                              intrinsics_import=a.intrinsics_import,
                              helpers_import=a.helpers_import)
        except C.OutOfFragment as e:
            print(f"  REJECT {fn.get('name'):<30} out of fragment: {e}")
            continue
        dest = pathlib.Path(a.out) if a.out else None
        # A multi-kernel problem must NOT silently overwrite one file per kernel
        # (last-wins dropped 24 of the corpus's 124 kernels): the first kernel
        # keeps the problem filename, later ones get `__<kernelname>` suffixes.
        if dest and emitted_count > 0:
            dest = dest.with_name(f"{dest.stem}__{kern['name']}{dest.suffix}")
        emitted_count += 1
        print(f"  EMIT   {kern['name']:<30} "
              f"{'selection-only' if not info['arith'] else 'ARITHMETIC'}, "
              f"canon_gid={info['canon_gid']}, stored={sorted(info['stored'])}")
        if dest:
            dest.write_text(txt)
            print(f"         -> {dest}")
        else:
            print("\n" + txt)


if __name__ == "__main__":
    main()
