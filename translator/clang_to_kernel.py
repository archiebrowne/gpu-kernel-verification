#!/usr/bin/env python3
"""
Prototype of the recommended front end: CUDA -> clang AST JSON -> `Kernel` AST -> Lean.

Design (from the Phase A/C study):
  * clang gives BREADTH: it parsed 5/5 kernels VerCors rejected, with no preprocessing,
    and it hands back the *instantiated* AST so template monomorphisation is free.
  * COL gives SHAPE: the kernel body is wrapped in nested parallel-for blocks over
    (blockIdx, threadIdx) ranges with the launch configuration as explicit parameters.
    We reproduce that normalisation ourselves rather than depending on VerCors.
  * The fragment is DECLARED. Anything outside it is rejected loudly, naming the
    offending construct. Silent partial translation is the failure mode that makes a
    verification pipeline worthless, so it is made impossible by construction.

Usage:
  clang_to_kernel.py <file.cu>            # needs docker image silkeh/clang:17
  clang_to_kernel.py --ast <ast.json>     # skip clang, reuse a dumped AST
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

# ---------------------------------------------------------------------------
# v1 fragment
# ---------------------------------------------------------------------------
BIN_OPS = {"+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!=", "&&", "||",
           ">>", "<<", "&", "^", "|"}
CUDA_BUILTINS = {                      # clang spells these as member exprs on structs
    ("__cuda_builtin_blockIdx_t", "x"): "blockIdx.x",
    ("__cuda_builtin_blockIdx_t", "y"): "blockIdx.y",
    ("__cuda_builtin_blockIdx_t", "z"): "blockIdx.z",
    ("__cuda_builtin_threadIdx_t", "x"): "threadIdx.x",
    ("__cuda_builtin_threadIdx_t", "y"): "threadIdx.y",
    ("__cuda_builtin_threadIdx_t", "z"): "threadIdx.z",
    ("__cuda_builtin_blockDim_t", "x"): "blockDim.x",
    ("__cuda_builtin_blockDim_t", "y"): "blockDim.y",
    ("__cuda_builtin_blockDim_t", "z"): "blockDim.z",
    ("__cuda_builtin_gridDim_t", "x"): "gridDim.x",
    ("__cuda_builtin_gridDim_t", "y"): "gridDim.y",
    ("__cuda_builtin_gridDim_t", "z"): "gridDim.z",
}
PURE_MATH = {"fabsf", "fabs", "fmaxf", "fminf", "expf", "logf", "sqrtf", "rsqrtf",
             "tanhf", "powf", "erff", "fmaf", "__ldg", "max", "min", "fmax", "fmin",
             "log1pf", "expm1f", "__expf", "__logf",
             "__builtin_inff", "__builtin_huge_valf",
             # double-named math on Scalar values: models compute e.g. group-norm
             # rstd in double (`1.0 / sqrt(var + eps)`). The whole fragment models
             # double AT BINARY32 (documented limitation, DOUBLE_MATH_AS_F32 in the
             # assumption register), so these alias to the f32 symbols below.
             "sqrt", "exp", "log", "tanh", "erf", "pow", "log1p", "expm1",
             "fma", "rsqrt",
             # census additions: Gaussian CDF (exact GELU) and fast division
             # (approximate on real devices: per-file opaque, NOT the IEEE /)
             "normcdff", "__fdividef"}

# frontend normalisation double name -> f32 symbol (same opaque constants /
# same IEEE-defined core functions; keeps the velvet side single-vocabulary).
_DBL_ALIAS = {"exp": "expf", "log": "logf", "tanh": "tanhf", "erf": "erff",
              "pow": "powf", "log1p": "log1pf", "expm1": "expm1f",
              "fma": "fmaf", "rsqrt": "rsqrtf", "sqrt": "sqrtf",
              "fmax": "fmaxf", "fmin": "fminf"}

# constructs we knowingly exclude from v1 (reported, never silently dropped)
OUT_OF_FRAGMENT = {
    "CUDAKernelCallExpr": "kernel launch <<<>>>",
    "CallExpr:__syncthreads": "barrier",
    "CallExpr:atomicAdd": "atomic",

    "GotoStmt": "goto",
    "WhileStmt": "unbounded while loop",
    "DoStmt": "do-while loop",
}


def _dbg_loc(n):
    """VCG_DEBUG aid: print the source line of a refusing node."""
    import os
    if os.environ.get("VCG_DEBUG"):
        import json as _j
        def _sk(x, d=0):
            if not isinstance(x, dict) or d > 3:
                return "?"
            return (x.get("kind", "?") + (":" + x.get("opcode", "") if x.get("opcode") else "")
                    + (":" + str((x.get("referencedDecl") or {}).get("name", x.get("name", ""))) or "")
                    + "(" + ",".join(_sk(c, d + 1) for c in (x.get("inner") or [])[:4]) + ")")
        print(f"    [dbg] refusing node: {_sk(n)[:300]}")


class OutOfFragment(Exception):
    def __init__(self, what: str, detail: str = ""):
        super().__init__(what if not detail else f"{what} ({detail})")
        self.what = what


# ---------------------------------------------------------------------------
# clang driver
# ---------------------------------------------------------------------------
def _normalize_nested_comments(text: str) -> str:
    """Neutralize the generated-code comment bug: banner block comments that
    contain inline `/*arg*/` annotations close early at the inner `*/` and the
    rest of the banner parses as garbage (eating the next declaration under
    error recovery). Inside a multi-line block comment, a `*/` with
    non-whitespace after it on the same line is treated as comment CONTENT
    and rewritten to `*_`; a `*/` alone at end of line stays the real close.
    Only bytes inside comment regions are touched."""
    out = []
    i, n = 0, len(text)
    state = "code"          # code | line | block | str | chr
    block_start_line = 0
    line_no = 0
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "\n":
            line_no += 1
        if state == "code":
            if c == "/" and nxt == "*":
                state = "block"
                block_start_line = line_no
                out.append("/*"); i += 2; continue
            if c == "/" and nxt == "/":
                state = "line"
            elif c == '"':
                state = "str"
            elif c == "'":
                state = "chr"
            out.append(c); i += 1; continue
        if state == "line":
            if c == "\n":
                state = "code"
            out.append(c); i += 1; continue
        if state == "str":
            if c == "\\":
                out.append(text[i:i+2]); i += 2; continue
            if c == '"':
                state = "code"
            out.append(c); i += 1; continue
        if state == "chr":
            if c == "\\":
                out.append(text[i:i+2]); i += 2; continue
            if c == "'":
                state = "code"
            out.append(c); i += 1; continue
        # block comment
        if c == "*" and nxt == "/":
            j = i + 2
            while j < n and text[j] not in "\n" and text[j] in " \t":
                j += 1
            multi = line_no > block_start_line
            if multi and j < n and text[j] != "\n":
                out.append("*_"); i += 2; continue     # inner close: defang
            state = "code"
            out.append("*/"); i += 2; continue
        out.append(c); i += 1; continue
    return "".join(out)


def clang_ast(path: pathlib.Path) -> dict:
    """Dump a clang AST for a .cu file, via docker (no local clang on this box)."""
    d = path.parent.resolve()
    shim = pathlib.Path(__file__).parent / "shim-clang"
    local = os.environ.get("KERNELEQ_CLANG")   # e.g. "clang++-17"; unset -> docker
    if local:
        cmd = [
            local, "-x", "cuda", "--cuda-host-only", "-nocudainc", "-nocudalib",
            "-std=c++17", "-idirafter", str(shim), "-include", str(shim / "cuda_shim.h"),
            "-ferror-limit=0",
            "-Xclang", "-ast-dump=json", "-fsyntax-only", str(path),
        ]
    else:
        # Pinned image = pinned AST shape; the determinism claim is against clang 17.
        cmd = [
            "docker", "run", "--rm", "-m", "3g",
            "-v", f"{d}:/w:ro", "-v", f"{shim.resolve()}:/shim:ro", "-w", "/w",
            "silkeh/clang:17",
            "clang++", "-x", "cuda", "--cuda-host-only", "-nocudainc", "-nocudalib",
            "-std=c++17", "-idirafter", "/shim", "-include", "/shim/cuda_shim.h",
            "-ferror-limit=0",
            "-Xclang", "-ast-dump=json", "-fsyntax-only", path.name,
        ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if "within block comment" in out.stderr and "error" in out.stderr:
        # generated-comment bug (inline /*arg*/ closing a banner early):
        # retry on a comment-normalized copy; adopt it only if it parses
        # strictly cleaner (fewer errors), never otherwise.
        norm = _normalize_nested_comments(path.read_text())
        import tempfile
        with tempfile.TemporaryDirectory(prefix="vcgnorm-") as td:
            np_ = pathlib.Path(td) / path.name
            np_.write_text(norm)
            cmd2 = list(cmd)
            if local:
                cmd2[-1] = str(np_)
            else:
                cmd2[cmd2.index("-v") + 1] = f"{td}:/w:ro"
            out2 = subprocess.run(cmd2, capture_output=True, text=True,
                                  timeout=300)
            if out2.stdout.strip() and \
                    out2.stderr.count("error") < out.stderr.count("error"):
                print("  NOTE  comment-normalized (banner /*arg*/ bug)",
                      file=sys.stderr)
                return json.loads(out2.stdout)
    if not out.stdout.strip():
        raise SystemExit(f"clang produced no AST:\n{out.stderr[:2000]}")
    return json.loads(out.stdout)


def global_kernel_names(src: str) -> set[str]:
    """clang's JSON AST dump omits the CUDAGlobalAttr node, so recover the set of
    __global__ entry points from the source text and match FunctionDecls by name."""
    import re as _re
    src2 = _re.sub(r"__launch_bounds__\s*\([^()]*\)", " ", src)
    return set(_re.findall(r"__global__[\s\w\(\),<>:*&]*?\b(\w+)\s*\(", src2))


def is_global_kernel(node: dict, names: set[str]) -> bool:
    return (node.get("kind") == "FunctionDecl"
            and node.get("name") in names
            and not node.get("isInvalid", False)
            and is_concrete(node)
            and any(c.get("kind") == "CompoundStmt" for c in node.get("inner", [])))


CONTAINERS = {"FunctionTemplateDecl", "LinkageSpecDecl", "NamespaceDecl",
              "ClassTemplateDecl", "CXXRecordDecl"}


def own_decls(ast: dict, filename: str) -> list[dict]:
    """Declarations from the file itself, recursing into containers.

    Templated kernels are NOT top-level FunctionDecls: clang wraps them in a
    FunctionTemplateDecl whose inner FunctionDecl is the *uninstantiated pattern*
    (types still read `const scalar_t *`). A concrete specialisation only appears
    once something forces instantiation -- i.e. the launch site. So the front end
    must consume the whole translation unit, kernel AND launcher, not the kernel
    alone; that is where monomorphisation information lives.
    """
    out: list[dict] = []

    def rec(n: dict, depth: int = 0):
        if depth > 3:
            return
        for c in n.get("inner", []) or []:
            if not isinstance(c, dict):
                continue
            k = c.get("kind")
            if k == "FunctionDecl":
                out.append(c)
            elif k == "VarDecl":
                # module-scope __device__ arrays (d_mean[512]) ride along so
                # collect_device_helpers can register them.
                out.append(c)
            elif k in CONTAINERS:
                rec(c, depth + 1)

    rec(ast)
    return out


def is_concrete(fn: dict) -> bool:
    """Reject uninstantiated template patterns -- their parameter types are symbolic."""
    t = (fn.get("type") or {}).get("qualType", "")
    return "<" not in t and "scalar_t" not in t and "type-parameter" not in t


# ---------------------------------------------------------------------------
# AST -> Kernel
# ---------------------------------------------------------------------------
QUALS = ("const", "__restrict__", "__restrict", "restrict", "volatile")


def _dequal(t: str) -> str:
    for q in QUALS:
        t = t.replace(q, " ")
    return " ".join(t.split())


ARR_RE = re.compile(r"^([A-Za-z_][\w ]*?)\s*((?:\[\s*\d*\s*\])+)$")


def ty_of(node: dict) -> str:
    base = _dequal((node.get("type") or {}).get("qualType", ""))
    if base.endswith("*"):
        pe = base[:-1].strip()
        if pe in _VEC_TYPES:
            # floatN* parameter: modeled as a flat float array; subscripts
            # scale by the lane count via the _VEC_PTRS registry (the kernel
            # walk registers the name; see kernel_of).
            return f"vecptr {_VEC_TYPES[pe]}"
        return f"ptr {ty_of_scalar(pe)}"
    m = ARR_RE.match(base)
    if m:
        # Fixed-size array, e.g. `float[256]` (a __shared__ tile) or `float[32][32]`.
        # Multi-dimensional tiles are FLATTENED to one dimension, since the Velvet heap
        # model is a flat `Array`; the index arithmetic is rewritten to match.
        elem = ty_of_scalar(m.group(1))
        dims = [int(d) for d in re.findall(r"\[\s*(\d+)\s*\]", m.group(2))]
        if not dims:
            # `extern __shared__ float ws[]` -- the size is not in the type, it is the
            # third launch-config argument at the call site (`<<<grid, block, BYTES>>>`).
            # Emit a sentinel; the driver recovers the size expression from the launch
            # and rejects with "unsized array" only if that fails.
            return f"arr {elem} EXTERN -"
        total = 1
        for d in dims:
            total *= d
        return f"arr {elem} {total} {'x'.join(str(d) for d in dims)}"
    return ty_of_scalar(base)


def ty_of_scalar(t: str) -> str:
    t = _dequal(t)
    if t in ("float", "_Float32"):
        return "f32"
    if t in ("double",):
        return "f64"
    if t in ("int", "unsigned int", "long", "long long", "unsigned long",
             "size_t", "int64_t", "int32_t", "unsigned"):
        return "i32"
    if t in ("bool", "_Bool"):
        return "bool"
    raise OutOfFragment("type", t)


# User __device__ helper functions, inlined at call sites (models factor
# activation math and warp reductions into helpers; the fragment has no
# function values, so the definitions are substituted). name -> AST node.
_HELPERS: dict = {}

# module-scope __device__ arrays: name -> (elem, total extent)
_DEVICE_GLOBALS: dict = {}
_L2FLAG = [False]        # any new-fragment construct desugared in this kernel
_INLINE_DEPTH = [0]
_INLINE_MAX = 6
_FRESH = [0]


def collect_device_helpers(ast: dict, kernel_names: set) -> None:
    """Register every non-kernel FunctionDecl with a body; only helpers that
    are actually called from kernels are ever inlined."""
    _HELPERS.clear()
    _DEVICE_GLOBALS.clear()
    for n in ast.get("inner", []):
        if n.get("kind") == "VarDecl":
            # module-scope `__device__ float d_mean[GCNT];`: grid-visible
            # persistent arrays. Modeled as implicit method parameters of
            # every kernel that touches them (extent pinned by a require).
            qt = _dequal((n.get("type") or {}).get("qualType", ""))
            m9 = ARR_RE.match(qt)
            if m9:
                try:
                    elem9 = ty_of_scalar(m9.group(1))
                except OutOfFragment:
                    continue
                dims9 = [int(x) for x in
                         __import__("re").findall(r"\[\s*(\d+)\s*\]", m9.group(2))]
                tot9 = 1
                for x in dims9:
                    tot9 *= x
                if elem9 in ("f32", "f64", "i32"):
                    _DEVICE_GLOBALS[n.get("name")] = (elem9, tot9)
    for n in ast.get("inner", []):
        if n.get("kind") != "FunctionDecl" or n.get("name") in kernel_names:
            continue
        body = next((c for c in n.get("inner", [])
                     if c.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        nm = n.get("name") or ""
        if nm.startswith("make_float") or nm.startswith("__"):
            continue        # shim intrinsics have dedicated handling
        params = [c for c in n.get("inner", []) if c.get("kind") == "ParmVarDecl"]
        _HELPERS[nm] = {"params": params, "body": body}


def _subst_ir(x, env: dict):
    """Substitute helper parameters in converted IR. env values:
    {"var": ir_expr} for scalars, {"arr": (name, off_ir|None)} for pointers."""
    if isinstance(x, list):
        return [_subst_ir(y, env) for y in x]
    if not isinstance(x, dict):
        return x
    x = {k: _subst_ir(v, env) for k, v in x.items()}
    if x.get("e") == "var" and x.get("n") in env:
        if "var" in env[x["n"]]:
            return env[x["n"]]["var"]
        nm, off = env[x["n"]]["arr"]
        base = {"e": "var", "n": nm}
        return base if off is None else {"e": "bin", "op": "+",
                                         "a": base, "b": off}
    if (x.get("e") == "load" or x.get("s") == "store") and x.get("a") in env:
        b = env[x["a"]]
        if "arr" not in b:
            raise OutOfFragment("helper call", f'scalar arg used as array ({x["a"]})')
        nm, off = b["arr"]
        idx = x["i"] if off is None else {"e": "bin", "op": "+", "a": off,
                                          "b": x["i"]}
        return {**x, "a": nm, "i": idx}
    return x


def _rename_ir(x, ren: dict):
    """Rename helper-local decls/uses to fresh names (capture avoidance)."""
    if isinstance(x, list):
        return [_rename_ir(y, ren) for y in x]
    if not isinstance(x, dict):
        return x
    x = {k: _rename_ir(v, ren) for k, v in x.items()}
    for key in ("n", "a"):
        v = x.get(key)
        if isinstance(v, str) and v in ren and (x.get("e") in ("var", "load")
                                  or x.get("s") in ("decl", "arrdecl", "assign",
                                                    "store")):
            x = {**x, key: ren[v]}
    return x


def _local_names(x, acc: set):
    if isinstance(x, list):
        for y in x:
            _local_names(y, acc)
    elif isinstance(x, dict):
        if x.get("s") in ("decl", "arrdecl"):
            acc.add(x.get("n"))
        for v in x.values():
            if isinstance(v, (dict, list)):
                _local_names(v, acc)


def _ret_cps(stmts: list, retvar: str) -> list:
    """`return e` -> assign retvar; the rest of the stream is dead. Early
    returns under an if/else absorb the continuation into both branches."""
    out = []
    for i, s in enumerate(stmts):
        rest = stmts[i + 1:]
        if not isinstance(s, dict):
            out.append(s)
            continue
        k = s.get("s")
        if k == "ret":
            if "v" in s and retvar:
                out.append({"s": "assign", "n": retvar, "v": s["v"]})
            return out
        if k == "seq":
            return out + _ret_cps(list(s.get("body", [])) + rest, retvar)
        def has_ret(x):
            if isinstance(x, list):
                return any(has_ret(y) for y in x)
            if isinstance(x, dict):
                if x.get("s") == "ret":
                    return True
                return any(has_ret(v) for v in x.values()
                           if isinstance(v, (dict, list)))
            return False
        if k == "ite" and (has_ret(s.get("t")) or has_ret(s.get("e"))):
            tb = s.get("t") or {"s": "skip"}
            eb = s.get("e") or {"s": "skip"}
            tl = tb.get("body", [tb]) if tb.get("s") == "seq" else [tb]
            el = eb.get("body", [eb]) if eb.get("s") == "seq" else [eb]
            return out + [{"s": "ite", "c": s["c"],
                           "t": {"s": "seq", "body": _ret_cps(tl + rest, retvar)},
                           "e": {"s": "seq", "body": _ret_cps(el + rest, retvar)}}]
        if has_ret(s):
            raise OutOfFragment("helper call", "return inside a loop")
        out.append(s)
    return out


def _inline_helper_stmts(fname: str, call_args: list, retvar: str | None) -> list:
    _L2FLAG[0] = True
    """Full inline of a helper at statement position: fresh param bindings,
    body IR with renamed locals, returns CPS'd into retvar assignment."""
    if _INLINE_DEPTH[0] >= _INLINE_MAX:
        raise OutOfFragment("helper call", f"inline depth limit at {fname}")
    h = _HELPERS[fname]
    _INLINE_DEPTH[0] += 1
    saved_vec = dict(_VEC)
    try:
        _FRESH[0] += 1
        tag = f"{fname}__{_FRESH[0]}"
        env: dict = {}
        ref_ren: dict = {}
        cell_env: dict = {}
        pre: list = []
        for p, a in zip(h["params"], call_args):
            pn = p.get("name", "_")
            qt = _dequal((p.get("type") or {}).get("qualType", ""))
            is_ref = qt.rstrip().endswith("&")
            base_t = qt.rstrip("& ").strip()
            a2 = _strip_all_casts(a)
            if base_t in _VEC_TYPES:
                lanes = _VEC_TYPES[base_t]
                _VEC[pn] = lanes
                if is_ref:
                    if not (a2.get("kind") == "DeclRefExpr"
                            and a2["referencedDecl"]["name"] in _VEC):
                        raise OutOfFragment("helper call",
                                            f"vector& arg form for {pn}")
                    an = a2["referencedDecl"]["name"]
                    for kk in range(lanes):
                        ref_ren[f"{pn}__{kk}"] = f"{an}__{kk}"
                else:
                    for kk in range(lanes):
                        env[f"{pn}__{kk}"] = {"var": _vec_rhs_lane(a, kk)}
                continue
            pt = ty_of(p) if not is_ref else "ref"
            if pt.startswith("ptr"):
                try:
                    nm, idx = _peel_ptr(a2)
                except OutOfFragment:
                    raise OutOfFragment("helper call",
                                        f"pointer arg form for {pn}")
                env[pn] = {"arr": (nm, idx)}
            elif is_ref:
                if a2.get("kind") == "DeclRefExpr":
                    ref_ren[pn] = a2["referencedDecl"]["name"]
                elif a2.get("kind") == "ArraySubscriptExpr":
                    # T& bound to an array cell (`tap_range(..., ylo[k])`):
                    # reads of pn become loads, writes become stores, at the
                    # call-time index (pure, so duplication is sound).
                    nm3, ix3 = _flat_subscript(a2)
                    cell_env[pn] = (nm3, ix3)
                else:
                    raise OutOfFragment("helper call",
                                        f"scalar& arg form for {pn}")
            else:
                fresh = f"{tag}_{pn}"
                pre.append({"s": "decl", "n": fresh, "t": pt,
                            "init": expr(a)})
                ref_ren[pn] = fresh
        body_ir = [stmt(c) for c in h["body"].get("inner", [])]
        # LOCALS FIRST, then ref params: the other order let a caller arg
        # named like a helper local (`combine_ms(&mm, ...)` with helper
        # local `mm`) get captured by the local rename, fusing two distinct
        # variables into a self-referential decl.
        locs: set = set()
        _local_names(body_ir, locs)
        ren = {ln: f"{tag}_{ln}" for ln in locs}
        body_ir = _rename_ir(body_ir, ren)
        if ref_ren:
            body_ir = _rename_ir(body_ir, ref_ren)
        body_ir = _subst_ir(body_ir, env)
        if cell_env:
            body_ir = _cell_subst(body_ir, cell_env)
        body_ir = _ret_cps(body_ir, retvar or "")
        return pre + body_ir
    finally:
        _VEC.clear(); _VEC.update(saved_vec)
        _INLINE_DEPTH[0] -= 1


def _helper_expr_inline(fname: str, call_args: list):
    _L2FLAG[0] = True
    """Tier A: expression-bodied helper (single `return e;`) inlined as a
    pure expression. Argument expressions substitute directly; duplication
    is sound (pure arithmetic/loads, no side effects inside expressions)."""
    h = _HELPERS[fname]
    body = [c for c in h["body"].get("inner", [])
            if c.get("kind") != "NullStmt"]
    if len(body) != 1 or body[0].get("kind") != "ReturnStmt":
        return None
    if _INLINE_DEPTH[0] >= _INLINE_MAX:
        raise OutOfFragment("helper call", f"inline depth limit at {fname}")
    _INLINE_DEPTH[0] += 1
    try:
        env = {}
        for p, a in zip(h["params"], call_args):
            pn = p.get("name", "_")
            pt = ty_of(p)
            a2 = _strip_all_casts(a)
            if pt.startswith("ptr"):
                try:
                    nm, idx = _peel_ptr(a2)
                except OutOfFragment:
                    raise OutOfFragment("helper call",
                                        f"pointer arg form for {pn}")
                env[pn] = {"arr": (nm, idx)}
            else:
                env[pn] = {"var": expr(a)}
        ret = strip_casts(body[0]["inner"][0]) if body[0].get("inner") else None
        if ret is None:
            raise OutOfFragment("helper call", f"{fname} returns nothing")
        return _subst_ir(expr(ret), env)
    finally:
        _INLINE_DEPTH[0] -= 1


# Vector-typed locals (float4/float2), desugared to per-lane scalars.
# name -> lane count; reset per kernel in convert_kernel().
_VEC: dict = {}
# float4* pointer locals: subscripts scale by the lane count, members select
# the lane; the pointer itself resolves through the ordinary alias machinery.
_VEC_PTRS: dict = {}

_VEC_TYPES = {"float4": 4, "float2": 2, "float3": 3}

# declared arrays with VECTOR elements (`__shared__ float4 sw[N]`): modeled
# as flat float arrays of N*lanes; subscripts scale at use sites.
_VEC_ARRS: dict = {}
_LANES = "xyzw"


def _strip_all_casts(n: dict) -> dict:
    """strip_casts plus explicit reinterpret/const/bit casts over POINTERS
    (the vector-IO marker itself is consumed by the caller; this just
    reaches the pointer expr)."""
    while True:
        m = strip_casts(n)
        if m.get("kind") in ("CXXReinterpretCastExpr", "CXXConstCastExpr"):
            inner = [c for c in m.get("inner", []) if c.get("kind") != "BuiltinAttr"]
            if not inner:
                return m
            n = inner[0]
            continue
        if m.get("kind") == "CStyleCastExpr" \
                and _dequal((m.get("type") or {}).get("qualType", "")).endswith("*"):
            inner = [c for c in m.get("inner", []) if c.get("kind") != "BuiltinAttr"]
            if not inner:
                return m
            n = inner[0]
            continue
        return m


def _subscript_chain(n: dict):
    """Peel a[i][j][k]... -> (base node, [outermost..innermost] index nodes)."""
    idxs = []
    cur = n
    while cur.get("kind") == "ArraySubscriptExpr":
        base, idx = [strip_casts(c) for c in cur["inner"][:2]]
        idxs.append(idx)
        cur = base
    return cur, list(reversed(idxs))


def _extents_of(declref: dict) -> list:
    t = _dequal(((declref.get("type") or {}).get("qualType")) or "")
    return [int(d) for d in re.findall(r"\[\s*(\d+)\s*\]", t)]


def _flat_subscript(n: dict):
    """(array name, IR index) for an N-D subscript chain over a declared
    fixed-shape array (flattened row-major) or a 1-D pointer/array."""
    base, idxs = _subscript_chain(n)
    if base.get("kind") != "DeclRefExpr":
        bs = _strip_all_casts(base)
        if bs.get("kind") == "UnaryOperator" and bs.get("opcode") == "&" \
                and len(idxs) == 1:
            # (&A[e])[i] == A-flat-index(e) + i (any rank on the inner chain)
            inner = _strip_all_casts(bs["inner"][0])
            if inner.get("kind") == "ArraySubscriptExpr":
                nm, ie = _flat_subscript(inner)
                return nm, {"e": "bin", "op": "+", "a": ie, "b": expr(idxs[0])}
        _dbg_loc(n)
        raise OutOfFragment("nested non-variable array base")
    nm = base["referencedDecl"]["name"]
    if nm in _VEC_PTRS:
        raise OutOfFragment("vector subscript outside lane context", nm)
    if len(idxs) == 1:
        return nm, expr(idxs[0])
    dims = _extents_of(base)
    if len(dims) != len(idxs):
        raise OutOfFragment("subscript rank mismatch", nm)
    flat = expr(idxs[0])
    for d, ix in zip(dims[1:], idxs[1:]):
        flat = {"e": "bin", "op": "+",
                "a": {"e": "bin", "op": "*", "a": flat, "b": {"e": "lit_i", "v": d}},
                "b": expr(ix)}
    return nm, flat


def _peel_ptr(P: dict):
    """(array name, IR offset expr | None) for a pointer-valued expression:
    DeclRef | ptr + e | &arr[i]... (N-D chains flattened). Raises the named
    refusal for anything else."""
    P = _strip_all_casts(P)
    if P.get("kind") == "DeclRefExpr":
        return P["referencedDecl"]["name"], None
    if P.get("kind") == "UnaryOperator" and P.get("opcode") == "&":
        tgt = _strip_all_casts(P["inner"][0])
        if tgt.get("kind") != "ArraySubscriptExpr":
            raise OutOfFragment("vector IO pointer form", "& of non-subscript")
        nm, idx = _flat_subscript(tgt)
        return nm, idx
    if P.get("kind") == "ArraySubscriptExpr":
        # partial-rank decay: `s_w[ci]` over a declared (R, C)-shaped array is
        # the row pointer s_w + ci*C (missing trailing ranks multiply).
        base, idxs = _subscript_chain(P)
        if base.get("kind") == "DeclRefExpr":
            ext = _extents_of(base)
            if idxs and len(idxs) < len(ext):
                tail = 1
                for d in ext[len(idxs):]:
                    tail *= d
                nm = base["referencedDecl"]["name"]
                flat = expr(idxs[0])
                for d, ix in zip(ext[1:len(idxs)], idxs[1:]):
                    flat = {"e": "bin", "op": "+",
                            "a": {"e": "bin", "op": "*", "a": flat,
                                  "b": {"e": "lit_i", "v": d}},
                            "b": expr(ix)}
                return nm, {"e": "bin", "op": "*", "a": flat,
                            "b": {"e": "lit_i", "v": tail}}
    if P.get("kind") == "BinaryOperator" and P.get("opcode") == "+":
        # TYPE-DIRECTED SCALING: pointer arithmetic advances in the units of
        # the + node's own pointer type. floatN* arithmetic multiplies the
        # integer operand by N; float* arithmetic is unit. Recursion makes
        # this compositional: `(cast(out) + e1) + e2` scales BOTH e1 and e2
        # (each + node is floatN*-typed), while `cast(y + b) + i` scales only
        # i (the inner + is float*-typed, before the cast). A registry- or
        # cast-only rule mis-scales exactly these nestings -- caught on a
        # probe emission that had silently emitted a wrong index.
        pqt = _dequal((P.get("type") or {}).get("qualType", ""))
        lanes_p = _VEC_TYPES.get(pqt.rstrip("* ").strip()) \
            if pqt.endswith("*") else None
        a, b = [_strip_all_casts(c) for c in P["inner"][:2]]
        for base, off in ((a, b), (b, a)):
            try:
                nm, o0 = _peel_ptr(base)
            except OutOfFragment:
                continue
            oe = expr(off)
            if lanes_p is not None:
                oe = {"e": "bin", "op": "*",
                      "a": {"e": "lit_i", "v": lanes_p}, "b": oe}
            total = oe if o0 is None else {"e": "bin", "op": "+", "a": o0, "b": oe}
            return nm, total
    raise OutOfFragment("vector IO pointer form", P.get("kind", "?"))


def _lane_load(P: dict, k: int) -> dict:
    nm, off = _peel_ptr(P)
    idx = {"e": "lit_i", "v": k} if off is None else \
        ({"e": "bin", "op": "+", "a": off, "b": {"e": "lit_i", "v": k}} if k else off)
    return {"e": "load", "a": nm, "i": idx}


def _hoist_nested(rhs: dict):
    """Extract nested statement-bodied helper calls / value-used atomics from
    an expression AST: returns (pre_stmts, rewritten_ast) or None if nothing
    to hoist. The rewritten AST carries __VCG_TMP sentinel nodes."""
    pre: list = []
    def walk(x):
        if isinstance(x, list):
            return [walk(y) for y in x]
        if not isinstance(x, dict):
            return x
        kd = x.get("kind")
        if kd in ("CallExpr", "CXXMemberCallExpr", "CXXOperatorCallExpr") \
                and x.get("inner"):
            cal = strip_casts(x["inner"][0])
            cnm = (cal.get("referencedDecl") or {}).get("name", "?")
            if cnm in _HELPERS:
                # Walk ARGS FIRST: composed helpers (`mishf(mishf(acc))`) hoist
                # the inner call to a temp before the outer's params bind.
                wargs = [walk(c) for c in x["inner"][1:]]
                if _helper_expr_inline_probe(cnm):
                    _FRESH[0] += 1
                    tv = f"{cnm}__h{_FRESH[0]}"
                    pre.append({"s": "decl", "n": tv, "t": "f32", "init": None})
                    pre.extend(_inline_helper_stmts(cnm, wargs, tv))
                    return {"kind": "__VCG_TMP", "name": tv}
                # Tier A (expr-bodied): normally inlined in place by expr();
                # hoist ONLY when that inline cannot handle this call (e.g. a
                # stmt-bodied helper nested inside the body substitution).
                # The dry run is byte-safe: _FRESH is snapshotted, and calls
                # that inline fine keep their historical in-place form.
                snap = _FRESH[0]
                try:
                    inl = _helper_expr_inline(cnm, wargs)
                except OutOfFragment:
                    inl, _FRESH[0] = None, snap
                if inl is not None:
                    return {"kind": "__VCG_INLINED", "ir": inl}
                _FRESH[0] += 1
                tv = f"{cnm}__h{_FRESH[0]}"
                pre.append({"s": "decl", "n": tv, "t": "f32", "init": None})
                pre.extend(_inline_helper_stmts(cnm, wargs, tv))
                return {"kind": "__VCG_TMP", "name": tv}
            if cnm in ("atomicAdd", "atomicSub", "atomicExch",
                       "atomicMin", "atomicMax"):
                # value-used atomic: old = *addr ; *addr = combine(old, v)
                st = stmt({**x, "kind": "CallExpr"})
                # st is the store; the OLD value is the pre-store load
                _FRESH[0] += 1
                tv = f"{cnm}__old{_FRESH[0]}"
                if st.get("s") != "store":
                    raise OutOfFragment("atomic", "unsupported value-used form")
                pre.append({"s": "decl", "n": tv, "t": "f32",
                            "init": {"e": "load", "a": st["a"], "i": st["i"]}})
                pre.append(st)
                return {"kind": "__VCG_TMP", "name": tv}
        return {k2: walk(v2) for k2, v2 in x.items()}
    def walk_ast_child(c):
        return c   # helper args pass through untouched (inlined separately)
    out = walk(rhs)
    return (pre, out) if pre else None


def _hoist_args(args: list):
    """Pre-walk root-helper call ARGS through _hoist_nested so composed
    helpers (`mishf(mishf(acc))`, `f(g(x), h(y))`) bind temps, not raw
    nested calls. Returns (pre_stmts, walked_args)."""
    pre, out = [], []
    for a in args:
        hz = _hoist_nested(a)
        if hz:
            pre.extend(hz[0])
            out.append(hz[1])
        else:
            out.append(a)
    return pre, out


def _cell_subst(x, cells: dict):
    """Replace scalar-ref helper params bound to ARRAY CELLS: var uses become
    loads, assignments become stores (index expr is call-time pure)."""
    if isinstance(x, list):
        return [_cell_subst(y, cells) for y in x]
    if not isinstance(x, dict):
        return x
    if x.get("e") == "var" and x.get("n") in cells:
        nm, ix = cells[x["n"]]
        return {"e": "load", "a": nm, "i": ix}
    if x.get("s") == "assign" and x.get("n") in cells:
        nm, ix = cells[x["n"]]
        return {"s": "store", "a": nm, "i": ix,
                "v": _cell_subst(x.get("v"), cells)}
    return {k: (_cell_subst(v, cells) if isinstance(v, (dict, list)) else v)
            for k, v in x.items()}


def _helper_expr_inline_probe(fname: str) -> bool:
    """True if fname is statement-bodied (Tier B/C), i.e. NOT single-return."""
    h = _HELPERS[fname]
    body = [c for c in h["body"].get("inner", [])
            if c.get("kind") != "NullStmt"]
    return not (len(body) == 1 and body[0].get("kind") == "ReturnStmt")


def _vecptr_cast(base: dict):
    """(lanes, name, off_ir|None) when base is an explicit cast to floatN*;
    None otherwise."""
    if base.get("kind") not in ("CStyleCastExpr", "CXXReinterpretCastExpr"):
        return None
    qt = _dequal((base.get("type") or {}).get("qualType", ""))
    if not qt.endswith("*"):
        return None
    et = qt.rstrip("* ").replace("const ", "").strip()
    if et not in _VEC_TYPES:
        return None
    inner = [c for c in base.get("inner", []) if c.get("kind") != "BuiltinAttr"]
    if not inner:
        return None
    nm, off = _peel_ptr(inner[0])
    return _VEC_TYPES[et], nm, off


def _lane_target(lhs: dict):
    """MemberExpr lane write target: ("var", v__k) for vector locals, or
    ("mem", (array, idx)) for float4* subscripts. None if not a lane write."""
    if lhs.get("kind") != "MemberExpr" or lhs.get("name") not in ("x", "y", "z", "w"):
        return None
    k = _LANES.index(lhs["name"])
    base = strip_casts(lhs["inner"][0]) if lhs.get("inner") else {}
    if base.get("kind") == "DeclRefExpr" \
            and base["referencedDecl"]["name"] in _VEC:
        return ("var", f'{base["referencedDecl"]["name"]}__{k}')
    if base.get("kind") == "ArraySubscriptExpr":
        vb, vidx = _subscript_chain(base)
        if vb.get("kind") == "DeclRefExpr" \
                and vb["referencedDecl"]["name"] in _VEC_PTRS and len(vidx) == 1:
            nm = vb["referencedDecl"]["name"]
            lanes = _VEC_PTRS[nm]
            idx = {"e": "bin", "op": "+",
                   "a": {"e": "bin", "op": "*", "a": expr(vidx[0]),
                         "b": {"e": "lit_i", "v": lanes}},
                   "b": {"e": "lit_i", "v": k}}
            return ("mem", (nm, idx))
    return None


def _helper_vec_lane(fname: str, call_args: list, k: int):
    """Lane k of a vector-RETURNING Tier-A helper (e.g. float4 operator+):
    body must be a single `return <vector expr>;`."""
    h = _HELPERS[fname]
    body = [c for c in h["body"].get("inner", []) if c.get("kind") != "NullStmt"]
    if len(body) != 1 or body[0].get("kind") != "ReturnStmt":
        raise OutOfFragment("helper call", f"{fname}: vector helper not single-return")
    if _INLINE_DEPTH[0] >= _INLINE_MAX:
        raise OutOfFragment("helper call", f"inline depth limit at {fname}")
    _INLINE_DEPTH[0] += 1
    try:
        env: dict = {}
        saved_vec = dict(_VEC)
        try:
            for pnode, a in zip(h["params"], call_args):
                pn = pnode.get("name", "_")
                pt = _dequal((pnode.get("type") or {}).get("qualType", ""))
                if pt in _VEC_TYPES:
                    _VEC[pn] = _VEC_TYPES[pt]
                    for kk in range(_VEC_TYPES[pt]):
                        env[f"{pn}__{kk}"] = {"var": _vec_rhs_lane(a, kk)}
                else:
                    env[pn] = {"var": expr(a)}
            ret = body[0]["inner"][0] if body[0].get("inner") else None
            if ret is None:
                raise OutOfFragment("helper call", f"{fname} returns nothing")
            return _subst_ir(_vec_rhs_lane(ret, k), env)
        finally:
            _VEC.clear(); _VEC.update(saved_vec)
    finally:
        _INLINE_DEPTH[0] -= 1


def _is_vec_typed(n: dict) -> bool:
    qt = _dequal((n.get("type") or {}).get("qualType", ""))
    return qt.replace("const ", "").strip() in _VEC_TYPES


def _vec_lane_or_scalar(n: dict, k: int) -> dict:
    """Lane k when vector-typed, plain scalar expr otherwise (broadcast)."""
    ns = _strip_all_casts(n)
    if _is_vec_typed(n) or _is_vec_typed(ns):
        return _vec_rhs_lane(ns, k)
    return expr(strip_casts(n))


def _vec_rhs_lane(rhs: dict, k: int) -> dict:
    """Lane k of a vector-valued RHS: deref-load, vector var, or make_floatN."""
    r = _strip_all_casts(rhs)
    if r.get("kind") == "UnaryOperator" and r.get("opcode") == "*":
        return _lane_load(r["inner"][0], k)
    if r.get("kind") == "DeclRefExpr" and r["referencedDecl"]["name"] in _VEC:
        return {"e": "var", "n": f'{r["referencedDecl"]["name"]}__{k}'}
    if r.get("kind") == "MaterializeTemporaryExpr" and r.get("inner"):
        return _vec_rhs_lane(_strip_all_casts(r["inner"][0]), k)
    if r.get("kind") == "CallExpr":
        callee = strip_casts(r["inner"][0])
        cname = (callee.get("referencedDecl") or {}).get("name", "")
        if cname == "__ldg" and len(r.get("inner", [])) >= 2:
            # __ldg is a plain load; vector form loads lane k of the target.
            arg = strip_casts(r["inner"][1])
            if arg.get("kind") == "UnaryOperator" and arg.get("opcode") == "&":
                return _vec_rhs_lane(_strip_all_casts(arg["inner"][0]), k)
            return _lane_load(arg, k)
        if cname in ("__shfl_down_sync", "__shfl_xor_sync"):
            # vector shuffle == independent lane shuffles: rebuild the call
            # with the value argument replaced by the lane variable and let
            # the scalar path (mask/width checks, lockstep rewrite) take it.
            if len(r.get("inner", [])) >= 3:
                vv = _strip_all_casts(r["inner"][2])
                if vv.get("kind") == "DeclRefExpr" \
                        and vv["referencedDecl"]["name"] in _VEC:
                    lane_ref = {"kind": "DeclRefExpr",
                                "type": {"qualType": "float"},
                                "referencedDecl":
                                    {"name": f'{vv["referencedDecl"]["name"]}__{k}'}}
                    lane_call = {**r, "inner": [r["inner"][0], r["inner"][1],
                                                lane_ref] + r["inner"][3:]}
                    return expr(lane_call)
        if cname in ("make_float4", "make_float2", "make_float3"):
            args = r["inner"][1:]
            if k < len(args):
                return expr(strip_casts(args[k]))
            return {"e": "lit_f", "v": 0.0}
        if cname in PURE_MATH and cname != "__ldg":
            # math intrinsic applied to vector operands (fminf/fmaxf clamps
            # etc.): lane-wise with scalar broadcast.
            return {"e": "pure", "f": _DBL_ALIAS.get(cname, cname),
                    "args": [_vec_lane_or_scalar(a, k)
                             for a in r["inner"][1:]]}
    if r.get("kind") in ("CXXConstructExpr", "InitListExpr"):
        # float4 v = {a, b, c, d};  /  float4 v{};  (value-init lanes to 0)
        args = [c for c in r.get("inner", []) if isinstance(c, dict)
                and not str(c.get("kind", "")).endswith("Attr")]
        if len(args) == 1 and args[0].get("kind") in ("CXXConstructExpr",
                                                      "InitListExpr"):
            args = [c for c in args[0].get("inner", []) if isinstance(c, dict)]
        if len(args) == 1:
            inner1 = _strip_all_casts(args[0])
            if inner1.get("kind") not in ("FloatingLiteral", "IntegerLiteral") \
                    and not (inner1.get("kind") == "DeclRefExpr"
                             and inner1["referencedDecl"]["name"] not in _VEC):
                # copy-construct of a vector VALUE (subscript, deref, var, call)
                return _vec_rhs_lane(inner1, k)
        if k < len(args):
            return expr(strip_casts(args[k]))
        return {"e": "lit_f", "v": 0.0}
    if r.get("kind") in ("CXXOperatorCallExpr", "CallExpr") and r.get("inner"):
        cal = strip_casts(r["inner"][0])
        cnm = (cal.get("referencedDecl") or {}).get("name", "")
        if cnm in _HELPERS:
            return _helper_vec_lane(cnm, r["inner"][1:], k)
    if r.get("kind") == "ArraySubscriptExpr":
        rb, ridx = [c for c in r["inner"][:2]]
        rbs = rb
        while rbs.get("kind") in ("ParenExpr", "ExprWithCleanups",
                                  "MaterializeTemporaryExpr", "ImplicitCastExpr",
                                  "ConstantExpr"):
            inner_ = [c for c in rbs.get("inner", []) if isinstance(c, dict)]
            if not inner_:
                break
            rbs = inner_[0]
        vc = _vecptr_cast(rbs)
        if vc is not None and len(_subscript_chain(r)[1]) == 1:
            lanes, nm, off = vc
            scaled = {"e": "bin", "op": "*", "a": expr(strip_casts(ridx)),
                      "b": {"e": "lit_i", "v": lanes}}
            if off is not None:
                scaled = {"e": "bin", "op": "+", "a": off, "b": scaled}
            return {"e": "load", "a": nm,
                    "i": {"e": "bin", "op": "+", "a": scaled,
                          "b": {"e": "lit_i", "v": k}}}
        # p[i] where p is a float4* local: lane k of the i-th vector
        base, idxs = _subscript_chain(r)
        if base.get("kind") == "DeclRefExpr" \
                and base["referencedDecl"]["name"] in _VEC_PTRS \
                and len(idxs) == 1:
            nm = base["referencedDecl"]["name"]
            lanes = _VEC_PTRS[nm]
            scaled = {"e": "bin", "op": "+",
                      "a": {"e": "bin", "op": "*", "a": expr(idxs[0]),
                            "b": {"e": "lit_i", "v": lanes}},
                      "b": {"e": "lit_i", "v": k}}
            return {"e": "load", "a": nm, "i": scaled}
    if r.get("kind") == "BinaryOperator" and r.get("opcode") in ("+", "-", "*", "/"):
        # ext-vector arithmetic: vec (+) vec per lane, scalar operands broadcast.
        a, b = r["inner"][:2]
        return {"e": "bin", "op": r["opcode"],
                "a": _vec_lane_or_scalar(a, k), "b": _vec_lane_or_scalar(b, k)}
    if r.get("kind") == "ConditionalOperator" and len(r.get("inner", [])) >= 3:
        c, tt, ff = r["inner"][:3]
        if not _is_vec_typed(strip_casts(c)):
            return {"e": "sel", "c": expr(strip_casts(c)),
                    "t": _vec_lane_or_scalar(tt, k),
                    "f": _vec_lane_or_scalar(ff, k)}
    _dbg_loc(r)
    raise OutOfFragment("vector RHS form", r.get("kind", "?"))


def _row_extent(declref: dict) -> int | None:
    """Inner extent of a 2-D array, read off the declared type `float[R][C]` -> C."""
    t = _dequal(((declref.get("type") or {}).get("qualType")) or "")
    dims = re.findall(r"\[\s*(\d+)\s*\]", t)
    return int(dims[-1]) if dims else None


# Value-CONVERTING casts must survive: CUDA's implicit `int -> float` conversion is a
# real arithmetic operation (round-to-nearest binary32), and over core Float32 there is
# no silent coercion to hide behind (4.24's IEEE32Exec, a UInt32 abbrev, absorbed these
# via NatCast -- reinterpreting the integer as a bit pattern was never faithful anyway).
CONVERTING_CAST_KINDS = {"IntegralToFloating", "NullToPointer"}


def strip_casts(n: dict) -> dict:
    while n.get("kind") in ("ImplicitCastExpr", "CStyleCastExpr", "CXXStaticCastExpr",
                            "ConstantExpr", "ParenExpr", "CXXFunctionalCastExpr",
                            # template-instantiated kernels wrap substituted
                            # non-type args (tile sizes) in this node; the
                            # value inside is a plain literal/expr.
                            "SubstNonTypeTemplateParmExpr"):
        if n.get("castKind") in CONVERTING_CAST_KINDS:
            return n
        inner = [c for c in n.get("inner", []) if c.get("kind") != "BuiltinAttr"]
        if not inner:
            return n
        # Subst nodes carry [parm-decl, replacement-expr]: take the VALUE.
        if n.get("kind") == "SubstNonTypeTemplateParmExpr":
            vals = [c for c in inner
                    if c.get("kind") != "NonTypeTemplateParmDecl"]
            n = vals[-1] if vals else inner[-1]
            continue
        n = inner[0]
    return n


def expr(n: dict) -> dict:
    n = strip_casts(n)
    k = n.get("kind")

    if k in ("ImplicitCastExpr", "CStyleCastExpr", "CXXStaticCastExpr",
             "CXXFunctionalCastExpr") and n.get("castKind") in CONVERTING_CAST_KINDS:
        inner = [c for c in n.get("inner", []) if c.get("kind") != "BuiltinAttr"]
        if n.get("castKind") == "NullToPointer":
            # `bias != 0` on a pointer: null-pointer constant, same guard
            # machinery as `!= nullptr`.
            return {"e": "nullptr"}
        return {"e": "i2f", "a": expr(inner[0])}

    if k == "IntegerLiteral":
        return {"e": "lit_i", "v": int(n["value"])}
    if k == "FloatingLiteral":
        return {"e": "lit_f", "v": float(n["value"])}
    if k == "CXXBoolLiteralExpr":
        return {"e": "lit_b", "v": bool(n["value"])}

    if k == "DeclRefExpr":
        if n["referencedDecl"]["name"] == "warpSize":
            # CUDA builtin: 32 on every NVIDIA architecture; a pinned
            # constant of the platform model (like the lockstep width).
            return {"e": "lit_i", "v": 32}
        return {"e": "var", "n": n["referencedDecl"]["name"]}

    if k == "PseudoObjectExpr":
        # clang represents `blockIdx.x` as a FOUR-node subtree:
        #   PseudoObjectExpr
        #     MSPropertyRefExpr
        #       OpaqueValueExpr : const __cuda_builtin_blockIdx_t
        #     CallExpr -> __fetch_builtin_x
        # The struct type names the variable, the callee name names the dimension.
        # We collapse the whole subtree to a single leaf.
        struct_name, dim = None, None
        def scan(x):
            nonlocal struct_name, dim
            if not isinstance(x, dict):
                return
            t = ((x.get("type") or {}).get("desugaredQualType")
                 or (x.get("type") or {}).get("qualType") or "")
            for cand in ("blockIdx", "threadIdx", "blockDim", "gridDim"):
                if f"__cuda_builtin_{cand}_t" in t:
                    struct_name = cand
            for cand_name in (x.get("name") or "",
                              (x.get("referencedDecl") or {}).get("name") or ""):
                if cand_name.startswith("__fetch_builtin_"):
                    dim = cand_name[len("__fetch_builtin_"):]
            for c in x.get("inner", []) or []:
                scan(c)
        scan(n)
        if struct_name and dim:
            return {"e": "builtin", "n": f"{struct_name}.{dim}"}
        raise OutOfFragment("pseudo-object", f"{struct_name}/{dim}")

    if k == "MemberExpr":
        # CUDA builtin: threadIdx.x etc.
        base = strip_casts(n["inner"][0])
        bt = (base.get("type") or {}).get("qualType", "").split("::")[-1].strip()
        key = (bt, n.get("name"))
        if key in CUDA_BUILTINS:
            return {"e": "builtin", "n": CUDA_BUILTINS[key]}
        base_ref = strip_casts(n["inner"][0]) if n.get("inner") else {}
        if base_ref.get("kind") == "DeclRefExpr" \
                and base_ref["referencedDecl"]["name"] in _VEC \
                and n.get("name") in ("x", "y", "z", "w"):
            # lane access on a desugared vector local: v.y -> v__1
            return {"e": "var",
                    "n": f'{base_ref["referencedDecl"]["name"]}__'
                         f'{_LANES.index(n["name"])}'}
        if base_ref.get("kind") == "ArraySubscriptExpr" \
                and n.get("name") in ("x", "y", "z", "w"):
            vb, vidx = _subscript_chain(base_ref)
            if vb.get("kind") == "DeclRefExpr" \
                    and vb["referencedDecl"]["name"] in _VEC_PTRS \
                    and len(vidx) == 1:
                # p[i].y on a float4* local -> load p[4*i + 1]
                nm = vb["referencedDecl"]["name"]
                lanes = _VEC_PTRS[nm]
                return {"e": "load", "a": nm,
                        "i": {"e": "bin", "op": "+",
                              "a": {"e": "bin", "op": "*", "a": expr(vidx[0]),
                                    "b": {"e": "lit_i", "v": lanes}},
                              "b": {"e": "lit_i",
                                    "v": _LANES.index(n["name"])}}}
        raise OutOfFragment("struct field access", f"{bt}.{n.get('name')}")

    if k == "__VCG_TMP":
        return {"e": "var", "n": n["name"]}
    if k == "__VCG_INLINED":
        return n["ir"]

    if k == "ArraySubscriptExpr":
        nm, idx = _flat_subscript(n)
        return {"e": "load", "a": nm, "i": idx}

    if k == "UnaryOperator":
        op = n["opcode"]
        if op == "*":
            try:
                return _lane_load(n["inner"][0], 0)
            except OutOfFragment:
                pass
            # fall through to the legacy limited forms below
            _ = 0  # pointer deref -> load at 0
            tgt = strip_casts(n["inner"][0])
            if tgt.get("kind") == "BinaryOperator" and tgt["opcode"] == "+":
                a, b = [strip_casts(c) for c in tgt["inner"][:2]]
                if a.get("kind") == "DeclRefExpr":
                    return {"e": "load", "a": a["referencedDecl"]["name"], "i": expr(b)}
            if tgt.get("kind") == "DeclRefExpr":
                return {"e": "load", "a": tgt["referencedDecl"]["name"],
                        "i": {"e": "lit_i", "v": 0}}
            raise OutOfFragment("pointer dereference form")
        if op in ("-", "!"):
            return {"e": "un", "op": op, "a": expr(n["inner"][0])}
        if op == "&":
            # &arr[i][j].. as a pointer VALUE (ptr-local initialisers):
            # denote it base + flat-offset; the emitter's alias resolution
            # peels exactly this shape.
            tgt = _strip_all_casts(n["inner"][0])
            if tgt.get("kind") == "ArraySubscriptExpr":
                nm, idx = _flat_subscript(tgt)
                return {"e": "bin", "op": "+",
                        "a": {"e": "var", "n": nm}, "b": idx}
        raise OutOfFragment("unary operator", op)

    if k == "BinaryOperator":
        op = n["opcode"]
        if op not in BIN_OPS:
            raise OutOfFragment("binary operator", op)
        a, b = n["inner"][:2]
        return {"e": "bin", "op": op, "a": expr(a), "b": expr(b)}

    if k == "ConditionalOperator":
        c, t, f = n["inner"][:3]
        return {"e": "sel", "c": expr(c), "t": expr(t), "f": expr(f)}

    if k in ("CallExpr", "CXXMemberCallExpr", "CXXOperatorCallExpr"):
        callee = strip_casts(n["inner"][0])
        name = (callee.get("referencedDecl") or {}).get("name", "?")
        if name == "__shfl_xor_sync":
            sargs = [strip_casts(a) for a in n["inner"][1:]]
            if len(sargs) not in (3, 4):
                raise OutOfFragment("warp shuffle arity", name)
            mask = sargs[0]
            mv = mask.get("value") if mask.get("kind") == "IntegerLiteral" else None
            if mv is None or int(mv) not in (0xFFFFFFFF, -1):
                raise OutOfFragment("warp shuffle", "non-literal or partial mask")
            if len(sargs) == 4:
                w = sargs[3]
                if not (w.get("kind") == "CXXDefaultArgExpr"
                        or (w.get("kind") == "IntegerLiteral"
                            and int(w.get("value", 0)) == 32)):
                    raise OutOfFragment("warp shuffle", "non-default width")
            _L2FLAG[0] = True
            return {"e": "shfl_xor", "v": expr(sargs[1]), "off": expr(sargs[2])}
        if name == "__shfl_sync":
            sargs = [strip_casts(a) for a in n["inner"][1:]]
            if len(sargs) not in (3, 4):
                raise OutOfFragment("warp shuffle arity", name)
            mask = sargs[0]
            mv = mask.get("value") if mask.get("kind") == "IntegerLiteral" else None
            if mv is None or int(mv) not in (0xFFFFFFFF, -1):
                raise OutOfFragment("warp shuffle", "non-literal or partial mask")
            if len(sargs) == 4:
                w = sargs[3]
                if not (w.get("kind") == "CXXDefaultArgExpr"
                        or (w.get("kind") == "IntegerLiteral"
                            and int(w.get("value", 0)) == 32)):
                    raise OutOfFragment("warp shuffle", "non-default width")
            _L2FLAG[0] = True
            return {"e": "shfl_idx", "v": expr(sargs[1]), "off": expr(sargs[2])}
        if name == "__shfl_down_sync":
            # full-mask warp shuffle-down. Accepted only with the full mask
            # (0xffffffff) and default width 32: partial masks/widths change
            # which lanes exchange. The emitter rewrites it to a shared-memory
            # round-trip at a lockstep point (see _rewrite_warp_shuffles).
            sargs = [strip_casts(a) for a in n["inner"][1:]]
            if len(sargs) not in (3, 4):
                raise OutOfFragment("warp shuffle arity", name)
            mask = sargs[0]
            mv = mask.get("value") if mask.get("kind") == "IntegerLiteral" else None
            if mv is None or int(mv) not in (0xFFFFFFFF, -1):
                raise OutOfFragment("warp shuffle", "non-literal or partial mask")
            if len(sargs) == 4:
                w = sargs[3]
                if not (w.get("kind") == "CXXDefaultArgExpr"
                        or (w.get("kind") == "IntegerLiteral"
                            and int(w.get("value", 0)) == 32)):
                    raise OutOfFragment("warp shuffle", "non-default width")
            _L2FLAG[0] = True
            return {"e": "shfl_down", "v": expr(sargs[1]), "off": expr(sargs[2])}
        if name in _HELPERS:
            inl = _helper_expr_inline(name, n["inner"][1:])
            if inl is not None:
                return inl
            raise OutOfFragment("helper call nested in expression", name)
        if name in ("min", "max") and len(n.get("inner", [])) == 3:
            # ::min/::max fold to SELECTION with the std definitions
            # (min = (b < a) ? b : a; max = (a < b) ? b : a) -- exact for
            # integers, and for floats this is what ::min IS (not fminf:
            # no NaN-dropping semantics smuggled in).
            a1 = expr(n["inner"][1])
            b1 = expr(n["inner"][2])
            if name == "min":
                return {"e": "sel",
                        "c": {"e": "bin", "op": "<", "a": b1, "b": a1},
                        "t": b1, "f": a1}
            return {"e": "sel",
                    "c": {"e": "bin", "op": "<", "a": a1, "b": b1},
                    "t": b1, "f": a1}
        if name not in PURE_MATH:
            raise OutOfFragment("call", name)
        if name == "__ldg":                    # read-only cache load == plain load
            if len(n["inner"]) < 2:
                raise OutOfFragment("call", "__ldg arity")
            return _lane_load(n["inner"][1], 0)
        args = [expr(a) for a in n["inner"][1:]]
        return {"e": "pure", "f": _DBL_ALIAS.get(name, name), "args": args}

    if n.get("castKind") == "NullToPointer" or \
            (k == "ImplicitCastExpr"
             and n.get("castKind") == "NullToPointer"):
        # `bias != 0` on a pointer: the 0 is a null-pointer constant (clang
        # marks the cast NullToPointer); same guard as `!= nullptr`.
        return {"e": "nullptr"}
    if k in ("CXXNullPtrLiteralExpr", "GNUNullExpr"):
        # `bias != nullptr` guards (optional-bias convolutions). The literal is
        # only meaningful as a comparison operand against a pointer PARAMETER;
        # the emitter turns that comparison into a `has_<param> : Bool` method
        # parameter and rejects every other use.
        return {"e": "nullptr"}

    _dbg_loc(n)
    raise OutOfFragment("expression", k)


NULL = {"kind": "NullStmt"}


def stmt(n) -> dict:
    if n.get("kind") == "AttributedStmt":
        # `#pragma unroll` etc. wrap the loop in an AttributedStmt; the
        # attribute is a performance hint with no semantics -- unwrap.
        inner = [c for c in n.get("inner", []) if c.get("kind") != "LoopHintAttr"]
        if len(inner) == 1:
            return stmt(inner[0])
    # clang emits JSON `null` for absent for-loop init / condition-variable slots
    if not isinstance(n, dict) or not n.get("kind"):
        return {"s": "skip"}          # clang emits kind-less dicts for absent slots
    k = n.get("kind")

    if k == "CompoundStmt":
        return {"s": "seq", "body": [stmt(c) for c in n.get("inner", [])]}

    if k == "DeclStmt":
        out = []
        for d in n.get("inner", []):
            if d.get("kind") != "VarDecl":
                raise OutOfFragment("declaration", d.get("kind"))
            if "__shared__" in json.dumps(d.get("inner", []))[:200]:
                raise OutOfFragment("shared memory")
            vt = _dequal((d.get("type") or {}).get("qualType", ""))
            vp = vt.rstrip()
            if vp.endswith("*") and vp.rstrip("* ").strip() in _VEC_TYPES:
                # const float4* p = reinterpret_cast<const float4*>(P);
                # an ordinary ptr-local over floats; subscripts scale by the
                # lane count at use sites (see _VEC_PTRS consumers).
                _L2FLAG[0] = True
                _VEC_PTRS[d["name"]] = _VEC_TYPES[vp.rstrip("* ").strip()]
                init = [c for c in d.get("inner", [])
                        if isinstance(c, dict)
                        and not str(c.get("kind", "")).endswith("Attr")]
                iv = None
                if init:
                    # _peel_ptr understands every accepted pointer shape --
                    # casts, vec-array bases, vec-unit arithmetic (scaled),
                    # partial-rank decay -- and refuses the rest by name.
                    _nm2, _off2 = _peel_ptr(init[0])
                    iv = ({"e": "var", "n": _nm2} if _off2 is None else
                          {"e": "bin", "op": "+",
                           "a": {"e": "var", "n": _nm2}, "b": _off2})
                out.append({"s": "decl", "n": d["name"], "t": "ptr f32",
                            "init": iv})
                continue
            if vt in _VEC_TYPES:
                # float4 v = *reinterpret_cast<const float4*>(P);  -> 4 scalar
                # lanes v__0..v__3. Value-identical to the vector load; the
                # 16-byte alignment requirement is a runtime property outside
                # the model (no UB modeling), same status as launch pins.
                lanes = _VEC_TYPES[vt]
                _L2FLAG[0] = True
                _VEC[d["name"]] = lanes
                init = [c for c in d.get("inner", [])
                        if isinstance(c, dict)
                        and not str(c.get("kind", "")).endswith("Attr")]
                for k2 in range(lanes):
                    iv = _vec_rhs_lane(init[0], k2) if init else \
                        {"e": "lit_f", "v": 0.0}
                    out.append({"s": "decl", "n": f'{d["name"]}__{k2}',
                                "t": "f32", "init": iv})
                continue
            _VEC.pop(d.get("name"), None)   # scalar redecl kills vec status
            _qt = _dequal((d.get("type") or {}).get("qualType", ""))
            _am = ARR_RE.match(_qt)
            if _am and _am.group(1).strip() in _VEC_TYPES:
                # vector-element array: flatten to lanes*N floats.
                lanes_a = _VEC_TYPES[_am.group(1).strip()]
                dims_a = [int(x) for x in re.findall(r"\[\s*(\d+)\s*\]",
                                                     _am.group(2))]
                tot = lanes_a
                for x in dims_a:
                    tot *= x
                _VEC_ARRS[d["name"]] = lanes_a
                _L2FLAG[0] = True
                shared_a = any(isinstance(c, dict)
                               and c.get("kind") == "CUDASharedAttr"
                               for c in d.get("inner", []))
                out.append({"s": "arrdecl", "n": d["name"], "elem": "f32",
                            "size": tot, "extern": False,
                            "shape": str(tot), "shared": shared_a})
                continue
            ty = ty_of(d)
            if ty.startswith("arr "):
                _, elem, total, shape = ty.split(" ")
                shared = any(isinstance(c, dict) and c.get("kind") == "CUDASharedAttr"
                             for c in d.get("inner", []))
                if elem == "i32":
                    _L2FLAG[0] = True
                out.append({"s": "arrdecl", "n": d["name"], "elem": elem,
                            "size": None if total == "EXTERN" else int(total),
                            "extern": total == "EXTERN",
                            "shape": shape, "shared": shared})
                continue
            # Attribute nodes (BuiltinAttr, CUDASharedAttr, AlignedAttr, ...) are not
            # initialisers; a scalar `__shared__ float carry;` carries one and it was
            # being mistaken for an initialising expression.
            init = [c for c in d.get("inner", [])
                    if isinstance(c, dict) and not str(c.get("kind", "")).endswith("Attr")]
            if init and ty.startswith("ptr"):
                i0p = _strip_all_casts(init[0])
                ir0 = init[0] if not isinstance(init[0], list) else init[0][0]
                if ir0.get("kind") in ("CStyleCastExpr",
                                       "CXXReinterpretCastExpr") \
                        and i0p.get("kind") == "DeclRefExpr":
                    # float* view of an array (reinterpret_cast<float*>(sw)):
                    # the model is already flat floats, so the alias is the
                    # bare array (unit-true; scaling only exists at floatN*).
                    out.append({"s": "decl", "n": d["name"], "t": ty,
                                "init": {"e": "var",
                                         "n": i0p["referencedDecl"]["name"]}})
                    continue
                if i0p.get("kind") == "ArraySubscriptExpr":
                    bse, ixs = _subscript_chain(i0p)
                    if bse.get("kind") == "DeclRefExpr" \
                            and ixs and len(ixs) < len(_extents_of(bse)):
                        # row-pointer decay: const float* wk = s_w[ci];
                        try:
                            _nm3, _off3 = _peel_ptr(init[0])
                            out.append({"s": "decl", "n": d["name"], "t": ty,
                                        "init": {"e": "bin", "op": "+",
                                                 "a": {"e": "var", "n": _nm3},
                                                 "b": _off3}})
                            continue
                        except OutOfFragment:
                            pass
            if init:
                hz = _hoist_nested(init[0])
                if hz and not (strip_casts(init[0]).get("kind")
                               in ("CallExpr", "CXXMemberCallExpr")
                               and (strip_casts(strip_casts(init[0])["inner"][0])
                                    .get("referencedDecl") or {}).get("name", "?")
                               in _HELPERS):
                    pre, iv2 = hz
                    out.append({"s": "seq", "body": pre + [
                        {"s": "decl", "n": d["name"], "t": ty,
                         "init": expr(iv2)}]})
                    continue
                iv = strip_casts(init[0])
                if iv.get("kind") in ("CallExpr", "CXXMemberCallExpr"):
                    cal = strip_casts(iv["inner"][0])
                    cnm = (cal.get("referencedDecl") or {}).get("name", "?")
                    if cnm in _HELPERS:
                        snap = _FRESH[0]
                        try:
                            inl = _helper_expr_inline(cnm, iv["inner"][1:])
                        except OutOfFragment:
                            # composed args (helper-in-helper): fall through to
                            # the statement-inline path with hoisted args.
                            inl, _FRESH[0] = None, snap
                        if inl is None:
                            # statement-bodied helper: T x = f(args)
                            rv = f"{d['name']}"
                            pre_a, wargs = _hoist_args(iv["inner"][1:])
                            body = [{"s": "decl", "n": rv, "t": ty,
                                     "init": None}]
                            body += pre_a
                            body += _inline_helper_stmts(cnm, wargs, rv)
                            out.append({"s": "seq", "body": body})
                            continue
            out.append({"s": "decl", "n": d["name"], "t": ty,
                        "init": expr(init[0]) if init else None})
        return out[0] if len(out) == 1 else {"s": "seq", "body": out}

    if k == "BinaryOperator" and n["opcode"] == "=":
        lhs, rhs = n["inner"][:2]
        hz = _hoist_nested(rhs)
        if hz:
            pre, rhs2 = hz
            return {"s": "seq", "body": pre + [stmt(
                {"kind": "BinaryOperator", "opcode": "=",
                 "inner": [n["inner"][0], rhs2]})]}
        lhs = strip_casts(lhs)
        lt = _lane_target(lhs)
        if lt is not None:
            kind, payload = lt
            if kind == "var":
                return {"s": "assign", "n": payload, "v": expr(rhs)}
            nm, idx = payload
            return {"s": "store", "a": nm, "i": idx, "v": expr(rhs)}
        if lhs.get("kind") == "DeclRefExpr" \
                and lhs["referencedDecl"]["name"] in _VEC:
            vn = lhs["referencedDecl"]["name"]
            return {"s": "seq", "body": [
                {"s": "assign", "n": f"{vn}__{kk}", "v": _vec_rhs_lane(rhs, kk)}
                for kk in range(_VEC[vn])]}
        if lhs.get("kind") == "ArraySubscriptExpr":
            vb, vidx = _subscript_chain(lhs)
            if vb.get("kind") == "DeclRefExpr" \
                    and vb["referencedDecl"]["name"] in _VEC_PTRS \
                    and len(vidx) == 1:
                nm = vb["referencedDecl"]["name"]
                lanes = _VEC_PTRS[nm]
                body = []
                for kk in range(lanes):
                    idx = {"e": "bin", "op": "+",
                           "a": {"e": "bin", "op": "*", "a": expr(vidx[0]),
                                 "b": {"e": "lit_i", "v": lanes}},
                           "b": {"e": "lit_i", "v": kk}}
                    body.append({"s": "store", "a": nm, "i": idx,
                                 "v": _vec_rhs_lane(rhs, kk)})
                return {"s": "seq", "body": body}
        if lhs.get("kind") == "ArraySubscriptExpr":
            nm, idx = _flat_subscript(lhs)
            rr = strip_casts(rhs)
            if rr.get("kind") in ("CallExpr", "CXXMemberCallExpr") and rr.get("inner"):
                cal = strip_casts(rr["inner"][0])
                cnm = (cal.get("referencedDecl") or {}).get("name", "?")
                if cnm in _HELPERS \
                        and _helper_expr_inline(cnm, rr["inner"][1:]) is None:
                    # store of a statement-bodied helper: temp + inline + store
                    _FRESH[0] += 1
                    tv = f"{cnm}__st{_FRESH[0]}"
                    body = [{"s": "decl", "n": tv, "t": "f32", "init": None}]
                    body += _inline_helper_stmts(cnm, rr["inner"][1:], tv)
                    body.append({"s": "store", "a": nm, "i": idx,
                                 "v": {"e": "var", "n": tv}})
                    return {"s": "seq", "body": body}
            return {"s": "store", "a": nm, "i": idx, "v": expr(rhs)}
        if lhs.get("kind") == "DeclRefExpr":
            lname = lhs["referencedDecl"]["name"]
            rr = strip_casts(rhs)
            if rr.get("kind") in ("CallExpr", "CXXMemberCallExpr"):
                cal = strip_casts(rr["inner"][0])
                cnm = (cal.get("referencedDecl") or {}).get("name", "?")
                if cnm in _HELPERS                         and _helper_expr_inline(cnm, rr["inner"][1:]) is None:
                    return {"s": "seq",
                            "body": _inline_helper_stmts(cnm, rr["inner"][1:],
                                                         lname)}
            if lname in _VEC:
                # vector reassignment: v = *reinterpret_cast<...>(P) etc.
                return {"s": "seq", "body": [
                    {"s": "assign", "n": f"{lname}__{k2}",
                     "v": _vec_rhs_lane(rhs, k2)} for k2 in range(_VEC[lname])]}
            return {"s": "assign", "n": lname, "v": expr(rhs)}
        if lhs.get("kind") == "UnaryOperator" and lhs.get("opcode") == "*":
            # deref store: *reinterpret_cast<floatN*>(P) = RHS  /  *p = v
            ptee = _dequal((lhs["inner"][0].get("type") or {})
                           .get("qualType", "")).rstrip("* ").strip()
            nm, off = _peel_ptr(lhs["inner"][0])
            lanes = _VEC_TYPES.get(ptee.replace("const ", "").strip())
            if lanes:
                body = []
                for k2 in range(lanes):
                    idx = {"e": "lit_i", "v": k2} if off is None else \
                        ({"e": "bin", "op": "+", "a": off,
                          "b": {"e": "lit_i", "v": k2}} if k2 else off)
                    body.append({"s": "store", "a": nm, "i": idx,
                                 "v": _vec_rhs_lane(rhs, k2)})
                return {"s": "seq", "body": body}
            idx = off if off is not None else {"e": "lit_i", "v": 0}
            return {"s": "store", "a": nm, "i": idx, "v": expr(rhs)}
        raise OutOfFragment("assignment target", lhs.get("kind"))

    if k == "CompoundAssignOperator":
        lhs, rhs = n["inner"][:2]
        hz = _hoist_nested(rhs)
        if hz:
            pre, rhs2 = hz
            return {"s": "seq", "body": pre + [stmt(
                {**n, "inner": [n["inner"][0], rhs2]})]}
        lhs = strip_casts(lhs)
        op = n["opcode"].rstrip("=")
        if lhs.get("kind") == "DeclRefExpr" \
                and lhs["referencedDecl"]["name"] in _VEC:
            vn = lhs["referencedDecl"]["name"]
            return {"s": "seq", "body": [
                {"s": "assign", "n": f"{vn}__{kk}",
                 "v": {"e": "bin", "op": op,
                       "a": {"e": "var", "n": f"{vn}__{kk}"},
                       "b": _vec_rhs_lane(rhs, kk)}}
                for kk in range(_VEC[vn])]}
        lt = _lane_target(lhs)
        if lt is not None:
            kind, payload = lt
            if kind == "var":
                return {"s": "assign", "n": payload,
                        "v": {"e": "bin", "op": op,
                              "a": {"e": "var", "n": payload}, "b": expr(rhs)}}
            nm, idx = payload
            return {"s": "store", "a": nm, "i": idx,
                    "v": {"e": "bin", "op": op,
                          "a": {"e": "load", "a": nm, "i": idx},
                          "b": expr(rhs)}}
        if lhs.get("kind") == "DeclRefExpr":
            nm = lhs["referencedDecl"]["name"]
            return {"s": "assign", "n": nm,
                    "v": {"e": "bin", "op": op, "a": {"e": "var", "n": nm}, "b": expr(rhs)}}
        if lhs.get("kind") == "ArraySubscriptExpr":
            # `sdata[i] += v`  ==>  store sdata[i] (load sdata[i] `op` v)
            ld = expr(lhs)                      # reuses the 1-D / 2-D index logic
            if ld.get("e") != "load":
                raise OutOfFragment("compound assignment target", "array form")
            return {"s": "store", "a": ld["a"], "i": ld["i"],
                    "v": {"e": "bin", "op": op, "a": ld, "b": expr(rhs)}}
        raise OutOfFragment("compound assignment target", lhs.get("kind"))

    if k == "IfStmt":
        inner = n.get("inner", [])
        cond, then = inner[0], inner[1]
        els = inner[2] if len(inner) > 2 else None
        return {"s": "ite", "c": expr(cond), "t": stmt(then),
                "e": stmt(els) if els is not None else {"s": "skip"}}

    if k == "ForStmt":
        # clang order: init, cond-var, cond, inc, body  (missing parts are NullStmt)
        # clang emits [init, cond-var, cond, inc, body]; parts may be absent for
        # grid-stride loops like `for (; idx < n; idx += stride)`.
        inner = [c if isinstance(c, dict) and c.get("kind") else NULL
                 for c in n.get("inner", [])]
        if len(inner) < 2:
            raise OutOfFragment("for-loop shape", f"{len(inner)} children")
        body = inner[-1]
        inc  = inner[-2] if len(inner) >= 3 else NULL
        cond = inner[-3] if len(inner) >= 4 else NULL
        init = inner[0] if len(inner) >= 5 else NULL
        return {"s": "for",
                "init": stmt(init) if init.get("kind") != "NullStmt" else {"s": "skip"},
                "cond": expr(cond) if cond.get("kind") != "NullStmt" else None,
                "step": stmt(inc) if inc.get("kind") != "NullStmt" else {"s": "skip"},
                "body": stmt(body)}

    if k == "UnaryOperator":
        # `i++` / `++i` / `i--` in STATEMENT position (loop increments, mostly).
        # Handled here as well as in expr position; without this, 8 of 13 corpus
        # kernels were rejected purely because their for-loops use `++`.
        op = n.get("opcode")
        tgt = strip_casts(n["inner"][0]) if n.get("inner") else {}
        if op in ("++", "--") and tgt.get("kind") == "DeclRefExpr":
            nm = tgt["referencedDecl"]["name"]
            return {"s": "assign", "n": nm,
                    "v": {"e": "bin", "op": "+" if op == "++" else "-",
                          "a": {"e": "var", "n": nm},
                          "b": {"e": "lit_i", "v": 1}}}
        raise OutOfFragment("unary statement", str(op))

    if k == "CallExpr" and n.get("inner"):
        callee = strip_casts(n["inner"][0])
        nm = (callee.get("referencedDecl") or {}).get("name", "")
        if nm in ("atomicAdd", "atomicMin", "atomicMax", "atomicSub", "atomicExch"):
            # Under sequentialisation an atomic read-modify-write is just a
            # read-modify-write: there is no concurrency left to serialise. The
            # translation is sound for an EXACT scalar model (Int / Rat), where the
            # combining operation is associative and commutative so the final value is
            # order-independent.
            #
            # It is NOT sound for IEEE floats: float addition is neither associative nor
            # commutative under rounding, so a parallel `atomicAdd` has an
            # order-dependent -- i.e. nondeterministic -- result, and no single
            # sequential order reproduces it. Kernels using float atomics are therefore
            # marked ARITHMETIC and carry the float-transfer warning.
            args = [strip_casts(c) for c in n["inner"][1:]]
            if len(args) != 2:
                raise OutOfFragment("atomic arity", nm)
            tgt = args[0]
            if tgt.get("kind") == "UnaryOperator" and tgt.get("opcode") == "&":
                tgt = strip_casts(tgt["inner"][0])
            if tgt.get("kind") == "ArraySubscriptExpr":
                ld = expr(tgt)
            elif tgt.get("kind") == "DeclRefExpr":
                # bare pointer target: atomicAdd(out, v) === atomicAdd(&out[0], v)
                ld = {"e": "load", "a": tgt["referencedDecl"]["name"],
                      "i": {"e": "lit_i", "v": 0}}
            else:
                # pointer-arithmetic target (atomicAdd(dst + c0, v), incl.
                # through pointer locals): the shared pointer machinery
                # resolves every accepted shape or refuses by name.
                try:
                    _anm, _aoff = _peel_ptr(args[0])
                except OutOfFragment:
                    raise OutOfFragment("atomic target", "expected &array[i]")
                ld = {"e": "load", "a": _anm,
                      "i": _aoff if _aoff is not None
                      else {"e": "lit_i", "v": 0}}
            combine = {"atomicAdd": "+", "atomicSub": "-"}.get(nm)
            val = expr(args[1])
            if combine:
                newv = {"e": "bin", "op": combine, "a": ld, "b": val}
            elif nm == "atomicExch":
                newv = val
            else:                                   # atomicMin / atomicMax
                cmp_op = "<" if nm == "atomicMin" else ">"
                newv = {"e": "sel",
                        "c": {"e": "bin", "op": cmp_op, "a": val, "b": ld},
                        "t": val, "f": ld}
            return {"s": "store", "a": ld["a"], "i": ld["i"], "v": newv}
        if nm in ("__syncthreads", "__syncwarp", "__barrier_sync"):
            # Not an unsupported call: under race-freedom a barrier is a
            # SEQUENTIALISATION BOUNDARY, so it becomes its own statement kind and the
            # emitter splits the thread loop into one phase per barrier.
            return {"s": "barrier"}

    if k == "CXXOperatorCallExpr" and len(n.get("inner", [])) >= 3:
        opname = (strip_casts(n["inner"][0]).get("referencedDecl") or {}).get("name", "")
        if opname == "operator=":
            return stmt({"kind": "BinaryOperator", "opcode": "=",
                         "inner": [n["inner"][1], n["inner"][2]]})
        if opname.startswith("operator") and opname.endswith("=") \
                and opname not in ("operator==", "operator<=", "operator>=",
                                   "operator!=") and opname[8:-1] in BIN_OPS:
            return stmt({"kind": "CompoundAssignOperator",
                         "opcode": opname[8:],
                         "inner": [n["inner"][1], n["inner"][2]]})

    if k in ("CallExpr", "CXXMemberCallExpr", "CXXOperatorCallExpr"):
        callee = strip_casts(n["inner"][0])
        cname = (callee.get("referencedDecl") or {}).get("name", "?")
        if cname in _HELPERS:
            # Tier C: void helper at statement position (tile loaders etc.);
            # pointer args bind to their arrays, body inlined with fresh names.
            body = _inline_helper_stmts(cname, n["inner"][1:], None)
            return {"s": "seq", "body": body}

    if k in ("ExprWithCleanups", "ConstantExpr", "MaterializeTemporaryExpr"):
        inner = [c for c in n.get("inner", []) if isinstance(c, dict)]
        if inner:
            return stmt(inner[0])
        return {"s": "skip"}

    if k in ("NullStmt",):
        return {"s": "skip"}
    if k == "ReturnStmt":
        val = [c for c in n.get("inner", []) if isinstance(c, dict)]
        if val:
            # Hoist un-inlinable nested helper calls out of the return value
            # (helper bodies composing stmt-bodied helpers: mish = v *
            # tanhf(softplus(v))). No-op when nothing needs hoisting.
            hz = _hoist_nested(val[0])
            if hz:
                pre_r, rv2 = hz
                return {"s": "seq",
                        "body": pre_r + [stmt({**n, "inner": [rv2]})]}
            v0 = strip_casts(val[0])
            if v0.get("kind") in ("CallExpr", "CXXMemberCallExpr") and v0.get("inner"):
                cal = strip_casts(v0["inner"][0])
                cnm = (cal.get("referencedDecl") or {}).get("name", "")
                if cnm.startswith("atomic"):
                    # `return atomicAdd(p, v);` -- keep the side effect, return
                    # the pre-update value (the atomic's result).
                    st = stmt({**v0, "kind": "CallExpr"})
                    if st.get("s") != "store":
                        raise OutOfFragment("atomic", "unsupported return form")
                    _FRESH[0] += 1
                    tv = f"{cnm}__ret{_FRESH[0]}"
                    return {"s": "seq", "body": [
                        {"s": "decl", "n": tv, "t": "f32",
                         "init": {"e": "load", "a": st["a"], "i": st["i"]}},
                        st, {"s": "ret", "v": {"e": "var", "n": tv}}]}
            return {"s": "ret", "v": expr(v0)}
        return {"s": "ret"}
    if k == "ContinueStmt":
        # Bound to the innermost loop; the emitter eliminates it structurally
        # (guard-fold), it never reaches emission as a statement of its own.
        return {"s": "continue"}
    if k == "BreakStmt":
        # Eliminated by the emitter via a fresh loop flag; see clang_to_velvet.
        return {"s": "break"}

    tag = f"CallExpr:{(strip_casts(n['inner'][0]).get('referencedDecl') or {}).get('name')}" \
        if k == "CallExpr" and n.get("inner") else k
    if k == "BinaryOperator" and n.get("opcode") == ",":
        # comma operator at statement position (multi-update for-steps):
        # evaluate both sides for effect, in order.
        a, b = n["inner"][:2]
        return {"s": "seq", "body": [stmt(a), stmt(b)]}
    if k in ("CStyleCastExpr", "CXXStaticCastExpr"):
        qt = _dequal((n.get("type") or {}).get("qualType", ""))
        if qt == "void":
            return stmt(NULL)   # (void)unused;  -- explicit discard, no-op
    _dbg_loc(n)
    raise OutOfFragment(OUT_OF_FRAGMENT.get(tag, "statement"), k)


def convert_kernel(fn: dict) -> dict:
    _VEC.clear()                       # vector-local registry is per kernel
    _VEC_PTRS.clear()
    _VEC_ARRS.clear()
    _L2FLAG[0] = False
    params, body = [], None
    for c in fn.get("inner", []):
        if c.get("kind") == "ParmVarDecl":
            pt = ty_of(c)
            if pt.startswith("vecptr "):
                _VEC_PTRS[c.get("name", "_")] = int(pt.split()[1])
                pt = "ptr f32"
            params.append({"n": c.get("name", "_"), "t": pt})
        elif c.get("kind") == "CompoundStmt":
            body = c
    if body is None:
        raise OutOfFragment("kernel without body")
    body_ir = stmt(body)
    # UNIVERSAL uniquification: per-name analyses downstream are only sound
    # when a name denotes ONE variable. Previously gated to new-fragment
    # kernels for byte-stability; the tree-as-golden regression discipline
    # replaced that need, and the gate was the root of the tiled-conv/gemm
    # inference seams (distinct same-named locals merging classifications).
    body_ir = _uniquify_locals(body_ir,
                               {p_["n"] for p_ in params})
    dev_used: dict = {}
    if _DEVICE_GLOBALS:
        used9: set = set()
        def _arrs9(x):
            if isinstance(x, list):
                for y in x:
                    _arrs9(y)
            elif isinstance(x, dict):
                if x.get("e") == "load" or x.get("s") == "store":
                    used9.add(x.get("a"))
                for v in x.values():
                    if isinstance(v, (dict, list)):
                        _arrs9(v)
        _arrs9(body_ir)
        have = {p_["n"] for p_ in params}
        for nm9 in sorted(used9):
            if nm9 in _DEVICE_GLOBALS and nm9 not in have:
                elem9, tot9 = _DEVICE_GLOBALS[nm9]
                params.append({"n": nm9, "t": "ptr f32"})
                dev_used[nm9] = tot9
    return {"name": fn["name"], "params": params, "body": body_ir,
            "l2frag": _L2FLAG[0], "dev_globals": dev_used}


def _uniquify_locals(body, reserved: set):
    """Scope-aware alpha-renaming: every local declaration whose name was
    already used anywhere before it gets a fresh `name__uN`. Applied only to
    new-fragment kernels; per-name analyses downstream (signedness, pins,
    promotion) then coincide with Lean's per-variable typing, and nested
    re-declarations can never shadow."""
    used: set = set(reserved)
    counter: dict = {}
    def fresh(n: str) -> str:
        counter[n] = counter.get(n, 0) + 1
        cand = f"{n}__u{counter[n]}"
        while cand in used:
            counter[n] += 1
            cand = f"{n}__u{counter[n]}"
        return cand
    def sub_expr(x, env):
        if isinstance(x, list):
            return [sub_expr(y, env) for y in x]
        if not isinstance(x, dict):
            return x
        x = {k: sub_expr(v, env) for k, v in x.items()}
        if x.get("e") == "var" and x.get("n") in env:
            x = {**x, "n": env[x["n"]]}
        if (x.get("e") == "load") and x.get("a") in env:
            x = {**x, "a": env[x["a"]]}
        return x
    def walk_stmt(st, env):
        if not isinstance(st, dict):
            return st
        k = st.get("s")
        if k == "seq":
            return {"s": "seq", "body": walk_list(st.get("body", []), env)}
        if k in ("decl", "arrdecl"):
            n = st.get("n")
            init = sub_expr(st.get("init"), env) if st.get("init") is not None else None
            if n in used:
                nn = fresh(n)
                env[n] = nn
            else:
                used.add(n)
                env.pop(n, None)
                nn = n
            out = {**st, "n": env.get(n, nn)}
            if init is not None:
                out["init"] = init
            return out
        if k == "assign":
            return {**st, "n": env.get(st["n"], st["n"]),
                    "v": sub_expr(st.get("v"), env)}
        if k == "store":
            return {**st, "a": env.get(st["a"], st["a"]),
                    "i": sub_expr(st.get("i"), env),
                    "v": sub_expr(st.get("v"), env)}
        if k == "ite":
            return {**st, "c": sub_expr(st.get("c"), env),
                    "t": walk_stmt(st.get("t"), dict(env)) if st.get("t") else st.get("t"),
                    "e": walk_stmt(st.get("e"), dict(env)) if st.get("e") else st.get("e")}
        if k == "for":
            env2 = dict(env)
            init2 = walk_stmt(st.get("init"), env2) if st.get("init") else st.get("init")
            return {**st, "init": init2,
                    "cond": sub_expr(st.get("cond"), env2) if st.get("cond") else None,
                    "step": walk_stmt(st.get("step"), env2) if st.get("step") else st.get("step"),
                    "body": walk_stmt(st.get("body"), env2) if st.get("body") else st.get("body")}
        out = {}
        for kk, v in st.items():
            if kk in ("s",):
                out[kk] = v
            elif isinstance(v, dict) and v.get("s"):
                out[kk] = walk_stmt(v, env)
            elif isinstance(v, list):
                out[kk] = walk_list(v, env) if any(
                    isinstance(y, dict) and y.get("s") for y in v)                     else sub_expr(v, env)
            else:
                out[kk] = sub_expr(v, env)
        return out
    def walk_list(lst, env):
        return [walk_stmt(x, env) if isinstance(x, dict) and x.get("s")
                else sub_expr(x, env) for x in lst]
    return walk_stmt(body, {})


# ---------------------------------------------------------------------------
# Kernel -> Lean
# ---------------------------------------------------------------------------
def lean_expr(e: dict) -> str:
    t = e["e"]
    if t == "lit_i":
        return f'(.lit_i {e["v"]})'
    if t == "lit_f":
        return f'(.lit_f {e["v"]!r})'
    if t == "lit_b":
        return f'(.lit_b {str(e["v"]).lower()})'
    if t == "var":
        return f'(.var "{e["n"]}")'
    if t == "builtin":
        return f'(.builtin "{e["n"]}")'
    if t == "load":
        return f'(.load "{e["a"]}" {lean_expr(e["i"])})'
    if t == "un":
        return f'(.un "{e["op"]}" {lean_expr(e["a"])})'
    if t == "bin":
        return f'(.bin "{e["op"]}" {lean_expr(e["a"])} {lean_expr(e["b"])})'
    if t == "sel":
        return f'(.sel {lean_expr(e["c"])} {lean_expr(e["t"])} {lean_expr(e["f"])})'
    if t == "pure":
        args = " ".join(lean_expr(a) for a in e["args"])
        return f'(.pure "{e["f"]}" [{", ".join(lean_expr(a) for a in e["args"])}])'
    raise OutOfFragment("lean expr", t)


def lean_stmt(s: dict, ind: int = 4) -> str:
    p = " " * ind
    t = s["s"]
    if t == "skip":
        return f"{p}.skip"
    if t == "ret":
        return f"{p}.skip  -- return"
    if t == "seq":
        if not s["body"]:
            return f"{p}.skip"
        if len(s["body"]) == 1:
            return lean_stmt(s["body"][0], ind)
        inner = ",\n".join(lean_stmt(x, ind + 2) for x in s["body"])
        return f"{p}(.seq [\n{inner}\n{p}])"
    if t == "decl":
        init = lean_expr(s["init"]) if s["init"] else "none"
        return f'{p}(.decl "{s["n"]}" .{s["t"].replace("ptr ", "ptr_")} {init})'
    if t == "assign":
        return f'{p}(.assign "{s["n"]}" {lean_expr(s["v"])})'
    if t == "store":
        return f'{p}(.store "{s["a"]}" {lean_expr(s["i"])} {lean_expr(s["v"])})'
    if t == "ite":
        return (f'{p}(.ite {lean_expr(s["c"])}\n'
                f'{lean_stmt(s["t"], ind + 2)}\n{lean_stmt(s["e"], ind + 2)})')
    if t == "for":
        cond = lean_expr(s["cond"]) if s["cond"] else "(.lit_b true)"
        return (f'{p}(.forLoop\n{lean_stmt(s["init"], ind + 2)}\n{p}  {cond}\n'
                f'{lean_stmt(s["step"], ind + 2)}\n{lean_stmt(s["body"], ind + 2)})')
    raise OutOfFragment("lean stmt", t)


def emit_lean(k: dict) -> str:
    ps = ", ".join(f'("{p["n"]}", .{p["t"].replace("ptr ", "ptr_")})' for p in k["params"])
    return (f'-- auto-generated from CUDA via clang AST; do not edit\n'
            f'def {k["name"]} : Kernel :=\n'
            f'  {{ name   := "{k["name"]}"\n'
            f'  , params := [{ps}]\n'
            f'  , body   :=\n{lean_stmt(k["body"], 4)}\n  }}\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?")
    ap.add_argument("--ast")
    ap.add_argument("--out")
    a = ap.parse_args()

    p = pathlib.Path(a.src) if a.src else None
    if a.ast:
        ast = json.loads(pathlib.Path(a.ast).read_text())
        fname = p.name if p else "?"
    else:
        ast = clang_ast(p)
        fname = p.name

    names = global_kernel_names(p.read_text()) if p else set()
    decls = own_decls(ast, fname)
    kernels = [d for d in decls if is_global_kernel(d, names)]
    print(f"clang AST: {len(ast.get('inner', []))} top-level decls, "
          f"{len(decls)} from this file, {len(kernels)} __global__ kernels\n")

    ok, rejected, lean_out = 0, [], []
    for fn in kernels:
        try:
            kern = convert_kernel(fn)
        except OutOfFragment as e:
            rejected.append((fn.get("name"), str(e)))
            print(f"  REJECT  {fn.get('name'):<34} out of fragment: {e}")
            continue
        ok += 1
        lean_out.append(emit_lean(kern))
        nstmt = json.dumps(kern).count('"s":')
        print(f"  ACCEPT  {fn.get('name'):<34} {len(kern['params'])} params, {nstmt} stmt nodes")

    print(f"\n{ok}/{len(kernels)} kernels in fragment")
    if a.out and lean_out:
        pathlib.Path(a.out).write_text("\n".join(lean_out))
        print(f"wrote Lean -> {a.out}")
    elif lean_out:
        print("\n" + "=" * 72 + "\n" + lean_out[0])


if __name__ == "__main__":
    main()
