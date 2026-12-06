"""PyTorch static analyzer: torch.fx -> kv.fxir.v1 JSON.

ProofWright-style front end, capture half. Symbolically traces an nn.Module
with torch.fx, enriches the graph with tensor metadata via ShapeProp, and
serializes the dataflow graph losslessly to JSON.

Design rule: this file contains NO per-operation lowering logic. Targets are
recorded under their fully qualified names (`torch.sigmoid`, `operator.mul`,
`torch.nn.Conv2d`, `Tensor.view`, ...) with args/kwargs verbatim; deciding
what an op *means* is the job of the (trusted, type-checked) Lean-side
translator. A miss there is a loud error; nothing can be silently mistranslated
here because nothing is translated here.

Schema (kv.fxir.v1), one object per graph:
  format: "kv.fxir.v1"
  model_class: python class name of the traced module
  inputs / outputs: node ids
  nodes: [ { id, name, op, target, args, kwargs, tensor_meta, module? } ]
    - op: FX opcode (placeholder | call_function | call_method | call_module
          | get_attr | output)
    - target: qualified name (see above)
    - args/kwargs: JSON values; node references encoded as {"$node": id}
    - tensor_meta: {shape, dtype, stride} from ShapeProp (list of these for
      tuple-valued nodes)
    - module (call_module only): {class, attrs, params} where attrs are the
      module's declared __constants__ (kernel_size, stride, eps, ...) and
      params maps parameter/buffer names to shapes.

Usage:
  fx_analyzer.py <module.py> <ctor> <out.json> --example-shape 16,256
  fx_analyzer.py --all <out_dir>          # sweep level1_wrappers.KERNELS
Multiple example inputs: separate shapes with ';', e.g. "16,256;16,256".
"""

import argparse
import importlib.util
import json
import operator
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp

FORMAT = "kv.fxir.v1"


def _qualified_fn_name(fn) -> str:
    name = getattr(fn, "__name__", None) or str(fn)
    # Prefer the canonical public namespaces over whatever __module__ reports
    # (C bindings report e.g. `torch._C._nn` for `F.gelu`).
    for m in (torch, F, operator):
        if getattr(m, name, None) is fn:
            mname = {"_operator": "operator"}.get(m.__name__, m.__name__)
            return f"{mname}.{name}"
    mod = getattr(fn, "__module__", None)
    return f"{mod}.{name}" if mod else name


def _encode_value(v, node_to_id):
    if isinstance(v, torch.fx.Node):
        return {"$node": node_to_id[v]}
    if isinstance(v, (list, tuple)):
        return [_encode_value(x, node_to_id) for x in v]
    if isinstance(v, dict):
        return {str(k): _encode_value(x, node_to_id) for k, x in v.items()}
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, torch.dtype) or isinstance(v, torch.device):
        return str(v)
    if isinstance(v, torch.Tensor):
        return {"$tensor": {"shape": list(v.shape), "dtype": str(v.dtype)}}
    if v is Ellipsis:
        return {"$ellipsis": True}
    if isinstance(v, slice):
        return {"$slice": [_encode_value(x, node_to_id) for x in (v.start, v.stop, v.step)]}
    raise NotImplementedError(f"kv.fxir: cannot encode value of type {type(v)!r}: {v!r}")


def _encode_tensor_meta(meta):
    if meta is None:
        return None
    # TensorMetadata is itself a NamedTuple, so check for it before generic tuples.
    if isinstance(meta, (list, tuple)) and not hasattr(meta, "shape"):
        return [_encode_tensor_meta(m) for m in meta]
    return {
        "shape": list(meta.shape),
        "dtype": str(meta.dtype),
        "stride": list(meta.stride) if meta.stride is not None else None,
    }


def _module_record(mod) -> dict:
    attrs = {}
    for k in sorted(set(getattr(type(mod), "__constants__", []))):
        try:
            v = getattr(mod, k)
        except AttributeError:
            continue
        try:
            attrs[k] = _encode_value(v, {})
        except NotImplementedError:
            attrs[k] = repr(v)
    params = {n: list(p.shape) for n, p in mod.named_parameters(recurse=True)}
    buffers = {n: list(b.shape) for n, b in mod.named_buffers(recurse=True)}
    cls = type(mod)
    return {
        "class": f"{cls.__module__}.{cls.__name__}",
        "attrs": attrs,
        "params": params,
        "buffers": buffers,
    }


def analyze(model: torch.nn.Module, example_inputs: tuple, fake_mode=None) -> dict:
    """`fake_mode` (a torch FakeTensorMode) lets ShapeProp run on storage-less
    fake tensors, so huge example inputs cost no memory; shapes are unaffected."""
    gm = symbolic_trace(model)
    ShapeProp(gm, fake_mode).propagate(*example_inputs)
    nodes = []
    node_to_id = {}
    inputs = []
    outputs = []
    for node in gm.graph.nodes:
        node_id = len(nodes)
        node_to_id[node] = node_id
        if node.op == "placeholder":
            target = str(node.target)
            inputs.append(node_id)
        elif node.op == "call_function":
            target = _qualified_fn_name(node.target)
        elif node.op == "call_method":
            target = f"Tensor.{node.target}"
        elif node.op in ("call_module", "get_attr"):
            target = str(node.target)
        elif node.op == "output":
            target = "output"
        else:
            raise NotImplementedError(f"kv.fxir: unknown FX opcode {node.op!r}")
        entry = {
            "id": node_id,
            "name": node.name,
            "op": node.op,
            "target": target,
            "args": _encode_value(node.args, node_to_id),
            "kwargs": _encode_value(node.kwargs, node_to_id),
            "tensor_meta": _encode_tensor_meta(node.meta.get("tensor_meta")),
        }
        if node.op == "call_module":
            entry["module"] = _module_record(gm.get_submodule(node.target))
        if node.op == "get_attr":
            attr = gm
            for part in str(node.target).split("."):
                attr = getattr(attr, part)
            if isinstance(attr, torch.Tensor):
                entry["attr_tensor"] = {"shape": list(attr.shape), "dtype": str(attr.dtype)}
        if node.op == "output":
            outputs.append(node_id)
        nodes.append(entry)
    return {
        "format": FORMAT,
        "model_class": type(model).__name__,
        "inputs": inputs,
        "outputs": outputs,
        "nodes": nodes,
    }


def _load_ctor(module_path: str, ctor: str):
    path = Path(module_path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, ctor)


def _parse_shapes(spec: str) -> tuple:
    shapes = [tuple(int(x) for x in s.split(",") if x) for s in spec.split(";") if s]
    return tuple(torch.randn(*s) for s in shapes)


def _write(payload: dict, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description="torch.fx -> kv.fxir.v1 static analyzer")
    parser.add_argument("module", nargs="?", help="Python file containing the model constructor")
    parser.add_argument("ctor", nargs="?", help="Zero-argument model class or constructor name")
    parser.add_argument("json", nargs="?", help="Output JSON path")
    parser.add_argument("--example-shape", help="Input shape(s), e.g. '16,256' or '4,8;4,8'")
    parser.add_argument("--all", metavar="OUT_DIR",
                        help="analyze every kernel in level1_wrappers.KERNELS into OUT_DIR")
    parser.add_argument("--tests", nargs=2, metavar=("SRC_DIR", "OUT_DIR"),
                        help="analyze every SRC_DIR/*.py (Model + EXAMPLE_SHAPE) into OUT_DIR")
    args = parser.parse_args()

    if args.tests:
        src, out = (Path(p) for p in args.tests)
        failures = []
        for path in sorted(src.glob("*.py")):
            try:
                spec = importlib.util.spec_from_file_location(path.stem, path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                # Test modules may supply inputs explicitly (needed when a dtype other
                # than float matters, e.g. integer class indices for cross-entropy);
                # otherwise example inputs are random floats of the declared shapes.
                inputs = getattr(mod, "EXAMPLE_INPUTS", None)
                if inputs is None:
                    shapes = getattr(mod, "EXAMPLE_SHAPES", None) or (mod.EXAMPLE_SHAPE,)
                    inputs = tuple(torch.randn(*s) for s in shapes)
                payload = analyze(mod.Model(), inputs)
                _write(payload, out / f"{path.stem}.fxir.json")
                ops = [n["target"] for n in payload["nodes"]
                       if n["op"] not in ("placeholder", "output")]
                print(f"{path.stem:20} ok    nodes={len(payload['nodes']):2}  ops={ops}")
            except Exception as e:
                failures.append(path.stem)
                print(f"{path.stem:20} FAIL  {type(e).__name__}: {e}")
        if failures:
            raise SystemExit(f"analysis failed for: {', '.join(failures)}")
        return

    if args.all:
        sys.path.insert(0, str(Path(__file__).parent))
        import level1_wrappers as w
        failures = []
        for name, (filename, shape) in w.KERNELS.items():
            try:
                model = getattr(w, name)()
                payload = analyze(model, (torch.randn(*shape),))
                _write(payload, Path(args.all) / f"{name}.fxir.json")
                ops = [n["target"] for n in payload["nodes"]
                       if n["op"] not in ("placeholder", "output")]
                print(f"{name:15} ok    nodes={len(payload['nodes']):2}  ops={ops}")
            except Exception as e:
                failures.append(name)
                print(f"{name:15} FAIL  {type(e).__name__}: {e}")
        if failures:
            raise SystemExit(f"analysis failed for: {', '.join(failures)}")
        return

    if not (args.module and args.ctor and args.json and args.example_shape):
        parser.error("either --all OUT_DIR or: module ctor json --example-shape ...")
    model = _load_ctor(args.module, args.ctor)()
    payload = analyze(model, _parse_shapes(args.example_shape))
    _write(payload, Path(args.json))
    print(f"wrote {len(payload['nodes'])} kv.fxir nodes to {args.json}")


if __name__ == "__main__":
    main()
