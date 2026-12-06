"""Sweep the KernelBench problem set through the fx analyzer.

Runs the kv.fxir.v1 capture (`python/fx_analyzer.analyze`) over every problem in
a KernelBench checkout and writes one artifact per problem to
`KernelBenchIR/level<n>/<problem>.fxir.json`.

KernelBench must be cloned next to this repository:

    parent/
      KernelValidation/   (this repo)
      KernelBench/        https://github.com/ScalingIntelligence/KernelBench

Problems follow KernelBench's convention: a `Model` class, `get_init_inputs()`
for constructor arguments, and `get_inputs()` for example forward inputs. Only
the input *shapes* matter (ShapeProp records per-node tensor metadata), so by
default `get_inputs()` and shape propagation run under FakeTensorMode: tensors
carry shape/dtype/stride but no storage, and KernelBench's multi-GB example
shapes cost nothing. Use --real to fall back to real tensors (e.g. if an op
has no fake-tensor support).

Capture failures (dynamic control flow, unsupported constructs, missing
third-party imports) are reported per problem and do not stop the sweep.
Level 4 (HuggingFace architectures, needs `transformers` + model downloads) is
excluded by default; ask for it with --levels 1 2 3 4.

Usage:
  .venv/bin/python scripts/analyze_kernelbench.py                # levels 1-3
  .venv/bin/python scripts/analyze_kernelbench.py --levels 1     # level 1 only
  .venv/bin/python scripts/analyze_kernelbench.py --kernelbench /path/to/KernelBench
"""

import argparse
import importlib.util
import re
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: E402

import fx_analyzer  # noqa: E402


def _numeric_key(path: Path):
    """Sort '19_ReLU.py' by its number prefix, not lexicographically."""
    m = re.match(r"(\d+)", path.stem)
    return (int(m.group(1)) if m else 1 << 30, path.stem)


def _load_problem(path: Path):
    spec = importlib.util.spec_from_file_location(f"kernelbench_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def analyze_problem(path: Path, out_path: Path, real: bool) -> str:
    mod = _load_problem(path)
    model = mod.Model(*(mod.get_init_inputs() or []))
    if real:
        fake_mode = None
        inputs = tuple(mod.get_inputs())
    else:
        # Fake tensors: get_inputs() factories produce storage-less tensors, and
        # ShapeProp runs the graph on fake copies of the module's parameters.
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        with fake_mode:
            inputs = tuple(mod.get_inputs())
    payload = fx_analyzer.analyze(model, inputs, fake_mode)
    fx_analyzer._write(payload, out_path)
    ops = [n["target"] for n in payload["nodes"] if n["op"] not in ("placeholder", "output")]
    shown = ", ".join(ops[:10]) + (f", ... +{len(ops) - 10} more" if len(ops) > 10 else "")
    return f"ok    nodes={len(payload['nodes']):3}  ops=[{shown}]"


def main():
    parser = argparse.ArgumentParser(description="run fx_analyzer over all KernelBench problems")
    parser.add_argument(
        "--kernelbench",
        type=Path,
        default=(REPO_ROOT if (REPO_ROOT / "KernelBench" / "level1").is_dir()
                 else REPO_ROOT.parent / "KernelBench"),
        help="directory containing KernelBench/level<n>/ (default: the in-repo "
             "copy at the repo root, else ../KernelBench next to this repo)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "KernelBenchIR",
        help="output directory (default: KernelBenchIR/ at the repo root)",
    )
    parser.add_argument(
        "--levels", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3, 4],
        help="benchmark levels to sweep (default: 1 2 3)",
    )
    parser.add_argument(
        "--real", action="store_true",
        help="run ShapeProp on real tensors instead of fake ones (allocates the "
             "full example inputs; only needed if an op lacks fake-tensor support)",
    )
    parser.add_argument(
        "--problem", action="append", default=None,
        help="restrict to this problem stem (repeatable), e.g. --problem 19_ReLU; "
             "used by the campaign controller to prepare one problem on demand",
    )
    parser.add_argument("--verbose", action="store_true", help="print tracebacks on failures")
    args = parser.parse_args()

    dataset = args.kernelbench / "KernelBench"
    if not dataset.is_dir():
        raise SystemExit(
            f"KernelBench dataset not found at {dataset}.\n"
            "Clone https://github.com/ScalingIntelligence/KernelBench next to "
            "KernelValidation, or pass --kernelbench."
        )

    ok = fail = 0
    for level in args.levels:
        level_dir = dataset / f"level{level}"
        problems = sorted(level_dir.glob("*.py"), key=_numeric_key)
        if args.problem:
            problems = [p for p in problems if p.stem in set(args.problem)]
        print(f"== level{level} ({len(problems)} problems) ==")
        for path in problems:
            try:
                status = analyze_problem(
                    path, args.out / f"level{level}" / f"{path.stem}.fxir.json", args.real
                )
                ok += 1
            except Exception as e:
                status = f"FAIL  {type(e).__name__}: {e}"
                fail += 1
                if args.verbose:
                    traceback.print_exc()
            print(f"  {path.stem:55} {status}")

    print(f"\ntotal: {ok} ok, {fail} failed -> {args.out}")
    if ok == 0:
        raise SystemExit("no problem could be analyzed")


if __name__ == "__main__":
    main()
