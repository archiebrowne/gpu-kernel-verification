#!/usr/bin/env python3
"""sweep-spec-modules.py -- batch-run generate-spec-module.py across KernelBench.

For each problem of the requested levels (optionally starting from a numeric
stem, e.g. `1:89` = level 1 from problem 89 onward), ensure the fx IR artifact
exists (extracting it with analyze_kernelbench.py when missing), then run
generate-spec-module.py --build and record the outcome per problem:

  BUILT             spec module generated and lake-built (or already current)
  NOT_WIREABLE      the classifier rejected the problem (reason recorded)
  SPEC_UNAVAILABLE  generation or build failed (reason recorded -- for a
                    wireable op chain this is a template bug: investigate)
  NO_FXIR           fx IR extraction failed
  TIMEOUT           generation/build exceeded --timeout seconds

Problems run sequentially (lake builds share the package). The classifier
rejects non-wireable problems from the JSON alone, so those cost milliseconds;
only wireable problems pay for a probe + lake build.

Writes a TSV report (level, problem, status, detail) to
KernelBenchIR/spec_sweep_report.tsv -- a generated tree, so rerunning
overwrites -- and prints a summary.

Usage:
  python3 scripts/sweep-spec-modules.py --levels 1:89 2
  python3 scripts/sweep-spec-modules.py --levels 1 --timeout 900
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"


def numeric_stem(p: Path) -> int:
    m = re.match(r"(\d+)_", p.stem)
    return int(m.group(1)) if m else -1


def first_reason(text: str) -> str:
    """First NOT_WIREABLE/SPEC_UNAVAILABLE line, compacted for the report."""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(("SPEC_UNAVAILABLE", "NOT_WIREABLE")) or \
                "NOT_WIREABLE" in line:
            return " ".join(line.split())[:300]
    return " ".join(text.split())[:300] or "(no output)"


def ensure_fxir(level: int, stem: str) -> tuple[bool, str]:
    fxir = REPO / "KernelBenchIR" / f"level{level}" / f"{stem}.fxir.json"
    if fxir.exists():
        return True, "ok"
    venv_py = os.environ.get("KV_PYTHON", str(REPO / ".venv" / "bin" / "python"))
    r = subprocess.run(
        [venv_py, str(SCRIPTS / "analyze_kernelbench.py"),
         "--levels", str(level), "--problem", stem,
         "--kernelbench", str(REPO), "--out", str(REPO / "KernelBenchIR")],
        capture_output=True, text=True, cwd=REPO, timeout=600)
    if r.returncode != 0 or not fxir.exists():
        return False, first_reason(r.stdout + r.stderr)
    return True, "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--levels", nargs="+", required=True, metavar="N[:START]",
                    help="levels to sweep, each optionally with a starting "
                         "numeric stem, e.g. `1:89 2`")
    ap.add_argument("--timeout", type=int, default=1800,
                    help="seconds per generate+build (default 1800)")
    ap.add_argument("--indexed", action="store_true",
                    help="forward --indexed to generate-spec-module.py "
                         "(wires spec-side-only indexed families, e.g. "
                         "two-input rank-2 matmul)")
    args = ap.parse_args()

    plan: list[tuple[int, str]] = []
    for spec in args.levels:
        level_s, _, start_s = spec.partition(":")
        level, start = int(level_s), int(start_s) if start_s else 0
        src = REPO / "KernelBench" / f"level{level}"
        probs = sorted((p for p in src.glob("*.py") if numeric_stem(p) >= 0),
                       key=numeric_stem)
        plan += [(level, p.stem) for p in probs if numeric_stem(p) >= start]
    if not plan:
        raise SystemExit("nothing to sweep")

    report = REPO / "KernelBenchIR" / "spec_sweep_report.tsv"
    report.parent.mkdir(exist_ok=True)
    counts: dict[str, int] = {}
    with report.open("w") as out:
        out.write("level\tproblem\tstatus\tdetail\n")
        for i, (level, stem) in enumerate(plan, 1):
            ok, why = ensure_fxir(level, stem)
            if not ok:
                status, detail = "NO_FXIR", why
            else:
                try:
                    r = subprocess.run(
                        [sys.executable, str(SCRIPTS / "generate-spec-module.py"),
                         "--level", str(level), "--problem", stem, "--build"]
                        + (["--indexed"] if args.indexed else []),
                        capture_output=True, text=True, cwd=REPO,
                        timeout=args.timeout)
                    if r.returncode == 0:
                        status, detail = "BUILT", " ".join(
                            r.stdout.split())[:200]
                    else:
                        detail = first_reason(r.stdout + r.stderr)
                        status = ("NOT_WIREABLE" if "NOT_WIREABLE" in detail
                                  else "SPEC_UNAVAILABLE")
                except subprocess.TimeoutExpired:
                    status, detail = "TIMEOUT", f"> {args.timeout}s"
            counts[status] = counts.get(status, 0) + 1
            out.write(f"{level}\t{stem}\t{status}\t{detail}\n")
            out.flush()
            print(f"[{i}/{len(plan)}] L{level} {stem}: {status}"
                  + ("" if status == "BUILT" else f" -- {detail[:120]}"),
                  flush=True)

    print("\n== summary ==")
    for k in sorted(counts):
        print(f"{k:18} {counts[k]}")
    print(f"report: {report.relative_to(REPO)}")


if __name__ == "__main__":
    main()
