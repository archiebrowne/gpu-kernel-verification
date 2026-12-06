#!/usr/bin/env python3
"""build-environments.py -- pipeline-SCOPE survey (no model, no VerCors).

For every KernelBench problem of the requested levels, try to produce a Lean
proving ENVIRONMENT: the generated spec module (fx graph import + scalar spec
+ machine-checked `graph_denotes_spec`) wired by the CUDA->Lean translator to
a DUMMY in-fragment kernel (an elementwise identity copy). The dummy kernel
is guaranteed to translate and to elaborate proof-stripped -- it is
semantically wrong for every non-identity spec, so nothing here measures
correctness or provability; ENV_OK simply means "a model could be asked to
prove this problem end to end".

Per problem the artifacts land in environments/level<N>/<slug>/:
  dummy.cu, round-1.lean (the gate-emitted contract), import.json, logs.
A run summary is written to environments/SUMMARY.md.

Usage:  python3 scripts/build-environments.py [--levels 1 [2 ...]]
        [--problems 19_ReLU ...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
ENVROOT = REPO / "environments"

DUMMY_CU = """\
// DUMMY in-fragment kernel for the pipeline-scope survey
// (scripts/build-environments.py): copies input to output. Guaranteed to
// translate and elaborate against the wired elementwise contract; it is
// semantically WRONG for every non-identity spec and carries no VerCors
// contract. Never a real candidate.
__global__ void dummy_kernel(float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i];
    }
}
"""

HELPERS_STUB = """\
/- Problem-agnostic helper-library stub (reset by build-environments.py so the
   gate's `lake build KernelValidationHelpers` never depends on a stale
   per-problem spec import). -/
import Velvet.Std
import KernelValidation.Intrinsics

-- Helper lemmas may be added below this line.
"""


def numeric_key(stem: str):
    m = re.match(r"(\d+)", stem)
    return (int(m.group(1)) if m else 1 << 30, stem)


def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO,
                          timeout=timeout)


def survey_problem(level: int, src: Path, venv_py: str) -> dict:
    slug = src.stem
    outdir = ENVROOT / f"level{level}" / slug
    rec: dict = {"level": level, "problem": slug}

    # 1. fx IR (cached in KernelBenchIR/)
    fxir = REPO / "KernelBenchIR" / f"level{level}" / f"{slug}.fxir.json"
    if not fxir.exists():
        r = run([venv_py, str(SCRIPTS / "analyze_kernelbench.py"),
                 "--levels", str(level), "--problem", slug,
                 "--kernelbench", str(REPO), "--out",
                 str(REPO / "KernelBenchIR")], timeout=600)
        if not fxir.exists():
            rec.update(status="NO_FX_IR",
                       reason=(r.stdout + r.stderr).strip()[-400:])
            return rec

    # 2. spec module (classification + machine-checked build)
    r = run([sys.executable, str(SCRIPTS / "generate-spec-module.py"),
             "--level", str(level), "--problem", slug, "--build"],
            timeout=3600)
    if r.returncode != 0:
        reason = next((ln for ln in reversed((r.stdout + r.stderr).splitlines())
                       if ln.strip()), "")
        rec.update(status="SPEC_UNAVAILABLE", reason=reason[:400])
        return rec

    # 3. dummy kernel through the real admission gate (the directory exists
    # iff the problem got this far -- a missing directory means the pipeline
    # refused BEFORE any CUDA was translated)
    outdir.mkdir(parents=True, exist_ok=True)
    cu = outdir / "dummy.cu"
    cu.write_text(DUMMY_CU)
    r = run([str(SCRIPTS / "import-kernel-in-lean.sh"),
             "--cu", str(cu), "--level", str(level), "--problem", slug,
             "--round-lean", str(outdir / "round-1.lean"),
             "--workdir", str(outdir)], timeout=3600)
    imp = outdir / "import.json"
    ij = json.loads(imp.read_text()) if imp.exists() else {}
    if ij.get("status") == "IMPORT_OK":
        rec.update(status="ENV_OK")
    else:
        rec.update(status="GATE_" + ij.get("category", "ERROR"),
                   reason=(ij.get("detail") or "")[:400])
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--levels", type=int, nargs="+", default=[1])
    ap.add_argument("--problems", nargs="+", default=None)
    args = ap.parse_args()
    venv_py = os.environ.get("KV_PYTHON", str(REPO / ".venv/bin/python"))

    # neutral helper-library stub so the gate's helpers build is
    # self-contained (see module docstring)
    (REPO / "KernelValidationHelpers.lean").write_text(HELPERS_STUB)

    records: list[dict] = []
    for level in args.levels:
        d = REPO / "KernelBench" / f"level{level}"
        files = sorted(d.glob("*.py"), key=lambda p: numeric_key(p.stem))
        if args.problems:
            files = [f for f in files if f.stem in set(args.problems)]
        for src in files:
            rec = survey_problem(level, src, venv_py)
            records.append(rec)
            print(f"[{rec['status']:<22}] level {level} / {src.stem}"
                  + (f" -- {rec.get('reason', '')[:100]}"
                     if rec["status"] != "ENV_OK" else ""),
                  flush=True)

    # Merge with prior runs (keyed by level+problem) so surveying one level
    # never clobbers another level's results in survey.json / SUMMARY.md.
    surveyf = ENVROOT / "survey.json"
    merged: dict[tuple, dict] = {}
    if surveyf.exists():
        for old_rec in json.loads(surveyf.read_text()):
            merged[(old_rec["level"], old_rec["problem"])] = old_rec
    for rec in records:
        merged[(rec["level"], rec["problem"])] = rec
    records = sorted(merged.values(),
                     key=lambda r: (r["level"], numeric_key(r["problem"])))
    surveyf.write_text(json.dumps(records, indent=2))
    tally: dict[str, int] = {}
    for rec in records:
        tally[rec["status"]] = tally.get(rec["status"], 0) + 1
    lines = [
        "# Proving-environment scope survey",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} "
        f"by `scripts/build-environments.py` (cumulative across runs; latest "
        f"run covered levels {', '.join(map(str, args.levels))}).",
        "",
        "`ENV_OK` = the problem's spec module builds (fx import + "
        "machine-checked `graph_denotes_spec`) AND a dummy in-fragment kernel "
        "passes the full admission gate, i.e. a complete Lean proving "
        "environment exists for a model to attempt. Everything else names "
        "the first pipeline stage that refuses.",
        "",
        "## Totals",
        "",
        "| status | count |",
        "|---|---|",
    ]
    for k in sorted(tally, key=lambda k: (-tally[k], k)):
        lines.append(f"| {k} | {tally[k]} |")
    lines += ["", "## Per problem", "", "| level | problem | status | reason |",
              "|---|---|---|---|"]
    for rec in records:
        reason = rec.get("reason", "").replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {rec['level']} | {rec['problem']} | {rec['status']} "
                     f"| {reason[:160]} |")
    (ENVROOT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"\nsummary: {ENVROOT / 'SUMMARY.md'}")
    print("  " + ", ".join(f"{k}={v}" for k, v in sorted(tally.items())))


if __name__ == "__main__":
    main()
