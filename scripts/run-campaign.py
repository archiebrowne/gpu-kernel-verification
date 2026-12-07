#!/usr/bin/env python3
"""run-campaign.py -- the sole owner of the kernel-generation campaign workflow.

Deterministic controller: OpenCode supplies model invocations, but this script
owns scheduling, counters, pass/fail decisions, checker execution, archiving,
and recovery. No model agent ever decides whether a candidate passed.

Per problem (stable manifest order, sequential):

  round loop (max 10 total rounds, max 5 valid attempts; a round is VALID
  iff the CUDA->Lean import gate accepts the candidate):
    1. build the cumulative context bundle for THIS problem only
    2. fresh OpenCode generator process writes one VerCors-annotated CUDA
       candidate into the round workspace (bounded by --generator-timeout)
    3. archive the candidate (immutable; never overwrites) BEFORE any checker
    4. import-kernel-in-lean.sh -- hard admission gate; failure = round
       consumed, NO valid attempt, no proof
    5. on IMPORT_OK: valid attempt. loom_solve-FIRST: the initial
       deterministic check runs the gate-emitted contract untouched (a PASS
       there = loom_solve alone proved semantic equivalence, recorded as
       semantic_by="loom_solve"); only on failure is the caged prover agent
       dispatched to edit the proof region / loop invariants and the
       per-problem helper lemma library (KernelValidationHelpers.lean),
       inside a wall-clock budget (--prover-budget, default 180s = 3 min),
       ending early on Lean PASS (semantic_by="prover")
    6. validate-submission.sh -- unconditional deterministic hook; records
       the helper-library audit, the independent Lean semantic result, and
       the authoritative VerCors thread/memory-safety result (both timed)
    7. snapshot the helper library (revert it if its audit/build failed),
       append feedback to the problem's cumulative context; write the
       compact round summary.json and refresh the problem summary.json;
       next round
  stop on joint (Lean AND VerCors) pass, or when a limit is exhausted.

Only problems with VERIFIED SEMANTICS run: prepare_problem generates the
spec module (--indexed families included) and skips any problem whose
spec_kind has no kernel-contract wiring in the import gate.

Between problems the active context is discarded and the helper lemma
library is reset; the next problem starts with only its own specification.
On restart, counters and context are reconstructed from the append-only
round records (never from agent text), and the library is restored from the
problem's last good archived copy.

Everything is stdlib-only. See CAMPAIGN.md for the full artifact layout.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"

MAX_TOTAL_ROUNDS = 10
MAX_VALID_ATTEMPTS = 5

# Spec families whose KERNEL contract wiring exists in
# import-kernel-in-lean.sh. A problem whose spec module generates but whose
# spec_kind is not listed here is recorded SPEC_UNAVAILABLE: its semantics
# are verified, but no honest kernel contract can be emitted yet.
KERNEL_WIRED_SPEC_KINDS = {"elementwise", "matmul_2d", "linear_elementwise",
                           "rowwise_reduction", "global_reduction"}

# Per-problem helper lemma library: imported by every round contract file,
# editable by the prover agent, reset at the start of each problem, audited
# and rebuilt by validate-submission.sh, archived per round and per problem.
HELPERS_LEAN = Path(__file__).resolve().parent.parent / "KernelValidationHelpers.lean"

HELPERS_STUB = '''\
/-
  Per-problem helper lemma library (module `KernelValidationHelpers`).

  RESET by the campaign controller at the start of every problem; the round
  contract files import this module, so lemmas proved here are available to
  the proof region. The prover agent may APPEND fully proved lemmas during a
  problem. Deterministically audited every round (proof-subversion constructs
  and non-whitelisted imports reject the round; see the prover agent brief
  for the exact lists), and a library that fails its audit or build is
  reverted to the last good version. Archived with the problem logs.
-/
import Velvet.Std
import KernelValidation.Intrinsics
{spec_import}
-- Problem: level {level} / {slug}
-- Helper lemmas may be added below this line.
'''

ALLOWED_OUTCOMES = {
    "GENERATION_FAILED", "IMPORT_FAILED", "LEAN_FAILED", "VERCORS_FAILED",
    "BOTH_FAILED", "PASS",
}


def pin_toolchain_env() -> None:
    """Resolve KV_LAKE once (same order as scripts/campaign-env.sh: existing
    KV_LAKE, then ~/.elan/bin/lake, then `lake` on PATH) and export it, so
    every child -- gates, spec generator, helpers builds -- uses ONE lake
    regardless of how this controller was launched."""
    if not os.environ.get("KV_LAKE"):
        elan = Path.home() / ".elan/bin/lake"
        lake = (str(elan) if elan.is_file() and os.access(elan, os.X_OK)
                else shutil.which("lake"))
        if not lake:
            raise SystemExit("FATAL: no lake binary found (KV_LAKE, "
                             "~/.elan/bin/lake, or PATH); run "
                             "scripts/setup-environment.sh")
        os.environ["KV_LAKE"] = lake


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_key(stem: str):
    m = re.match(r"(\d+)", stem)
    return (int(m.group(1)) if m else 1 << 30, stem)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def as_text(v) -> str:
    """`subprocess.TimeoutExpired.stdout/stderr` are BYTES even under
    text=True (the process was killed mid-communicate); normalize."""
    if v is None:
        return ""
    return v.decode(errors="replace") if isinstance(v, bytes) else v


class Campaign:
    def __init__(self, args):
        self.args = args
        self.model = args.model
        self.model_tag = re.sub(r"[^A-Za-z0-9._-]", "-",
                                args.model_tag or args.model.split("/")[-1])
        self.experiment = re.sub(r"[^A-Za-z0-9._-]", "-", args.experiment)
        self.logroot = REPO / "logging" / self.model_tag / self.experiment
        self.ledger = REPO / "logging" / "ledger.jsonl"
        self.workspace = REPO / ".campaign" / "workspace"
        # Campaign-wide progress log: everything say() prints to the terminal
        # is appended here with a UTC timestamp (survives resumes; one file
        # per model/experiment namespace).
        self.campaign_log = self.logroot / "campaign.log"
        # Optional cross-campaign timeline (--timeline): one timestamped line
        # per IMPORTANT event (campaign/problem/round boundaries with
        # durations), append-only, shared across sequential campaigns.
        self.timeline = Path(args.timeline).resolve() if args.timeline else None

    def tl(self, event: str) -> None:
        """Append a timestamped important-event line to the timeline file."""
        if not self.timeline:
            return
        self.timeline.parent.mkdir(parents=True, exist_ok=True)
        with self.timeline.open("a") as fh:
            fh.write(f"{now()} [{self.model_tag}/{self.experiment}] {event}\n")

    def say(self, msg: str) -> None:
        """Print a progress line to the terminal AND append it (timestamped)
        to <logroot>/campaign.log."""
        print(msg, flush=True)
        self.campaign_log.parent.mkdir(parents=True, exist_ok=True)
        with self.campaign_log.open("a") as fh:
            fh.write(f"{now()} {msg}\n")

    # ---- namespaced paths ---------------------------------------------------
    def problem_log_dir(self, level: int, slug: str) -> Path:
        return self.logroot / f"level-{level}" / slug

    def round_dir(self, level: int, slug: str, rnd: int) -> Path:
        return self.problem_log_dir(level, slug) / f"round-{rnd}"

    def archive_cu(self, level: int, slug: str, rnd: int) -> Path:
        return (REPO / "cuda-kernels" / self.model_tag / self.experiment
                / f"level-{level}" / slug / f"round-{rnd}.cu")

    def round_lean(self, level: int, slug: str, rnd: int) -> Path:
        return (REPO / "KernelValidation" / "proving-environment"
                / self.model_tag / self.experiment
                / f"level-{level}" / slug / f"round-{rnd}.lean")

    def ledger_row(self, **kw) -> None:
        row = {"ts": now(), "model": self.model, "model_tag": self.model_tag,
               "experiment": self.experiment}
        row.update(kw)
        append_jsonl(self.ledger, row)

    # ---- problem selection ----------------------------------------------------
    def manifest(self) -> list[tuple[int, Path]]:
        """Stable problem order: numeric prefix within each requested level."""
        problems: list[tuple[int, Path]] = []
        if self.args.manifest:
            entries = json.loads(Path(self.args.manifest).read_text())
            for e in entries:
                problems.append((int(e["level"]), REPO / e["path"]))
            return problems
        for level in self.args.levels:
            d = REPO / "KernelBench" / f"level{level}"
            if not d.is_dir():
                raise SystemExit(f"FATAL: {d} not found")
            files = sorted(d.glob("*.py"), key=lambda p: numeric_key(p.stem))
            if self.args.problems:
                files = [f for f in files if f.stem in set(self.args.problems)]
            problems.extend((level, f) for f in files)
        return problems

    # ---- problem preparation (fx IR + spec module) ------------------------------
    def prepare_problem(self, level: int, src: Path) -> tuple[bool, str]:
        slug = src.stem
        fxir = REPO / "KernelBenchIR" / f"level{level}" / f"{slug}.fxir.json"
        venv_py = os.environ.get("KV_PYTHON", str(REPO / ".venv" / "bin" / "python"))
        if not fxir.exists():
            r = subprocess.run(
                [venv_py, str(SCRIPTS / "analyze_kernelbench.py"),
                 "--levels", str(level), "--problem", slug,
                 "--kernelbench", str(REPO), "--out", str(REPO / "KernelBenchIR")],
                capture_output=True, text=True, cwd=REPO)
            if r.returncode != 0 or not fxir.exists():
                return False, f"fx IR extraction failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}"
        # Hand-written spec modules (reduction family: the generator script has
        # no template for their op chains) are NOT regenerated — regeneration
        # would fail NOT_WIREABLE and clobber nothing useful. They are built
        # as-is; everything downstream (sidecar contract, import gate,
        # validation) treats them identically to generated modules.
        side_pre = (REPO / "KernelValidationSpecs" / f"Level{level}"
                    / f"S{slug}.json")
        hand_written = False
        if side_pre.exists():
            gen_by = json.loads(side_pre.read_text()).get("generated_by") or ""
            hand_written = gen_by.startswith("hand-written")
        if hand_written:
            lake = os.environ.get("KV_LAKE", "lake")
            r = subprocess.run(
                [lake, "build", f"KernelValidationSpecs.Level{level}.S{slug}"],
                capture_output=True, text=True, cwd=REPO)
            if r.returncode != 0:
                return False, (f"hand-written spec module failed to build:\n"
                               f"{r.stdout[-3000:]}{r.stderr[-2000:]}")
        else:
            r = subprocess.run(
                [sys.executable, str(SCRIPTS / "generate-spec-module.py"),
                 "--level", str(level), "--problem", slug, "--build", "--indexed"],
                capture_output=True, text=True, cwd=REPO)
            if r.returncode != 0:
                return False, f"spec module generation failed:\n{r.stdout[-3000:]}{r.stderr[-2000:]}"
        # The campaign runs ONLY problems with verified semantics AND a wired
        # kernel contract: a spec-side-only family (its graph theorem is
        # machine-checked but the import gate cannot emit a contract for it)
        # is skipped honestly here rather than failing at round 1.
        side = (REPO / "KernelValidationSpecs" / f"Level{level}"
                / f"S{slug}.json")
        kind = (json.loads(side.read_text()).get("spec_kind") or "elementwise") \
            if side.exists() else "elementwise"
        if kind not in KERNEL_WIRED_SPEC_KINDS:
            return False, (f"spec module verified (spec_kind {kind}) but the "
                           "kernel-side contract wiring for this family is "
                           "pending; skipping")
        # The prover may import ReLU bridges when repairing a linear epilogue.
        # Prepare them even when the selected problems omit level 1.
        if kind == "linear_elementwise":
            relu = REPO / "KernelBench" / "level1" / "19_ReLU.py"
            ok, detail = self.prepare_problem(1, relu)
            if not ok:
                return False, f"ReLU bridge preparation failed:\n{detail}"
        return True, "ok"

    # ---- per-problem helper lemma library ---------------------------------------
    def prepare_helpers(self, level: int, slug: str, pdir: Path,
                        resuming: bool) -> None:
        """Reset (or, on resume, restore) the per-problem lemma library.

        The live file is KernelValidationHelpers.lean at the repo root (a
        package member, so `lake build KernelValidationHelpers` makes it
        importable by the round contracts). `<pdir>/helpers.lean` is the
        last-known-good copy for THIS problem: written at problem start,
        refreshed after every round whose helpers audit+build passed, and it
        doubles as the problem's archived library.
        """
        good = pdir / "helpers.lean"
        if resuming and good.exists():
            shutil.copy2(good, HELPERS_LEAN)
            return
        side = (REPO / "KernelValidationSpecs" / f"Level{level}"
                / f"S{slug}.json")
        spec_module = ""
        if side.exists():
            mod = json.loads(side.read_text()).get("module")
            if mod:
                spec_module = f"import {mod}\n"
        HELPERS_LEAN.write_text(HELPERS_STUB.format(
            spec_import=spec_module, level=level, slug=slug))
        shutil.copy2(HELPERS_LEAN, good)

    def settle_helpers(self, pdir: Path, rdir: Path, record: dict,
                       validate_json: dict) -> None:
        """Snapshot the library the prover left, then keep it iff it passed
        the deterministic audit+build; otherwise revert the live file to the
        last good version so the next round starts from a compiling library."""
        if not HELPERS_LEAN.exists():
            return
        shutil.copy2(HELPERS_LEAN, rdir / "helpers.lean")
        record["helpers_sha256"] = sha256(HELPERS_LEAN)
        helpers = (validate_json.get("helpers") or {})
        record["helpers_status"] = helpers.get("status")
        good = pdir / "helpers.lean"
        if helpers.get("status") in (None, "OK"):
            shutil.copy2(HELPERS_LEAN, good)
        elif good.exists():
            shutil.copy2(good, HELPERS_LEAN)
            record["helpers_reverted"] = True

    # ---- context bundle ------------------------------------------------------------
    def build_prompt(self, level: int, src: Path, rnd: int,
                     valid_attempts: int, context: list[dict]) -> str:
        slug = src.stem
        side = REPO / "KernelValidationSpecs" / f"Level{level}" / f"S{slug}.json"
        sidecar = json.loads(side.read_text()) if side.exists() else {}
        parts = [
            f"# Problem: KernelBench level {level} / {slug} -- round {rnd} of {MAX_TOTAL_ROUNDS}",
            f"(valid attempts so far: {valid_attempts} of {MAX_VALID_ATTEMPTS})",
            "",
            "Write ONE CUDA kernel file implementing the PyTorch reference below, "
            "annotated with VerCors permission specifications. Save it to exactly "
            "`.campaign/workspace/candidate.cu`. Do not write any other file.",
            "",
            "## PyTorch reference (the semantics your kernel must match)",
            "```python",
            src.read_text().strip(),
            "```",
        ]
        if sidecar:
            kind = sidecar.get("spec_kind") or "elementwise"
            parts += [
                "",
                "## Specification wiring (fixed by the harness -- for your information)",
                "It is a MACHINE-CHECKED THEOREM in the spec module that the Lean "
                "reference below denotes exactly the imported PyTorch fx graph: "
                "treat the Lean spec and the PyTorch reference as the same object.",
            ]
            if kind == "matmul_2d":
                dims = sidecar.get("dims") or {}
                kc = sidecar.get("kernel_contract") or {}
                parts += [
                    f"- Lean spec module: `{sidecar.get('module')}`, indexed matmul "
                    f"spec `{sidecar.get('module', '').rsplit('.', 1)[-1]}.specAt` "
                    f"(reference `{sidecar.get('reference')}`)",
                    f"- Dimensions: M={dims.get('m')} K={dims.get('k')} N={dims.get('n')} "
                    f"(C = A @ B, row-major flat buffers)",
                    f"- REQUIRED SIGNATURE CONVENTION: {kc.get('signature_convention')}",
                    "- The contract ensures `C[i] = specAt A B i` for every flat "
                    "output cell; use ONE thread per output cell over the flat "
                    "index `blockIdx.x*blockDim.x + threadIdx.x`, guard `i < M*N`, "
                    "row `i / N`, column `i % N`.",
                    "- Float32 addition is NON-ASSOCIATIVE and the spec's k-fold "
                    "order is part of the contract: accumulate the dot product "
                    "SEQUENTIALLY over k = 0..K-1 in increasing order "
                    "(`acc = acc + A[r*K+k] * B[k*N+c]`). Tiled or tree-reduced "
                    "accumulation computes different bits and CANNOT pass.",
                ]
            elif kind == "linear_elementwise":
                dims = sidecar.get("dims") or {}
                kc = sidecar.get("kernel_contract") or {}
                parts += [
                    f"- Lean spec module: `{sidecar.get('module')}`, indexed "
                    f"gemm+epilogue spec `specAt` (reference "
                    f"`{sidecar.get('reference')}`)",
                    f"- Dimensions: M={dims.get('batch')} (batch), "
                    f"N={dims.get('out_features')} (out_features), "
                    f"K={dims.get('in_features')} (in_features); "
                    "nn.Linear semantics `y[r,c] = Σₖ W[c,k]*x[r,k] + b[c]` "
                    "followed by the elementwise epilogue.",
                    f"- REQUIRED SIGNATURE CONVENTION: {kc.get('signature_convention')}",
                    "- Use ONE thread per output cell over the flat index "
                    "`blockIdx.x*blockDim.x + threadIdx.x`, guard `i < M*N`, "
                    "row `i / N`, column `i % N`.",
                    "- Float32 addition is NON-ASSOCIATIVE and the spec's k-fold "
                    "order is part of the contract: accumulate SEQUENTIALLY over "
                    "k = 0..K-1 as `acc = acc + W[c*K+k] * x[r*K+k]` (W-factor "
                    "first; the fold order cannot be changed), THEN add `b[c]`, "
                    "THEN apply the epilogue. The epilogue is bit-for-bit on ALL "
                    "inputs (NaN and signed zeros included).",
                ]
            elif kind in ("rowwise_reduction", "global_reduction"):
                dims = sidecar.get("dims") or {}
                kc = sidecar.get("kernel_contract") or {}
                if kind == "rowwise_reduction":
                    dimline = (f"- Dimensions: M={dims.get('m')} rows of "
                               f"N={dims.get('n')} elements (row-major flat "
                               "buffers); every output cell depends on a "
                               "REDUCTION over its whole row.")
                else:
                    dimline = (f"- Total elements: N={dims.get('total')} (flat "
                               "buffer); every output cell depends on ONE "
                               "GLOBAL reduction over ALL elements.")
                parts += [
                    f"- Lean spec module: `{sidecar.get('module')}`, indexed "
                    f"reduction spec `specAt` (reference "
                    f"`{sidecar.get('reference')}`)",
                    dimline,
                    f"- REQUIRED SIGNATURE CONVENTION: {kc.get('signature_convention')}",
                    "- The contract ensures `out[i] = specAt x i` for every flat "
                    "output cell.",
                    "- Float32 arithmetic is NON-ASSOCIATIVE and the spec's fold "
                    "orders are part of the contract (read the inlined spec: "
                    "e.g. a stable softmax subtracts the row max before "
                    "exponentiating; means divide the sequential sum by the "
                    "count). Reordered or tree-reduced accumulation computes "
                    "different bits.",
                    "- Implementation is your choice within the translatable "
                    "fragment: a serial per-output-cell loop, a grid-stride "
                    "pass, or a shared-memory/`__syncthreads()` block reduction "
                    "are all admissible. Whatever the shape, the VerCors "
                    "contract must cover every access and prove race freedom — "
                    "shared-memory reductions need permissions and barrier "
                    "contracts for the shared buffer.",
                    "- PROVABLE SHAPE (Lean): the spec module exports "
                    "`specAt_eq`, unfolding the contract to sequential "
                    "`sumAcc`/`maxAcc` folds. The shape the proof automation "
                    "can close is ONE THREAD PER OUTPUT CELL over the flat "
                    "index (guard `i < total`), recomputing its row's (or the "
                    "global) reduction with a serial loop in increasing k "
                    "order, then writing its own cell. Use the exact spec "
                    "operations: `fabsf(v)` for the L1 abs (a `v<0?-v:v` "
                    "ternary differs on negative-signed NaN); for any "
                    "sqrt-of-sum (L2/Frobenius) the spec computes "
                    "`sqrt (max acc 0)`, and the ONLY provable kernel form is "
                    "the ternary clamp `sqrtf(acc <= 0.0f ? 0.0f : acc)`: "
                    "plain `sqrtf(acc)` is unprovable (Float32 nonnegativity "
                    "of the fold cannot be established), and "
                    "`sqrtf(fmaxf(acc, 0.0f))` is WRONG — fmaxf is IEEE "
                    "maximumNumber, which DROPS a NaN accumulator to 0, "
                    "while the spec's max propagates it (machine-checked "
                    "countermodel exists); mirror the spec's "
                    "division/reciprocal factoring; "
                    "and for softmax seed the running max with the row's "
                    "FIRST element and fold over ALL indices from 0.",
                ]
                specdef = self.spec_interface(level, slug, bridges=False)
                if specdef:
                    parts += ["```lean", specdef, "```"]
            else:
                parts += [
                    f"- Lean spec module: `{sidecar.get('module')}`, elementwise spec "
                    f"`{sidecar.get('spec')}`" +
                    (f", validity predicate `{sidecar.get('valid')}`" if sidecar.get("valid") else ""),
                    "- The contract is UNCONDITIONAL: your kernel's output must "
                    "be bit-for-bit equal to the spec on ALL inputs — NaN "
                    "payloads and signed zeros included. Check the spec "
                    "definition below for its exact NaN/-0.0 behavior (e.g. a "
                    "torch-faithful relu PROPAGATES NaN and maps -0.0 to +0.0; "
                    "`fmaxf` or a plain `v > 0 ? v : 0` ternary does neither "
                    "and CANNOT pass).",
                ]
                specdef = self.spec_interface(level, slug, bridges=False)
                if specdef:
                    parts += ["```lean", specdef, "```"]
            parts += [
                f"- I/O shape: {sidecar.get('shape')}",
                f"- fx op chain: {sidecar.get('op_chain')}",
            ]
        def _read(rel: str | None) -> str:
            if not rel:
                return ""
            p = Path(rel)
            if not p.is_absolute():
                p = REPO / p
            return p.read_text() if p.exists() else ""

        for entry in context:
            fb = _read(entry.get("feedback_file"))
            cand = _read(entry.get("candidate_file"))
            parts += [
                "",
                f"## Previous round {entry['round']} -- outcome: {entry['outcome']}",
            ]
            if cand:
                parts += ["```cuda", cand.strip(), "```"]
            if fb:
                parts += ["### Checker feedback", fb.strip()]
        parts += [
            "",
            "Remember: the deterministic harness (not you) runs the CUDA-to-Lean "
            "import gate, the Lean equivalence check, and VerCors. Your only "
            "output is the annotated kernel at `.campaign/workspace/candidate.cu`.",
        ]
        return "\n".join(parts)

    # ---- generator invocation -----------------------------------------------------
    def run_generator(self, prompt: str, level: int, slug: str, rnd: int,
                      gen_log: Path) -> tuple[bool, str]:
        if self.workspace.exists():
            shutil.rmtree(self.workspace)
        self.workspace.mkdir(parents=True)
        candidate = self.workspace / "candidate.cu"
        env = dict(os.environ,
                   CAMPAIGN_WORKSPACE=str(self.workspace),
                   CAMPAIGN_LEVEL=str(level), CAMPAIGN_PROBLEM=slug,
                   CAMPAIGN_ROUND=str(rnd))
        if self.args.mock_generator:
            cmd = [self.args.mock_generator]
        else:
            cmd = ["opencode", "run", "--agent", "generator",
                   "--model", self.model, prompt]
        t0 = time.monotonic()
        try:
            # --generator-timeout is None (unbounded) by default: generation
            # ends when the agent finishes writing its candidate.
            # stdin=DEVNULL: opencode reads stdin and dies with EBADF when
            # the campaign runs detached (nohup/background) with no usable tty.
            r = subprocess.run(cmd, capture_output=True, text=True, env=env,
                               cwd=REPO, timeout=self.args.generator_timeout,
                               stdin=subprocess.DEVNULL)
            out = (r.stdout or "") + "\n--- stderr ---\n" + (r.stderr or "")
            rc = r.returncode
        except subprocess.TimeoutExpired as e:
            out = f"generator timed out after {self.args.generator_timeout}s\n" \
                  + as_text(e.stdout) + as_text(e.stderr)
            rc = -1
        gen_log.parent.mkdir(parents=True, exist_ok=True)
        gen_log.write_text(
            f"# generator invocation round {rnd} ({now()})\n"
            f"# cmd: {' '.join(cmd[:5])} <prompt {len(prompt)} chars>\n"
            f"# exit: {rc}  duration: {time.monotonic() - t0:.1f}s\n\n{out}")
        if not candidate.exists() or candidate.stat().st_size == 0:
            return False, "generator produced no .campaign/workspace/candidate.cu"
        if rc != 0:
            return False, f"generator process exited {rc}"
        return True, "ok"

    # ---- optional caged prover -----------------------------------------------------
    @staticmethod
    def spec_interface(level: int, slug: str, bridges: bool = True) -> str:
        """Deterministic slice of the spec module for the prover prompt: the
        exported defs (spec/valid/reference/specAt) and every @[grind]
        theorem STATEMENT (proof bodies stripped). The prover's cage denies
        the spec module sources — this is the kernel-facing interface it
        actually needs, handed to it up front so it spends its budget editing
        instead of researching."""
        src = (REPO / "KernelValidationSpecs" / f"Level{level}"
               / f"S{slug}.lean")
        if not src.exists():
            return ""
        text = src.read_text()
        out: list[str] = []
        for name in ("spec", "valid", "reference", "specAt"):
            m = re.search(rf"^(?:@\[grind\]\n)?def {name}\b.*?(?=\n\n)",
                          text, re.S | re.M)
            if m:
                out.append(m.group(0))
        if bridges:
            for m in re.finditer(
                    r"^@\[grind\][ \n]theorem \S+[\s\S]*?(?=:=)", text, re.M):
                out.append(m.group(0).rstrip()
                           + "\n  -- (proved in the spec module)")
        return "\n\n".join(out)

    def run_prover(self, round_lean: Path, lean_errors: str, rnd: int,
                   attempt: int, plog: Path, timeout_s: float,
                   spec_ctx: str = "") -> None:
        if self.args.mock_prover:
            env = dict(os.environ, CAMPAIGN_ROUND_LEAN=str(round_lean),
                       CAMPAIGN_PROVER_ATTEMPT=str(attempt))
            try:
                r = subprocess.run([self.args.mock_prover], capture_output=True,
                                   text=True, env=env, cwd=REPO,
                                   timeout=max(1.0, timeout_s))
                plog.write_text((r.stdout or "") + (r.stderr or ""))
            except subprocess.TimeoutExpired:
                plog.write_text(f"mock prover timed out after {timeout_s:.0f}s")
            return
        prompt = (
            f"# Proof repair -- round {rnd}, prover attempt {attempt}\n\n"
            f"The generated Velvet contract file `{round_lean.relative_to(REPO)}` "
            "failed Lean elaboration. You may edit ONLY:\n"
            "1. the proof region of the contract file: the tactic block "
            "following `prove_correct <name> by`, plus loop `invariant` lines "
            "inside the method body (each invariant must be ONE physical "
            "line — a wrapped continuation line is rejected as tampering);\n"
            "2. the per-problem helper lemma library "
            "`KernelValidationHelpers.lean` (imported by the contract file): "
            "you may APPEND fully proved helper lemmas.\n"
            "Everything else is frozen and byte-checked by the harness; "
            "forbidden constructs (sorry, admit, native_decide, axiom, unsafe, "
            "macro, elab, new imports in the proof region, non-whitelisted "
            "imports in the library, ...) are rejected, and a library that "
            "fails to build is reverted.\n\n"
            "BUDGET: you have at most a few minutes of wall clock. Do NOT "
            "research the spec module — its sources are unreadable and "
            "everything you need is below. Make your edit IMMEDIATELY, then "
            "refine if time remains.\n\n"
            + (("## Exported spec interface (already imported by the contract; "
                "statements only)\n```lean\n" + spec_ctx + "\n```\n"
                "If the kernel's per-element form matches none of the @[grind] "
                "bridges above, APPEND a helper lemma to "
                "`KernelValidationHelpers.lean` proving `<kernel form> = spec v` "
                "(guarded by `valid v` only if the unguarded equality is "
                "refutable), modeled on the bridge statements, and mark it "
                "`@[grind]`.\n\n") if spec_ctx else "")
            + "## Lean output\n```\n" + lean_errors[-12000:] + "\n```\n")
        try:
            r = subprocess.run(["opencode", "run", "--agent", "prover",
                                "--model", self.model, prompt],
                               capture_output=True, text=True, cwd=REPO,
                               timeout=max(1.0, timeout_s),
                               stdin=subprocess.DEVNULL)
            out = (r.stdout or "") + "\n--- stderr ---\n" + (r.stderr or "")
        except subprocess.TimeoutExpired as e:
            out = f"prover timed out after {timeout_s:.0f}s (round budget " \
                  f"{self.args.prover_budget}s)\n" \
                  + as_text(e.stdout) + as_text(e.stderr)
        except FileNotFoundError:
            out = ("prover unavailable: `opencode` not on PATH (run with "
                   "--no-prover, or install OpenCode); loom_solve's verdict "
                   "stands")
        plog.write_text(out)

    # ---- feedback assembly -----------------------------------------------------------
    @staticmethod
    def build_feedback(outcome: str, import_json: dict | None,
                       validate_json: dict | None) -> str:
        lines = [f"Outcome: {outcome}", ""]
        if import_json and import_json.get("status") != "IMPORT_OK":
            lines += [
                f"## Import gate: {import_json.get('category')}",
                import_json.get("detail", ""), "",
                "### Translator output (tail)", "```",
                import_json.get("translate_log_tail", "")[-4000:], "```",
            ]
            if import_json.get("elab_log_tail"):
                lines += ["### Lean elaboration (tail)", "```",
                          import_json["elab_log_tail"][-4000:], "```"]
        if validate_json:
            lean = validate_json.get("lean", {})
            verc = validate_json.get("vercors", {})
            helpers = validate_json.get("helpers") or {}
            if helpers.get("status") not in (None, "OK"):
                lines += [f"## Helper lemma library: {helpers.get('status')}",
                          helpers.get("detail", ""),
                          "The library was reverted to the last good version.",
                          ""]
            lines += [f"## Lean semantic result: {lean.get('status')}",
                      lean.get("detail", ""), ""]
            if lean.get("status") not in ("PASS", "SKIPPED", None) \
                    and lean.get("log_tail"):
                lines += ["### Lean output (tail) — the unsolved goal / error "
                          "is the exact obligation your kernel must satisfy",
                          "```", lean["log_tail"][-4000:], "```", ""]
            lines += [f"## VerCors safety result: {verc.get('status')}",
                      str(verc.get("detail", "")), ""]
            if verc.get("status") not in ("PASS", None):
                lines += ["### VerCors output (tail)", "```",
                          verc.get("log_tail", "")[-4000:], "```"]
        return "\n".join(lines)

    # ---- one problem -------------------------------------------------------------------
    def run_problem(self, level: int, src: Path) -> str:
        slug = src.stem
        pdir = self.problem_log_dir(level, slug)
        pdir.mkdir(parents=True, exist_ok=True)
        context_path = pdir / "context.jsonl"

        # Resume: reconstruct counters from authoritative round records only.
        rounds = sorted(pdir.glob("round-*/round.json"),
                        key=lambda p: int(p.parent.name.split("-")[1]))
        records = [json.loads(p.read_text()) for p in rounds]
        valid_attempts = sum(1 for r in records if r.get("valid_attempt"))
        # Round NUMBERING must also skip past partial rounds left by an
        # interrupted run (a round dir or an archived candidate without a
        # round.json): archives are immutable, so their numbers are never
        # reused. Such a partial round consumes a round slot but — having no
        # record — never a valid-attempt slot.
        partial_nums = [int(p.name.split("-")[1])
                        for p in pdir.glob("round-*") if p.is_dir()]
        arch_dir = self.archive_cu(level, slug, 1).parent
        if arch_dir.exists():
            partial_nums += [int(p.stem.split("-")[1])
                             for p in arch_dir.glob("round-*.cu")]
        total_rounds = max([len(records)] + partial_nums)
        if total_rounds > len(records):
            self.say(f"  [{slug}] crash recovery: skipping past partial "
                     f"round(s) up to {total_rounds} (no round.json)")
        if any(r.get("outcome") == "PASS" for r in records):
            self.say(f"  [{slug}] already PASSED; skipping")
            return "PASSED"

        ok, detail = self.prepare_problem(level, src)
        if not ok:
            # Surface the informative line: the last non-empty one (e.g.
            # "SPEC_UNAVAILABLE: NOT_WIREABLE: ..." or a traceback's final
            # error), not the generic "... generation failed:" prefix.
            lines = [ln for ln in (detail or "").splitlines() if ln.strip()]
            self.say(f"  [{slug}] SPEC_UNAVAILABLE: {lines[-1] if lines else ''}")
            (pdir / "problem.json").write_text(json.dumps(
                {"status": "SPEC_UNAVAILABLE", "detail": detail, "ts": now()}, indent=2))
            self._write_problem_summary(pdir, "SPEC_UNAVAILABLE")
            self.ledger_row(event="problem_end", level=level, problem=slug,
                            status="SPEC_UNAVAILABLE")
            return "SPEC_UNAVAILABLE"

        # fresh (or, on resume, restored) per-problem helper lemma library
        self.prepare_helpers(level, slug, pdir, resuming=total_rounds > 0)
        self.say(f"  spec module ready; helper library "
                 f"{'restored' if total_rounds > 0 else 'reset'}"
                 + (f"; resuming at round {total_rounds + 1} "
                    f"(valid {valid_attempts}/{MAX_VALID_ATTEMPTS})"
                    if total_rounds > 0 else ""))

        if total_rounds == 0:
            self.ledger_row(event="problem_start", level=level, problem=slug)

        status = None
        while total_rounds < MAX_TOTAL_ROUNDS and valid_attempts < MAX_VALID_ATTEMPTS:
            rnd = total_rounds + 1
            rdir = self.round_dir(level, slug, rnd)
            if (rdir / "round.json").exists():
                raise SystemExit(f"FATAL: {rdir}/round.json already exists; "
                                 "refusing to overwrite an archived round")
            rdir.mkdir(parents=True, exist_ok=True)
            context = read_jsonl(context_path)
            record: dict = {"model": self.model, "model_tag": self.model_tag,
                            "experiment": self.experiment, "level": level,
                            "problem": slug, "round": rnd, "ts_start": now(),
                            "valid_attempt": False}

            # 1-2. fresh generator
            self.say(f"  round {rnd}/{MAX_TOTAL_ROUNDS} "
                     f"(valid {valid_attempts}/{MAX_VALID_ATTEMPTS}): "
                     f"generator running...")
            prompt = self.build_prompt(level, src, rnd, valid_attempts, context)
            (rdir / "prompt.md").write_text(prompt)
            t_gen = time.monotonic()
            ok, why = self.run_generator(prompt, level, slug, rnd,
                                         rdir / "generator.log")
            record["generator_seconds"] = round(time.monotonic() - t_gen, 1)
            if not ok:
                self.say(f"    generator FAILED after "
                         f"{time.monotonic() - t_gen:.0f}s: {why}")
                record.update(outcome="GENERATION_FAILED", detail=why,
                              ts_end=now())
                self._finish_round(pdir, rdir, record, context_path,
                                   feedback=f"Outcome: GENERATION_FAILED\n{why}\n")
                total_rounds += 1
                continue
            self.say(f"    generator wrote candidate.cu in "
                     f"{time.monotonic() - t_gen:.0f}s")

            # 3. archive BEFORE any checker (immutable; both trees)
            cand_ws = self.workspace / "candidate.cu"
            arch = self.archive_cu(level, slug, rnd)
            if arch.exists():
                raise SystemExit(f"FATAL: archive {arch} already exists")
            arch.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand_ws, arch)
            shutil.copy2(cand_ws, rdir / "kernel.cu")
            record["candidate_sha256"] = sha256(arch)
            record["candidate_file"] = str(arch.relative_to(REPO))

            # 4. import gate (checker scratch under round-N/work/ so the round
            # directory itself stays readable: kernel.cu, prompt.md,
            # generator.log, import.json, validate-submission.json,
            # feedback.md, round.json, summary.json, helpers.lean)
            rlean = self.round_lean(level, slug, rnd)
            t_import = time.monotonic()
            r = subprocess.run(
                [str(SCRIPTS / "import-kernel-in-lean.sh"),
                 "--cu", str(arch), "--level", str(level), "--problem", slug,
                 "--round-lean", str(rlean), "--workdir", str(rdir / "work"),
                 "--log", str(rdir / "import-kernel-in-lean.log"),
                 "--json", str(rdir / "import.json")],
                capture_output=True, text=True, cwd=REPO)
            record["import_seconds"] = round(time.monotonic() - t_import, 1)
            import_json = json.loads((rdir / "import.json").read_text()) \
                if (rdir / "import.json").exists() else \
                {"status": "IMPORT_FAILED", "category": "GATE_ERROR",
                 "detail": r.stdout[-2000:] + r.stderr[-2000:]}
            record["import"] = {k: import_json.get(k) for k in
                                ("status", "category", "detail", "kernels", "emits",
                                 "emitted_files")}

            if import_json.get("status") != "IMPORT_OK":
                self.say(f"    import gate: IMPORT_FAILED "
                         f"{import_json.get('category', '?')}")
                # VerCors is STILL consulted: thread/memory safety is judged
                # on the .cu independently of the Lean contract, so the
                # per-round safety statistic exists even when the candidate
                # never became a valid attempt.
                subprocess.run(
                    [str(SCRIPTS / "validate-submission.sh"),
                     "--cu", str(arch), "--vercors-only",
                     "--workdir", str(rdir / "work"),
                     "--log", str(rdir / "validate-submission.log"),
                     "--json", str(rdir / "validate-submission.json")],
                    capture_output=True, text=True, cwd=REPO)
                vpath = rdir / "validate-submission.json"
                if vpath.exists():
                    record["validation"] = json.loads(vpath.read_text())
                    _v = record["validation"].get("vercors", {})
                    self.say(f"    vercors (safety only): {_v.get('status', '?')}")
                record.update(outcome="IMPORT_FAILED", ts_end=now())
                fb = self.build_feedback("IMPORT_FAILED", import_json,
                                         record.get("validation"))
                self._finish_round(pdir, rdir, record, context_path, feedback=fb)
                total_rounds += 1
                continue
            self.say(f"    import gate: IMPORT_OK "
                     f"({import_json.get('kernels', '?')} kernel(s), "
                     f"{import_json.get('emits', '?')} emitted) -- "
                     f"valid attempt {valid_attempts + 1}/{MAX_VALID_ATTEMPTS}")

            # 5. valid attempt; freeze the gate-emitted contract for the audit
            valid_attempts += 1
            record["valid_attempt"] = True
            record["valid_attempt_index"] = valid_attempts
            emitted = [Path(f) for f in import_json.get("emitted_files", [])]
            for f in emitted:
                shutil.copy2(f, f.with_suffix(f.suffix + ".orig"))

            record["prover_edit_attempts"] = 0
            record["lean_first_check"] = None
            if self.args.prover:
                # loom_solve-first, prover-on-demand: the FIRST deterministic
                # check runs the gate-emitted contract untouched, so a PASS
                # there means loom_solve alone proved semantic equivalence
                # (recorded as lean_first_check / semantic_by). Only on
                # failure does the caged prover edit, inside a wall-clock
                # budget (--prover-budget seconds, default 180), the loop
                # ending EARLY on Lean PASS. A prover invocation never gets
                # more than the remaining budget; the checks themselves are
                # bounded by KV_LEAN_TIMEOUT.
                spec_ctx = self.spec_interface(level, slug)
                t_prover = time.monotonic()
                deadline = time.monotonic() + self.args.prover_budget
                attempt = 0
                while True:
                    attempt += 1
                    chk_dir = rdir / "work" / f"prover-check-{attempt}"
                    subprocess.run(
                        [str(SCRIPTS / "validate-submission.sh"),
                         "--cu", str(arch), "--round-lean", str(rlean),
                         "--orig", str(rlean) + ".orig",
                         "--helpers", str(HELPERS_LEAN),
                         "--skip-vercors",  # prover only reacts to Lean
                         "--workdir", str(chk_dir)]
                        + sum([["--extra-lean", str(f)] for f in emitted[1:]], []),
                        capture_output=True, text=True, cwd=REPO)
                    pre = chk_dir / "validate-submission.json"
                    prej = json.loads(pre.read_text()) if pre.exists() else {}
                    chk_status = prej.get("lean", {}).get("status", "?")
                    if attempt == 1:
                        record["lean_first_check"] = chk_status
                    if chk_status == "PASS":
                        self.say(f"    prover check {attempt}: lean=PASS -- "
                                 + ("loom_solve alone" if attempt == 1
                                    else "repair loop done"))
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.say(f"    prover check {attempt}: "
                                 f"lean={chk_status}; budget exhausted")
                        break
                    self.say(f"    prover check {attempt}: lean={chk_status}; "
                             f"prover editing ({remaining:.0f}s budget left)")
                    lean_log = ""
                    helpers_j = prej.get("helpers") or {}
                    if helpers_j.get("status") not in (None, "OK"):
                        lean_log += (f"HELPER LIBRARY {helpers_j.get('status')}: "
                                     f"{helpers_j.get('detail', '')}\n"
                                     + helpers_j.get("log_tail", "") + "\n")
                    if chk_status in ("FAIL_FROZEN", "FAIL_FORBIDDEN"):
                        # No Lean ran: the audit rejected the edit. Show the
                        # prover exactly what it changed outside its legal
                        # surface so it can RESTORE those lines (only
                        # single-line `invariant` edits and the proof region
                        # are legal; a wrapped invariant's continuation line
                        # counts as tampering).
                        import difflib
                        audit = (prej.get("lean") or {}).get("audit") or {}
                        lean_log += (
                            f"AUDIT {chk_status}: {audit.get('notes')} "
                            f"forbidden={audit.get('forbidden')}\n"
                            "Your edit modified the FROZEN region. Restore "
                            "every non-`invariant` line below to the original "
                            "(right side = the frozen original); keep each "
                            "invariant on ONE physical line:\n")
                        orig_p = Path(str(rlean) + ".orig")
                        if rlean.exists() and orig_p.exists():
                            lean_log += "".join(difflib.unified_diff(
                                rlean.read_text().splitlines(True),
                                orig_p.read_text().splitlines(True),
                                fromfile="round.lean (yours)",
                                tofile="round.lean.orig (frozen)", n=1))[:6000]
                    for lf in sorted(chk_dir.glob("lean_*.log")):
                        lean_log += lf.read_text()
                    self.run_prover(rlean, lean_log, rnd, attempt,
                                    rdir / "work" / f"prover-{attempt}.log",
                                    remaining, spec_ctx=spec_ctx)
                    record["prover_edit_attempts"] += 1
                record["prover_seconds"] = round(time.monotonic() - t_prover, 1)

            # 6. unconditional deterministic validation hook
            subprocess.run(
                [str(SCRIPTS / "validate-submission.sh"),
                 "--cu", str(arch), "--round-lean", str(rlean),
                 "--orig", str(rlean) + ".orig", "--workdir", str(rdir / "work"),
                 "--helpers", str(HELPERS_LEAN),
                 "--log", str(rdir / "validate-submission.log"),
                 "--json", str(rdir / "validate-submission.json")]
                + sum([["--extra-lean", str(f)] for f in emitted[1:]], []),
                capture_output=True, text=True, cwd=REPO)
            vpath = rdir / "validate-submission.json"
            validate_json = json.loads(vpath.read_text()) if vpath.exists() else {}
            record["validation"] = validate_json

            # archive the round's proving environment into the log dir: the
            # gate-emitted contract (*.lean.orig) and the final (possibly
            # prover-edited) file that validation judged (*.lean). The live
            # copies stay in KernelValidation/proving-environment/.
            for f in emitted:
                if f.exists():
                    shutil.copy2(f, rdir / f.name)
                forig = f.with_suffix(f.suffix + ".orig")
                if forig.exists():
                    shutil.copy2(forig, rdir / forig.name)
            record["proving_environment"] = str(rlean.relative_to(REPO))

            # snapshot + keep/revert the helper library for the next round
            self.settle_helpers(pdir, rdir, record, validate_json)

            _lean = validate_json.get("lean", {})
            _verc = validate_json.get("vercors", {})
            _help = validate_json.get("helpers") or {}
            self.say(f"    validation: lean={_lean.get('status', '?')}"
                     f" vercors={_verc.get('status', '?')}"
                     + (f" helpers={_help.get('status')}"
                        f"{' (reverted)' if record.get('helpers_reverted') else ''}"
                        if _help else ""))

            lean_pass = validate_json.get("lean", {}).get("status") == "PASS"
            verc_pass = validate_json.get("vercors", {}).get("status") == "PASS"
            # semantic attribution: with zero prover edits the file the final
            # validation ran is the gate-emitted one, so a Lean PASS is
            # loom_solve's alone; any prover edit that led to a PASS is the
            # prover's.
            record["semantic_by"] = (
                None if not lean_pass else
                "prover" if record.get("prover_edit_attempts", 0) > 0
                else "loom_solve")
            outcome = ("PASS" if lean_pass and verc_pass else
                       "VERCORS_FAILED" if lean_pass else
                       "LEAN_FAILED" if verc_pass else "BOTH_FAILED")
            record.update(outcome=outcome, ts_end=now())
            fb = self.build_feedback(outcome, import_json, validate_json)
            self._finish_round(pdir, rdir, record, context_path, feedback=fb)
            total_rounds += 1
            if outcome == "PASS":
                status = "PASSED"
                break

        if status is None:
            status = ("EXHAUSTED_VALID_ATTEMPTS"
                      if valid_attempts >= MAX_VALID_ATTEMPTS else "EXHAUSTED_ROUNDS")
        (pdir / "problem.json").write_text(json.dumps(
            {"status": status, "total_rounds": total_rounds,
             "valid_attempts": valid_attempts, "ts": now()}, indent=2))
        self._write_problem_summary(pdir, status)
        self.ledger_row(event="problem_end", level=level, problem=slug,
                        status=status, total_rounds=total_rounds,
                        valid_attempts=valid_attempts)
        self.say(f"  [{slug}] {status} "
                 f"(rounds={total_rounds}, valid={valid_attempts})")
        return status

    # ---- interpretable summaries -------------------------------------------------
    @staticmethod
    def _round_summary(record: dict) -> dict:
        """The compact per-round record a human actually reads: which kernel,
        did Lean/VerCors pass, was loom_solve alone enough or was the prover
        needed, and how long each stage took. Full detail stays in round.json
        and the work/ scratch tree (the audit trail)."""
        val = record.get("validation") or {}
        return {
            "round": record.get("round"),
            "outcome": record.get("outcome"),
            "valid_attempt": record.get("valid_attempt", False),
            "kernel": record.get("candidate_file"),
            "proving_environment": record.get("proving_environment"),
            "lean": (val.get("lean") or {}).get("status"),
            "vercors": (val.get("vercors") or {}).get("status"),
            "semantic_by": record.get("semantic_by"),
            "prover_edit_attempts": record.get("prover_edit_attempts"),
            "import_category": (record.get("import") or {}).get("category"),
            "generator_seconds": record.get("generator_seconds"),
            "import_seconds": record.get("import_seconds"),
            "prover_seconds": record.get("prover_seconds"),
            "lean_seconds": (val.get("lean") or {}).get("seconds"),
            "vercors_seconds": (val.get("vercors") or {}).get("seconds"),
            "vercors_attempt_verdicts":
                (val.get("vercors") or {}).get("attempt_verdicts"),
        }

    def _write_problem_summary(self, pdir: Path, status: str) -> None:
        rounds = sorted(pdir.glob("round-*/summary.json"),
                        key=lambda p: int(p.parent.name.split("-")[1]))
        rs = [json.loads(p.read_text()) for p in rounds]
        summary = {
            "status": status,
            "total_rounds": len(rs),
            "valid_attempts": sum(1 for r in rs if r.get("valid_attempt")),
            "semantic_passes": sum(1 for r in rs if r.get("lean") == "PASS"),
            "safety_passes": sum(1 for r in rs if r.get("vercors") == "PASS"),
            "solved_by": next((r.get("semantic_by") for r in rs
                               if r.get("outcome") == "PASS"), None),
            "rounds": rs,
            "ts": now(),
        }
        (pdir / "summary.json").write_text(json.dumps(summary, indent=2))

    def _finish_round(self, pdir: Path, rdir: Path, record: dict,
                      context_path: Path, feedback: str) -> None:
        assert record["outcome"] in ALLOWED_OUTCOMES, record["outcome"]
        (rdir / "feedback.md").write_text(feedback)
        record["feedback_file"] = str((rdir / "feedback.md"))
        (rdir / "summary.json").write_text(
            json.dumps(self._round_summary(record), indent=2))
        self._write_problem_summary(pdir, "IN_PROGRESS")
        (rdir / "round.json").write_text(json.dumps(record, indent=2, sort_keys=True))
        append_jsonl(context_path, {
            "round": record["round"], "outcome": record["outcome"],
            "valid_attempt": record.get("valid_attempt", False),
            "candidate_file": record.get("candidate_file"),
            "feedback_file": str(rdir / "feedback.md"), "ts": now()})
        self.ledger_row(event="round", level=record["level"],
                        problem=record["problem"], round=record["round"],
                        outcome=record["outcome"],
                        valid_attempt=record.get("valid_attempt", False),
                        valid_attempt_index=record.get("valid_attempt_index"),
                        import_category=(record.get("import") or {}).get("category"),
                        round_json=str(rdir / "round.json"))
        self.say(f"    round {record['round']}: {record['outcome']}")
        val = record.get("validation") or {}
        stages = [(k, v) for k, v in [
            ("gen", record.get("generator_seconds")),
            ("import", record.get("import_seconds")),
            ("prover", record.get("prover_seconds")),
            ("lean", (val.get("lean") or {}).get("seconds")),
            ("vercors", (val.get("vercors") or {}).get("seconds")),
        ] if v is not None]
        self.tl(f"round {record['level']}/{record['problem']} "
                f"#{record['round']}: {record['outcome']}"
                + (f" (lean={(val.get('lean') or {}).get('status')}"
                   f" vercors={(val.get('vercors') or {}).get('status')})"
                   if val else "")
                + " [" + " ".join(f"{k}={v}s" for k, v in stages) + "]")

    # ---- campaign ---------------------------------------------------------------------
    def run(self) -> None:
        problems = self.manifest()
        if self.args.dry_run:
            print(f"campaign: model={self.model} experiment={self.experiment} "
                  f"problems={len(problems)}")
            for level, src in problems:
                print(f"  would run: level {level} / {src.stem}")
            return
        if (self.args.prover and not self.args.mock_prover
                and shutil.which("opencode") is None):
            self.say("WARNING: prover enabled but `opencode` is not on PATH; "
                     "running with loom_solve only (as if --no-prover)")
            self.args.prover = False
        self.say(f"campaign: model={self.model} experiment={self.experiment} "
                 f"problems={len(problems)} "
                 f"prover={'on (budget %ds)' % self.args.prover_budget if self.args.prover else 'off'} "
                 f"(progress log: {self.campaign_log.relative_to(REPO)})")
        tally: dict = {}
        campaign_t0 = time.monotonic()
        self.tl(f"CAMPAIGN START: model={self.model} "
                f"problems={len(problems)} prover_budget="
                f"{self.args.prover_budget if self.args.prover else 'off'}")
        for i, (level, src) in enumerate(problems, 1):
            self.say(f"[problem {i}/{len(problems)}] level {level} / {src.stem}")
            self.tl(f"problem START {i}/{len(problems)}: level {level} / {src.stem}")
            prob_t0 = time.monotonic()
            status = self.run_problem(level, src)
            self.tl(f"problem END   {i}/{len(problems)}: level {level} / "
                    f"{src.stem} -> {status} "
                    f"({int(time.monotonic() - prob_t0)}s)")
            tally[status] = tally.get(status, 0) + 1
        # Leave the live helper library in a neutral state (it is reset per
        # problem anyway; this just keeps the tracked file clean between
        # runs — every problem's actual library is archived in its log dir).
        HELPERS_LEAN.write_text(HELPERS_STUB.format(
            spec_import="", level="-",
            slug="(idle; reset at campaign end)"))
        self.say("campaign complete: "
                 + ", ".join(f"{k}={v}" for k, v in sorted(tally.items())))
        self.tl("CAMPAIGN END: "
                + ", ".join(f"{k}={v}" for k, v in sorted(tally.items()))
                + f" ({int(time.monotonic() - campaign_t0)}s total)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True,
                    help="opencode model id, e.g. anthropic/claude-opus-5-fast")
    ap.add_argument("--model-tag", default=None,
                    help="filesystem tag for the model (default: last id segment)")
    ap.add_argument("--experiment", required=True,
                    help="experiment namespace (new namespace = fresh campaign; "
                         "prior namespaces are never modified)")
    ap.add_argument("--levels", type=int, nargs="+", default=[1])
    ap.add_argument("--problems", nargs="+", default=None,
                    help="restrict to these problem stems (e.g. 19_ReLU)")
    ap.add_argument("--timeline", default=None,
                    help="append important-event lines (campaign/problem/round "
                         "boundaries with durations) to this file; shared "
                         "across sequential campaigns")
    ap.add_argument("--manifest", default=None,
                    help="explicit JSON manifest [{level, path}, ...] overriding --levels")
    ap.add_argument("--prover", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="dispatch the caged prover agent when loom_solve "
                         "alone does not close the Lean proof (default: on; "
                         "--no-prover records loom_solve's verdict only)")
    ap.add_argument("--prover-budget", type=int, default=180,
                    help="wall-clock budget in seconds for the per-round "
                         "prover repair loop (default 180 = 3 minutes); the "
                         "loop ends early as soon as the Lean check passes")
    ap.add_argument("--generator-timeout", type=int, default=1200,
                    help="wall-clock cap in seconds for one generator "
                         "invocation (default 1200). Every per-attempt step "
                         "is bounded (generator by this, the prover loop by "
                         "--prover-budget, checkers by KV_LEAN_TIMEOUT/"
                         "KV_VERCORS_TIMEOUT) and a problem is capped at 10 "
                         "rounds, so problems are time-bounded while the "
                         "campaign as a whole runs unbounded")
    ap.add_argument("--mock-generator", default=None,
                    help="TEST HOOK: run this script instead of OpenCode; it must "
                         "write $CAMPAIGN_WORKSPACE/candidate.cu")
    ap.add_argument("--mock-prover", default=None,
                    help="TEST HOOK: run this script instead of the OpenCode "
                         "prover; it may edit $CAMPAIGN_ROUND_LEAN's proof "
                         "region/invariants and the helper library")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    pin_toolchain_env()
    Campaign(args).run()


if __name__ == "__main__":
    main()
