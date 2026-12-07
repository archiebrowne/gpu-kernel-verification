# Campaign infrastructure

Deterministic experiment harness measuring an LLM's ability to generate CUDA
kernels that are **both** semantically equivalent to their PyTorch reference
(Lean, machine-checked) **and** thread/memory safe (VerCors, the authoritative
safety validator).

## Trust architecture

```
KernelBench problem (PyTorch nn.Module)
        │  scripts/fx_analyzer.py + scripts/analyze_kernelbench.py   (torch.fx)
        ▼
KernelBenchIR/level<N>/<slug>.fxir.json          -- kv.fxir.v1 graph artifact
        │  scripts/generate-spec-module.py
        ▼
KernelValidationSpecs/Level<N>/S<slug>.lean      -- #import_fx_graph (validated
        │                                           import) + scalar `spec` +
        │                                           PROOF graph_denotes_spec
        │                                           (+ S<slug>.json sidecar)
        ▼
translator/clang_to_velvet.py --ieee --spec-import <module> --spec <ns>.spec
        │                                           (clang-17 front end)
        ▼
KernelValidation/proving-environment/<model>/<exp>/level-<N>/<slug>/round-X.lean
        -- Velvet method + contract `ensures out[i]! = spec in[i]!`
           (+ `valid` hypothesis where kernel/torch genuinely diverge, e.g.
           relu on NaN), proved by `loom_solve`, audited by `#print axioms`
```

The spec is never authored by a model and never derived from the kernel. The
Python op table in `generate-spec-module.py` is *not* trusted either: each
generated module carries `op_eq_spec : <TorchLean op> = spec := rfl` and
`graph_denotes_spec` (the imported fx graph denotes exactly `mapSpec spec`),
so a wrong table entry fails the build (SPEC_UNAVAILABLE) instead of proving
the wrong theorem. The trusted core is TorchLean's semantics + the fx import
validator (`KernelValidation/FxImport.lean`) + torch.fx tracing.

Float32 note: kernels are proved at Lean core `Float32` (real IEEE-754
binary32). `KernelValidation/Float32Context.lean` instantiates TorchLean's
`Context` at `Float32`, mapping transcendentals to the shared opaque
`KIntrinsics` symbols (same-symbol convention: kernel `expf` and spec `exp`
name the same constant, asserting nothing about any host libm).

## The controller

`scripts/run-campaign.py` is the sole workflow owner. OpenCode supplies model
invocations; it never owns scheduling, counters, gates, or pass/fail.

Per problem (stable numeric order, sequential, fresh context per problem):

| step | actor | artifact |
|---|---|---|
| 1. build cumulative context | controller | `logging/.../context.jsonl`, `round-X/prompt.md` |
| 2. write one annotated candidate | **generator agent** (fresh OpenCode process, `.opencode/agents/generator.md`) | `.campaign/workspace/candidate.cu` |
| 3. archive before any checker | controller | `cuda-kernels/<model>/<exp>/level-<N>/<slug>/round-X.cu` (+ `round-X/kernel.cu`) |
| 4. admission gate | `scripts/import-kernel-in-lean.sh` | `round-X/import.json`, `import-kernel-in-lean.log`, `round-X.lean` |
| 5. loom_solve-first, prover-on-demand proof repair (default on; `--no-prover` disables) | **prover agent**, caged | proof region + `invariant` lines of `round-X.lean`, helper library |
| 6. unconditional validation | `scripts/validate-submission.sh` | `round-X/validate-submission.json`, `.log` (with per-stage seconds) |
| 7. feedback + records | controller | `round-X/round.json` (authoritative), `round-X/summary.json` + problem `summary.json` (compact, human-first), `feedback.md`, ledger rows; checker scratch under `round-X/work/` |

Counting rules:
- a **round** = one fresh generator invocation + archiving + deterministic
  checking; max 10 per problem;
- a **valid attempt** = a candidate that passes the complete import gate;
  max 5; import failures consume a round but never a valid-attempt slot;
- a problem ends on a **joint pass** (Lean PASS and VerCors PASS) or when a
  limit is exhausted; the next problem then starts automatically with a
  fresh context.

Problem selection: the campaign runs ONLY problems with **verified
semantics and a wired kernel contract** — `prepare_problem` generates the
spec module (`--indexed` families included) and skips, as
`SPEC_UNAVAILABLE`, any problem whose sidecar `spec_kind` is outside the
controller's `KERNEL_WIRED_SPEC_KINDS` (`elementwise`, `matmul_2d`,
`linear_elementwise`, `rowwise_reduction`, `global_reduction`). The
production launcher reads the fixed benchmark list in
[scripts/production-problems.json](scripts/production-problems.json).

Interpretable records: beside the authoritative `round.json`, every round
writes a compact `summary.json` (kernel path, lean/vercors status,
`semantic_by` = `loom_solve` | `prover`, prover edit count, per-stage
seconds for generator/import/prover/lean/vercors), and the problem
directory keeps a rolling `summary.json` aggregating them (status, rounds,
valid attempts, semantic/safety pass counts, `solved_by`). Checker scratch
(translator logs, wf elaborations, prover pre-checks, vercors output) lives
under `round-X/work/`.

Timing rules — the CAMPAIGN is unbounded, every ATTEMPT is bounded:
- there is no overall experiment time limit; the controller runs problems
  until the manifest is exhausted;
- each round's generation is capped by `--generator-timeout` (default
  1200s);
- each valid attempt runs a **loom_solve-first, wall-clock-budgeted repair
  loop** (`--prover-budget`, default 180s = 3 minutes; `--no-prover`
  disables the agent entirely): the FIRST deterministic Lean check runs the
  gate-emitted contract untouched, so a pass there is `loom_solve`'s alone
  (recorded as `semantic_by: "loom_solve"`); only on failure does the caged
  prover edit, [check → edit] repeating and ending early the moment the
  check passes (`semantic_by: "prover"`). A prover invocation never gets
  more than the remaining budget, and the pre-checks skip VerCors
  (`--skip-vercors`) since the prover only reacts to Lean;
- every checker step is bounded by `KV_LEAN_TIMEOUT`/`KV_VERCORS_TIMEOUT`,
  and a problem is capped at 10 rounds, so each problem's total wall clock
  is bounded by composition.

Gate semantics:
- `IMPORT_OK` ⟺ ≥1 concrete `__global__` kernel, zero translator REJECTs,
  every emitted Lean file elaborates with the proof stripped (this includes
  spec wiring and the `JOINT GUARD <SpecNs>.Scalar = Scalar := rfl`).
- The proved statement is **UNCONDITIONAL bit-for-bit equality on ALL
  inputs — NaN payloads and signed zeros included** (`out[i]! = spec x[i]!`,
  no validity guard; decided 2026-09-02). Spec modules may still define a
  `valid` predicate, but it is documentation of where NaN-dropping kernel
  forms diverge — it is never wired into the contract, so e.g. a
  torch-faithful relu kernel must propagate NaN and map `-0.0 ↦ +0.0`
  (`v > 0 ? v : (v != v ? v : 0)`); `fmaxf` and plain ternaries cannot pass.
- Lean semantic PASS ⟺ the helper lemma library passes its audit and builds
  **and** independent rerun elaborates the full file(s) with
  zero errors **and** the frozen region is byte-identical to the gate's
  output (loop `invariant` lines masked) **and** no forbidden constructs in
  the proof region **and** `#print axioms` ⊆ {propext, Classical.choice,
  Quot.sound}. Agent transcripts are never trusted.
- VerCors PASS ⟺ the controller-recorded subprocess printed
  `Verification completed successfully.` and exited 0. CRASH / TIMEOUT /
  UNAVAILABLE / anything else is not a pass.

Recovery: on restart the controller reconstructs counters purely from
`round-*/round.json`; it refuses to overwrite any existing round record,
candidate, or namespace (`scripts/reset.sh` starts a new namespace instead).

## The helper lemma library

`KernelValidationHelpers.lean` (repo root, lake lib `KernelValidationHelpers`)
is a per-problem lemma library imported by every generated round contract:

- **reset** by the controller at the start of each problem (stub importing
  `Velvet.Std`, `KernelValidation.Intrinsics`, and the problem's spec
  module); **restored** from the problem's last good copy on resume;
- the **prover agent may append fully proved lemmas** during a problem and
  use them in the proof region — the library persists across rounds of the
  same problem;
- **audited deterministically** every round by `validate-submission.sh`
  (`--helpers`): forbidden constructs (sorry, admit, axiom, native_decide,
  unsafe, opaque, implemented_by, extern, macro, elab, partial def,
  heartbeat/recursion raises) and an import whitelist (`Velvet*`, `Loom*`,
  `KernelValidation.Intrinsics`, `KernelValidation.Float32Context`,
  `KernelValidationSpecs.*`); the round file's `#print axioms` audit
  independently covers anything a used helper lemma depends on;
- a library that fails its audit or `lake build` makes the round's Lean
  result `FAIL_HELPERS` and is **reverted** to the last good version;
- **archived**: a snapshot per valid round at
  `logging/.../round-X/helpers.lean` (sha256 in `round.json`), and the
  problem's final library at `logging/.../<slug>/helpers.lean`.

## Running

```bash
# one-time provisioning (Ubuntu/WSL: clang-17, JDK, VerCors on PATH, venv)
bash scripts/setup-environment.sh
lake build                       # root Lean package (first build is long)

# verify the infrastructure (no model calls; uses committed fixtures)
bash tests/run-tests.sh

# real campaign
python3 scripts/run-campaign.py \
  --model anthropic/claude-opus-5-fast --experiment run1 --levels 1

# figures (reads only the append-only records)
.venv/bin/python scripts/generate-plots.py --group-by model

# new model / fresh namespace, all history preserved
bash scripts/reset.sh opus-5-fast run2
```

Environment knobs (see `scripts/campaign-env.sh`): `KERNELEQ_CLANG`
(clang++-17; unset falls back to the pinned `silkeh/clang:17` docker image),
`KV_VERCORS`, `KV_LAKE`, `KV_PYTHON`, `KV_LEAN_TIMEOUT`,
`KV_VERCORS_TIMEOUT`, `KV_LEAN_MEM_MAX`.

## Layout

```
translator/                    CUDA -> Velvet-Lean translator (clang-17 AST
                               front end + emitter + shim headers + docs/
                               CUDA-FRAGMENT.md, TRANSLATOR.md, ARCHITECTURE.md)
scripts/                       campaign controller, gates, spec generator,
                               plots, reset, environment setup
.opencode/agents/              generator.md, prover.md (+ opencode.json at
                               the repo root: bash/webfetch/edit and
                               external-directory reads denied by default;
                               per-agent workspace-only edit grants and a
                               read ALLOWLIST — problem sources, spec
                               modules, helper library, proving environment,
                               archived candidates/logs, supporting Lean
                               defs and translator docs; everything else,
                               and anything outside the repo, is denied)
KernelBenchIR/                 fx IR artifacts (generated, gitignored)
KernelValidationSpecs/         handwritten reduction specs and locally generated specs
KernelValidation/proving-environment/   generated round contracts (leaf
                               files, never package members)
cuda-kernels/<model>/<exp>/    immutable archived candidates
logging/<model>/<exp>/         per-problem context, per-round records/logs,
                               and campaign.log: timestamped mirror of every
                               terminal progress line (appended across resumes)
logging/ledger.jsonl           append-only campaign ledger
reports/                       generate-plots.py output
tests/                         infrastructure self-tests + fixtures
```

Note: the plan documents `cuda-kernels/level-N/...` without a namespace; the
implementation inserts `<model>/<experiment>/` so that a model reset can
never overwrite a previous namespace's candidates (the plan's own
archive-immutability rule takes precedence).

## Extending spec coverage

`scripts/generate-spec-module.py` wires two families today:

- **Single-op unary elementwise** (`OP_TABLE`: relu, tanh, sigmoid): spec
  body must be definitionally TorchLean's scalar op at `Float32`
  (`op_eq_spec := rfl` guard).
- **Importer-desugared elementwise composites** (`COMPOSITE_TABLE`:
  leaky_relu, hardsigmoid, hardtanh, elu, selu, gelu): the generator PROBES
  the imported graph for its authoritative structure — IR nodes (id, parents,
  op tag), scalar-literal constants, output id — renders the constant payload,
  a tensor-level `chain` mirroring `FxImport`'s lowering, and NAMED per-node
  evaluator values (`nv<i>`), then proves `graph_denotes_chain` by stepped
  evaluation: one `rfl`-checked `Graph.evalAt` fact per node folded through
  the loop with `SpecFusion`'s `denoteAllFrom_step`/`_stop` lemmas (gen v4;
  the earlier single whole-graph `simp` ran out of memory on chains the
  length of SELU's). `chain` then fuses to `mapSpec spec` with
  `KernelValidation/SpecFusion.lean`'s induction lemmas. A wrong mirror
  fails a `rfl`/the build — nothing in Python is trusted.

- **Two-input rank-2 matmul** (`MATMUL_TARGETS`; the controller generates
  these specs with `--indexed`): the first multi-input
  family, wired END TO END. `NN.IR.Semantics` reinstates the n-ary evaluator
  entry (`Graph.denoteWith`: the k-th `.input` node, in id order, reads
  `inputs[k]` — the `FxGraph.inputIds` convention; additive, `evalNode` and
  the single-input evaluator untouched). The generated module proves
  `graph_denotes_reference` (the imported two-placeholder graph denotes
  `Spec.matMulSpec a b` for all inputs; regression test
  `KernelValidationTest/MatmulPair.lean`) and exposes `specAt`, the
  flat-buffer INDEXED contract spec built on
  `KernelValidation/IndexedSpecs.lean` (`toMatrix` is the single auditable
  row-major buffer↔tensor identification; `specAt` names the SAME
  `Spec.matMulSpec` constant as the graph theorem). The import gate wires the
  sidecar's `kernel_contract` as `--spec-indexed "<ns>.specAt __IN0__
  __IN1__"` plus dimension binds; `__IN<i>__`/`__NAT<i>__` placeholders are
  resolved by the translator against the candidate's own signature
  (documented convention: inputs A, B; output C; dims M, N, K in order).
  PROVER RECIPE (validated end to end on a naive flat matmul kernel —
  loom_solve closes it in ~15s): strengthen the inner accumulation loop with
  `invariant k ≤ K` and `invariant acc = KernelValidation.IndexedSpecs.dotAcc (fun kk => A[((r*K)+kk)]!) (fun kk => B[((kk*N)+c)]!) k`
  (each invariant ONE physical line — the audit masks whole lines); the @[grind]
  lemmas `dotAcc_succ`/`specAt_eq` land the final accumulator on the spec.
  Float note: Float32 `+` is non-associative, so `Spec.matMulSpec`'s k-fold
  ORDER is part of the spec — only same-order accumulation is bit-equal;
  tiled/tree reductions compute a different function and honestly fail.
- **Linear-head + elementwise epilogue** (level-2 `Gemm_*` family; `--indexed`
  only): one placeholder feeding `nn.Linear` (weight/bias in the denotation
  payload, keyed by node id) plus a pure elementwise epilogue over the gemm
  output and `get_attr` tensor constants (payload-carried via `flattenSpec`).
  `graph_denotes_reference` quantifies the input AND every parameter. Wired
  END TO END: the module emits `specAt` — a scalar epilogue over
  `IndexedSpecs.linearSpecAt` (`y[r,c] = Σₖ W[c,k]·x[r,k] + b[c]`, defined
  through the same `Graph.linearLeading` constant the graph theorem denotes) —
  plus the machine-checked `specAt_eq_reference` (the scalar epilogue commutes
  with entry extraction), and the sidecar `kernel_contract` the gate wires as
  `--spec-indexed "<ns>.specAt __IN0__ …"`. Signature convention: inputs
  x, W (N×K row-major, PyTorch [out,in] layout), b, then attr constants in
  node-id order; output; dims M (batch), N (out_features), K (in_features).
  Use the matmul dotAcc invariants with `W[(c*K)+kk]! * x[(r*K)+kk]!` factors,
  plus — when the epilogue's activation form lacks a bridge — a helper lemma
  reusing the S19 bridges (`KernelValidationSpecs.*` imports are whitelisted
  in the helper library).

Semantic notes recorded in the generated modules: gelu is judged against
NN.IR's Abramowitz–Stegun erf approximant (`Graph.geluAS`; the IR has no
exact erf). softplus is NOT wireable unconditionally: the evaluator's `log`
carries a runtime positivity guard, so its graph theorem needs a validity
hypothesis (future work, alongside multi-fx-node chains like swish/softsign
and indexed specs for reductions/losses).

Anything else reports NOT_WIREABLE and the problem is recorded
SPEC_UNAVAILABLE rather than mis-wired.
