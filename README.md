# KernelValidation

Code for **“Proving LLM-Generated GPU Kernels Correct and Safe: Floating-Point
Verification in Lean and VerCors”** (anonymous submission to the NeurIPS 2026
Workshop on AI for Verifiable Coding; author details withheld for double-blind
review).

The repository is a deterministic experiment harness measuring an LLM's
ability to generate CUDA kernels that are **both** semantically equivalent to
their PyTorch reference (Lean 4, machine-checked, over genuine IEEE-754
`Float32`) **and** thread/memory safe (VerCors). A deterministic campaign
controller owns the whole workflow; models only ever write candidate kernels
and repair proofs in caged workspaces. **See [CAMPAIGN.md](CAMPAIGN.md) for
the trust architecture and the full campaign runbook.**

## Requirements

The campaign was run on Ubuntu (WSL works); macOS can build the Lean side but
the gates expect clang-17 and VerCors as provisioned below.

| Requirement | Used for | Notes |
|---|---|---|
| Lean 4 toolchain (elan + lake) | all proofs | pinned to `leanprover/lean4:v4.33.0` by `lean-toolchain`; install elan from <https://leanprover.github.io> |
| clang-17 | CUDA → Lean translator front end | installed by `scripts/setup-environment.sh`; without it the translator falls back to the pinned `silkeh/clang:17` docker image |
| JDK 17+ and VerCors 2.4.0 | safety verification | installed by `scripts/setup-environment.sh` |
| Python 3.10+ venv with torch (CPU), numpy, matplotlib | fx tracing, controller, plots | created by `scripts/setup-environment.sh` at `.venv/` |
| [OpenCode](https://opencode.ai) CLI | model invocations | the controller shells out to `opencode run --agent generator/prover`; verified (not installed) by the setup script |
| **Model access** | the two campaign models | see below |

### Model access (subscriptions / API keys)

The production campaign uses two models through OpenCode; you need working
credentials for both **before** starting a run (`opencode auth login`, or the
provider environment variables OpenCode supports):

- `anthropic/claude-opus-5-fast` — requires an **Anthropic API key** with
  access to Opus 5 (metered API). Our full 30-problem campaign cost roughly
  **US\$220** of Anthropic API usage.
- `openai/gpt-5.6-terra-fast` — requires **OpenAI access** to GPT-5.6 Terra,
  either an API key or a subscription seat signed into OpenCode. Billed
  through a seat, our campaign consumed tokens worth roughly US\$9 at list
  rates.

No GPU is needed anywhere: every verification stage (CUDA import, Lean
elaboration, Z3, VerCors) runs on CPU, and kernels are verified, never
executed. Expect the full two-model campaign to take on the order of a day of
wall-clock time (ours: ~14 h for GPT-5-fast over 131 rounds, ~9 h for
Opus-5-fast over 102 rounds, on a single workstation).

## Setup

```bash
bash scripts/setup-environment.sh    # Ubuntu/WSL: clang-17, JDK+VerCors on PATH, venv
lake build                           # root Lean package (first build is long)
lake build KernelValidationSpecs KernelValidationHelpers   # spec modules + helper lib
bash tests/run-tests.sh              # infrastructure self-test, no model calls
```

The 30 campaign problems' fx IR artifacts (`KernelBenchIR/level{1,2}/*.fxir.json`)
are vendored so a fresh clone builds immediately; they can be regenerated from
the vendored KernelBench problems with
`.venv/bin/python scripts/analyze_kernelbench.py --levels 1 2`.

## Running the campaign

The production sweep runs both paper models sequentially over the 30
compiled-spec problems (KernelBench levels 1 and 2), exactly as in the paper:

```bash
bash scripts/run-production.sh                     # foreground
nohup bash scripts/run-production.sh > production.out 2>&1 &   # detached
```

Each model's campaign is crash-resumable: rerunning the script skips completed
problems and resumes partial ones (`bash scripts/run-production.sh opus-5-fast`
resumes from the second model). Do **not** run `lake build` while a campaign
is running — the controller owns the build cache.

Outputs, per model, under the `prod` experiment namespace:

- `logging/<model-tag>/prod/` — per-problem/per-round logs, prompts, feedback,
  authoritative `round.json` records, and `summary.json` files;
  `logging/timeline.log` records campaign/problem/round boundaries.
- `cuda-kernels/<model-tag>/prod/` — every archived candidate kernel.
- `KernelValidation/proving-environment/<model-tag>/prod/` — the generated
  per-round Lean proving environments.

Figures and tables from the paper are regenerated from the logs with:

```bash
.venv/bin/python scripts/generate-plots.py         # writes reports/campaign_paper/
```

To run a single model or a subset of problems directly:

```bash
python3 scripts/run-campaign.py --model anthropic/claude-opus-5-fast \
    --model-tag opus-5-fast --experiment myrun --levels 1 --problems 19_ReLU \
    --prover-budget 300
```

## How it works

### The spec side: PyTorch programs with a formal semantics

```
PyTorch nn.Module ──fx_analyzer.py──▶ FX graph IR (kv.fxir.v1 JSON) ──#import_fx_graph──▶ NN.IR.Graph
```

- **`scripts/fx_analyzer.py`** symbolically traces a model with `torch.fx`, annotates
  every node with shape/dtype metadata (`ShapeProp`), and serializes the dataflow graph
  losslessly to JSON. It contains no per-op logic: targets are recorded under fully
  qualified names, so nothing can be silently mistranslated on the Python side.
- **`KernelValidation/FxImport.lean`** provides
  `#import_fx_graph name from "file.json"`: at elaboration time it translates the
  artifact into TorchLean IR through an explicit target → `OpKind` table (unsupported
  targets are compile errors naming the target), validates it with TorchLean's
  `checkWellFormed`/`checkShapes`, and defines `name : FxGraph`.
- The imported graph is an ordinary Lean value with a denotational semantics
  (`NN.IR.Graph.denote`), generic over the scalar backend: theorems proved about it
  hold over ℝ (`Context ℝ`), `Float`, `ℚ`, and — for the kernel campaign — core
  `Float32` (`KernelValidation/Float32Context.lean`), with transcendental functions
  mapped to shared opaque symbols (`KernelValidation/Intrinsics.lean`).
- **`scripts/generate-spec-module.py`** turns a problem's fx IR into a Lean spec
  module (`KernelValidationSpecs/Level<N>/S<slug>.lean`) carrying the scalar `spec`
  the kernel contract is wired against and a machine-checked proof
  (`graph_denotes_spec`) that the imported PyTorch graph denotes exactly
  `mapSpec spec`. The spec is never authored by a model and never derived from
  the kernel.

### The kernel side: CUDA → Lean, gated and validated

- **`translator/`** — the deterministic CUDA → Velvet-Lean translator
  (clang-17 AST front end; the accepted fragment is `translator/docs/CUDA-FRAGMENT.md`).
- **`scripts/import-kernel-in-lean.sh`** — strict admission gate (`IMPORT_OK` only if
  every kernel translates, every emitted file elaborates, and spec wiring succeeds).
- **`scripts/validate-submission.sh`** — unconditional post-round hook: independent
  Lean rerun + frozen-region/forbidden/axiom audits, and **VerCors as the
  authoritative thread and memory safety validator**.
- **`scripts/run-campaign.py`** — the sole workflow owner (rounds, valid attempts,
  archiving, feedback, ledger, and the per-problem helper lemma library
  `KernelValidationHelpers.lean`: prover-extendable, audited, reset per problem,
  archived). OpenCode agents (`.opencode/agents/`) only write candidates and
  repair proofs in caged workspaces.

## Tests

Each `lake test` case runs the full spec pipeline with a proof as the pass
condition: genuine PyTorch in `KernelValidationTest/test-data/pytorch/*.py`,
generated IR in `KernelValidationTest/test-data/fxir/`, and a theorem that the
imported graph is semantically equivalent to the TorchLean reference for every
input.

```bash
lake test                    # spec-pipeline proofs
bash tests/run-tests.sh      # gates + controller end-to-end with a mock generator
```

`tests/run-tests.sh --quick` skips the Lean/VerCors-heavy stages. Neither
invokes a model.

## Repository map

| Area | What lives there |
|---|---|
| `TorchLean/` | vendored TorchLean (the PyTorch denotational semantics used as the trusted reference) |
| `KernelValidation/` | fx import, `Float32` context, opaque intrinsics, indexed specs |
| `KernelValidationSpecs/` | generated per-problem spec modules with `graph_denotes_spec` proofs |
| `KernelBenchIR/` | vendored fx IR artifacts for the 30 campaign problems (regenerable) |
| `KernelBench/` | vendored problem set |
| `translator/` | deterministic CUDA→Velvet-Lean translator (+ docs) |
| `velvet433/` | Lean-4.33 Velvet + Loom forks (proof automation for the translated kernels) |
| `scripts/` | campaign controller, gates, spec generation, plots |
| `.opencode/`, `opencode.json` | caged model agents (generator, prover) |
| `tests/` | infrastructure self-tests + fixtures (no model calls) |

## Citation

A citation entry will be added on de-anonymisation.
