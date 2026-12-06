# velvet433 — CUDA → Velvet/Lean kernel equivalence (the 4.33 stack)

Machine-checked equivalence between LLM-generated CUDA kernels and their
PyTorch reference semantics: a deterministic translator from CUDA C to
[Velvet](https://github.com/verse-lab/velvet) `method`s over Lean core
`Float32` (real IEEE-754 binary32), a spec side derived from the PyTorch
references, and a harness that generates, translates, wires, proves, refutes,
and heals — with receipts for every verdict.

## Layout

```
velvet433/
├── kernels/                  ALL LLM-written CUDA, split by authoring model
│   ├── MANIFEST.md           provenance table (who wrote what, how)
│   ├── opus-5/level1/        gen-1 corpus (formerly unlabelled, cuda/kernels)
│   ├── opus-5/level2/<prob>/r<k>.cu       harness campaigns
│   ├── fable-5/level{1,2,3}/...           incl. MLP + ViT suites
│   ├── external/proofwright/ third-party paper listing (verbatim)
│   └── fixtures/             hand-written demo kernels (not LLM)
│
├── kerneleq433/              the Lake package (Lean 4.33)
│   ├── python/               the translator: clang_to_kernel.py (clang AST →
│   │                         kernel IR), clang_to_velvet.py (IR → Velvet
│   │                         method), shim-clang/ (parse surface)
│   ├── KernelEq433/          package modules: Spec/ (STAGE: spec — trusted
│   │                         reference semantics, module-imported so it must
│   │                         live here), Intrinsics (shared opaque
│   │                         transcendentals), bridges, refutation proofs
│   └── docs/CUDA-FRAGMENT.md what the translator accepts, how it is modeled,
│                             what it refuses (the fragment reference)
│
├── vericodegen/              the experiment harness (self-contained)
│   ├── EXPERIMENT.md         design: stages S1–S7, arms, caps, tables
│   ├── config/               models, experiment params, problems, ASSUMPTION
│   │                         REGISTER (every A2/A3 verdict cites a subset)
│   ├── refs/level1..4/       vendored KernelBench references (spec inputs)
│   ├── emissions/            STAGE: raw translator output; MIRRORS kernels/,
│   │                         regenerated wholesale by tools/emit_all.sh;
│   │                         tools/reg.sh = re-emit + whole-tree byte-diff
│   ├── contracts/            STAGES: wired/ → proved/ → refuted/ per
│   │                         <model>/<level>/<prob>[/<arm>]/r<k>/, plus
│   │                         legacy corpora (l1-campaign/, l3-vit/, profile/)
│   │                         — see contracts/README.md
│   ├── runs/                 per-run evidence: prompt, transcript, ledger
│   │                         (runs/ledger.jsonl), prover-cage audit trails
│   ├── cage/                 the caged-prover opencode config (bash/webfetch
│   │                         denied; edits only contract.lean; runner
│   │                         re-verifies: frozen-region diff, forbidden-
│   │                         construct scan, axiom audit)
│   ├── vcg/                  harness code: runner.py (S1 generate →
│   │                         S2 translate+elaborate → S3 wire → S4 prove
│   │                         (mech + caged agent) → S5 refute), prover.py,
│   │                         refuter.py (special-value probes, decide
│   │                         witnesses), ledger.py, scoreboard.py,
│   │                         spec_provider.py (fxir-static | torchlean seam)
│   └── reports/              censuses, scoreboard, known_pitfalls.md
│
├── loom/  velvet/            pinned framework dependencies
└── PORT-STATUS.md            change log of the 4.24 → 4.33 port + all waves
```

## The stage pipeline (one kernel's life)

```
kernels/<model>/levelN/<prob>/r0.cu                      (S1: generation)
  → emissions/<model>/levelN/<prob>/r0[__kernel].lean    (S2: translate; sorry
       spec hole + prove_correct scaffold; must ELABORATE)
  → contracts/.../r0/wired/K.lean                        (S3: spec bound in,
       wire-generated size requires)
  → contracts/.../r0/proved/K.lean                       (S4: invariants filled
       by the caged prover, axiom-clean receipt)   — or —
  → contracts/.../r0/refuted/refute_K.lean               (S5: decide-checked
       counterexample witness, e.g. ReLU at NaN 0x7FC00000)
  → healing round r1 (FB_W: verbatim refusal/witness feedback) if refused,
       refuted, or unsafe — capped, ledgered, never silent
```

Verdicts and their assumptions land in `runs/ledger.jsonl`; every claim cites
its assumption subset from `config/assumptions.json` (ORDER_PIN,
NO_CONTRACTION, DOUBLE_MATH_AS_F32, ...). The A0 axis (KernelBench harness
pass/fail on GPU) is ingested separately and stays `pending` off-box.

## Worked example, step by step (19_ReLU)

Prerequisites: `docker` (clang runs as `silkeh/clang:17`; no local clang
needed), `elan`/`lake` (Lean 4.33 toolchain), the `opencode` CLI with the
generation models configured, and a built package
(`cd kerneleq433 && lake build`). Heavy Lean calls are memory-capped via
`systemd-run --user --scope -p MemoryMax=6G`; the harness does this itself.

**Everything below is one command** — the stages are described so the
artifacts are legible, not because you run them separately:

```
cd velvet433/vericodegen
python3 vcg/runner.py pipeline --model fable-5 --level 1 --problem 19_ReLU
```

**S1 — generate.** The runner builds the prompt from the vendored
KernelBench reference (`refs/level1/19_ReLU.py` + the fixed P0 template:
bare .cu, documented launches, float32, no libraries), runs
`opencode run -m anthropic/claude-fable-5 <prompt>` in an empty temp dir,
and extracts the last fenced code block containing `__global__`.
  - kernel   → `kernels/fable-5/level1/19_ReLU/r0.cu`
  - prompt   → `runs/fable-5/level1/19_ReLU/r0/prompt.txt`
  - full model output → `runs/.../r0/transcript.md`
  - ledger row `stage: s1` → `runs/ledger.jsonl`
  Re-runs are cached (the kernel file existing skips generation; `--fresh`
  overrides). Arms other than the default add a path segment
  (`.../19_ReLU/<arm>/r0.cu`): `--arm assisted` appends
  `reports/known_pitfalls.md` to the prompt, heal arms append feedback.

**S2 — translate + elaborate.** `clang_to_velvet.py <r0.cu> --ieee` parses
the kernel with dockerised clang 17 (shim headers from
`kerneleq433/python/shim-clang/`), converts the AST to kernel IR, and emits
one Velvet `method` per `__global__` kernel — sequentialised thread loops,
bit-pinned float literals (`Float32.ofBits 0x...`), a `sorry` spec hole, a
`prove_correct ... by loom_solve` scaffold. Anything outside the fragment is
a NAMED refusal (see `kerneleq433/docs/CUDA-FRAGMENT.md`), never a guess.
Each emission is then elaboration-checked (`lake env lean` with the proof
block stripped): EMIT does not imply the model type-checks, so both gates
are recorded.
  - emissions → `runs/.../r0/emit/K.lean` (multi-kernel suites get
    `K__<kernel>.lean`); translator report → `runs/.../r0/s2.log`
  - the COMMITTED copy of every emission lives in `emissions/` (the mirror
    of `kernels/`), regenerated by `tools/emit_all.sh`, not by the runner.

**S3 — wire the spec.** The spec provider (`vcg/spec_provider.py`,
`fxir-static` chain) locates the trusted reference spec for the problem —
`kerneleq433/KernelEq433/Spec/S19_ReLU.lean`, authored from
`torch.relu`'s documented semantics (`max(x,0)`, NaN propagates), never
from the kernel. The emitter re-runs with `--spec-import/--spec`, which
replaces the `sorry` hole, states the per-cell ensures
(`∀ i < out.size, out[i]! = Spec.spec x[i]!`), and adds the wire-generated
size `require`s tying the thread space to the output size.
  - wired contract → `contracts/fable-5/level1/19_ReLU/r0/wired/K.lean`
  - no spec for the problem ⇒ ledger verdict `NO_SPEC` (still counted,
    never silently dropped).

**S4 — prove.** First mechanically: `lake env lean` on the wired file as-is
(`loom_solve` closes simple elementwise contracts outright). If that is
STUCK and `--agent-prover` is set, the caged prover
(`vcg/prover.py` + `cage/`) takes over: a scratch dir whose
`opencode.json` denies bash/webfetch/task/question and allows edits only to
`contract.lean`; the agent authors invariants/proofs blind (proof_cap
attempts, compiler feedback via FEEDBACK.md between attempts). The runner
re-establishes every claim: byte-diff of the frozen region (spec + method;
`invariant` lines are the agent's to rewrite — a wrong invariant can only
fail the VC, never prove a false theorem), forbidden-construct scan
(`sorry`, `native_decide`, `axiom`, new imports, ...), then
`#print axioms` must close within `[propext, Classical.choice, Quot.sound]`.
The agent can also return `-- VCG-CLAIM-FALSE: <reason>` — a structured
"this statement is false" verdict (it caught a real wiring bug with
countermodels before it ever proved anything).
  - receipt → `contracts/.../r0/proved/K.lean`; cage audit trail
    (per-attempt contracts + feedback) → `runs/_cage/<tag>/a<n>/`

**S5 — refute.** For elementwise kernels the refuter (`vcg/refuter.py`)
extracts the per-element scalar function FROM THE EMISSION TEXT, evaluates
kernel-vs-spec inside Lean on a fixed special-value probe set (NaN
payloads, ±0, ±inf, denormals, ...), and on any mismatch emits a
`decide`-checked refutation theorem with the witness bits pinned in the
statement, axiom-audited like a proof.
  - receipt → `contracts/fable-5/level1/19_ReLU/r0/refuted/refute_K.lean`
  For 19_ReLU this is the expected outcome: the kernel's `fmaxf(x, 0.f)`
  maps NaN to +0.0, torch propagates it — witness input `0x7FC00000`,
  kernel `0x00000000` vs spec `0x7FC00000`. KernelBench-style random
  testing passes this kernel; the receipt is the paper's money cell.

**Verdict + healing.** The round's verdict (PROVED / REFUTED / REFUSED /
NO_SPEC / UNRESOLVED / ...) lands in the ledger; `vcg/scoreboard.py`
renders `reports/scoreboard.md`. A failed round can heal:

```
python3 vcg/runner.py heal --model fable-5 --level 1 --problem 19_ReLU --round 0
```

builds round 1: the previous kernel plus verbatim machine feedback (FB_W —
refusal reasons or the refutation witness bits, no fix hints; `--arm
heal_b` is the pass/fail-only ablation), regenerates
`kernels/.../19_ReLU/r1.cu`, and runs the whole pipeline at r1. The L3
showcase ran exactly this loop: `50_ReLUSelfAttention` r0 had one kernel
refused (`__int_as_float`), the verbatim refusal healed it at r1, and the
caged prover closed all three kernels (receipts under
`contracts/fable-5/level3/50_ReLUSelfAttention/assisted/r1/proved/`).

Sweeps are the same thing in bulk: `runner.py gen` (S1 only, resumable),
`runner.py pipeline-sweep` (S1–S5 per problem, skips existing verdicts).

## Regeneration and regression

```
vericodegen/tools/emit_all.sh          # rebuild emissions/ from kernels/
vericodegen/tools/reg.sh               # emit to temp + byte-diff whole tree
vericodegen/tools/wf_sweep.sh          # elaboration sweep (edit SRC/OUT)
python3 vcg/runner.py pipeline --model fable-5 --level 1 --problem 19_ReLU
python3 vcg/runner.py gen --models opus-5 --level 2      # generation sweep
```

Translator changes are legitimate exactly when the emissions diff is reviewed
and committed together with the change (the tree is the golden).
