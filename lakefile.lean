import Lake

open Lake DSL

require TorchLean from "TorchLean" --git "https://github.com/lean-dojo/TorchLean.git" @ "12f5c651f03b3890ec012d0a6bb45e3ea698c8d3"
require Velvet from "velvet433/velvet"

/-!
## Package metadata
-/

package KernelValidation where
  version := v!"0.0.1"
  -- Used by Reservoir for discovery if this package is ever published.
  keywords := #["math"]
  -- `lake test` resolves this to the `KernelValidationTest` lean_lib below.
  testDriver := "KernelValidationTest"
  -- `lake lint` runs Batteries' env-linter over the named library, mirroring
  -- mathlib's `lintDriver`.
  lintDriver := "batteries/runLinter"
  lintDriverArgs := #["KernelValidation"]

@[default_target]
lean_lib KernelValidation where
  -- Explicit module list, NOT `.submodules`: `KernelValidation/proving-environment/`
  -- holds generated per-round leaf artifacts (elaborated file-by-file with
  -- `lake env lean` by the campaign controller) that must never become package
  -- members — a broken candidate round file must not break `lake build`.
  globs := #[.one `KernelValidation,
             .one `KernelValidation.FxImport,
             .one `KernelValidation.Intrinsics,
             .one `KernelValidation.Float32Context,
             .one `KernelValidation.FloatLemmas,
             .one `KernelValidation.SpecFusion,
             .one `KernelValidation.IndexedSpecs]
  -- leanOptions := KernelValidationLeanOptions

/-- Generated per-problem specification modules (`#import_fx_graph` of the
problem's fx IR plus the scalar spec the kernel contract is wired against).
Written by `scripts/generate-spec-module.py`; built on demand by the import
gate via `lake build KernelValidationSpecs.Level<N>.<Slug>`. -/
lean_lib KernelValidationSpecs where
  globs := #[.submodules `KernelValidationSpecs]

/-- Per-problem helper lemma library, imported by every generated round
contract. Reset by the campaign controller at the start of each problem;
the caged prover agent may append fully proved lemmas during a problem
(audited by `validate-submission.sh`: forbidden constructs, import
whitelist, and the round file's `#print axioms`). Built on demand by the
import gate and validation hook via `lake build KernelValidationHelpers`. -/
lean_lib KernelValidationHelpers where
  globs := #[.one `KernelValidationHelpers]

/-- `lake test`: PyTorch → fxir → Lean import, proved equivalent to the
TorchLean reference implementations (see `KernelValidationTest.lean`). -/
lean_lib KernelValidationTest where
  globs := #[.one `KernelValidationTest, .submodules `KernelValidationTest]
