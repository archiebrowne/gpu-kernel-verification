import KernelValidationTest.ReLU
import KernelValidationTest.Softmax
import KernelValidationTest.MeanMultiAxis
import KernelValidationTest.Softsign
import KernelValidationTest.MatmulPair

/-!
# KernelValidation test suite (`lake test`)

Each test: genuine PyTorch code (`KernelValidationTest/test-data/pytorch/*.py`) → FX static analysis
(`KernelValidationTest/test-data/fxir/*.fxir.json`, regenerate with
`.venv/bin/python scripts/fx_analyzer.py --tests KernelValidationTest/test-data/pytorch KernelValidationTest/test-data/fxir`) →
`#import_fx_graph` → a machine-checked proof of semantic equivalence with the
TorchLean reference implementation. Elaborating this library is the test run.

## What each test pins down

The translation table is the trusted part of this pipeline, so the tests target
the places where it does real semantic work rather than the places where it is
a one-line op mapping.

| Test | Exercises |
|---|---|
| `ReLU` | the pipeline end to end on the simplest possible graph |
| `Softmax` | negative-dim normalization (`dim=-1`) |
| `MeanMultiAxis` | multi-axis reduction lowered to a **descending** reduce chain |
| `Softsign` | composite lowering (`a / b` → `inv`, `mul_elem`), scalar literals as `const` nodes, and the `Payload` boundary that `scalarConsts` documents |
| `MatmulPair` | the **multi-input** path: `Graph.denoteWith` feeds each `.input` node positionally (`FxGraph.inputIds` convention); asymmetric `(3,4) @ (4,2)` shapes pin the slot wiring, and the proof pins the evaluator's `matmul` at empty leading shape to `Spec.matMulSpec` |

Every test is **generic in the scalar type**: one theorem covers ℝ, `Float`,
ℚ, and every other `Context` instance simultaneously.

NOTE (TorchLean upgrade): `CumsumReverse` and `CrossEntropy` were removed —
the upgraded IR dropped `cumsum`/`cumprod`, `flip` and
`inputIdx`/`gatherRows`, so those graphs no longer import (or their
equivalence theorems can no longer be stated). `MatmulPair` was also removed
with them when the upgrade dropped the multi-input `denoteWith` machinery; it
is restored now that `NN.IR.Semantics` reinstates `Graph.denoteWith`. `FlashAttention` was also removed: the upgraded evaluator lowers
`transpose` through `Graph.swapDepthsForPerm`, whose `while` loop makes it a
`partial`-backed definition — opaque to kernel reduction AND to simp — so a
concrete transpose denotation is unprovable downstream (upstream's own
`evalAt_permute_eq` takes the permutation result as a hypothesis for the
same reason).
-/
