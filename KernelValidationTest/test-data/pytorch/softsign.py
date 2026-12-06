"""Softsign, `x / (1 + |x|)`, as a genuine PyTorch program.

Test contract: this is the *composite lowering* case. `NN.IR` has no division
op and no scalar literals, so the importer lowers this one line into six IR
nodes: `abs`, a scalar `const`, a `broadcastTo`, `add`, `inv`, `mul_elem`.
Three importer behaviours are pinned at once:

- division becomes `inv` followed by `mul_elem` (in that operand order),
- the Python literal `1` becomes a scalar `const` node broadcast to the
  operand shape, with its value recorded in `FxGraph.scalarConsts`, and
- the literal appears in argument *position 0* (`1 + |x|` traces as
  `operator.add(1, abs)`), so operand handling cannot assume tensor-first.

`KernelValidationTest/Softsign.lean` supplies the const value through an
explicit `Payload` — the boundary that `scalarConsts` documents — and proves
the graph denotes the composed TorchLean reference.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / (1 + torch.abs(x))


EXAMPLE_SHAPE = (4, 3)
