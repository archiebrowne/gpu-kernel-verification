"""Reverse cumulative sum, `flip → cumsum → flip`, as a genuine PyTorch program.

Test contract: this is the *new-op semantics* case. `flip` and `cumsum` are ops
this project added to `NN.IR`, and both are direction-sensitive: a cumsum that
accumulated the wrong way, or a flip that was a no-op, would still typecheck
and still pass shape inference. Only values distinguish them.

`KernelValidationTest/CumsumReverse.lean` therefore evaluates the imported
graph on a *concrete* rational input and proves each output entry equals the
expected literal — a machine-checked unit test rather than a shape argument.
Rationals are used because the graph is purely additive, so `ℚ` arithmetic is
exact and decidable (`NN.Spec.RationalAlgebraic`).

Mirrors KernelBench L1-91 (`91_cumsum_reverse`).
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(x.flip(1), dim=1).flip(1)


EXAMPLE_SHAPE = (2, 3)
