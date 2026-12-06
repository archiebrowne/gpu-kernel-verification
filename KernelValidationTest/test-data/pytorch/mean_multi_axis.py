"""Mean over *two* axes at once, as a genuine PyTorch program.

Test contract: `NN.IR` reduces one axis per node, so `dim=[1, 2]` is lowered to
a chain of `reduce_mean` nodes. The chain must run in **descending** axis order:
reducing axis 1 first would renumber axis 2, so an ascending chain silently
reduces the wrong data (or falls out of range). This test pins that ordering —
the shape `(2, 3, 4)` has three distinct extents, so a mis-ordered chain
produces a differently-shaped result and fails `checkShapes` at import time,
while a same-shape mis-ordering would fail the equivalence proof.

`KernelValidationTest/MeanMultiAxis.lean` proves the imported graph denotes
`reduceMean 1 (reduceMean 2 x)`.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=[1, 2])


EXAMPLE_SHAPE = (2, 3, 4)
