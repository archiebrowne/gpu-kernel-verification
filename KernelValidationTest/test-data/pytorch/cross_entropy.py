"""Cross-entropy loss, as a genuine PyTorch program.

Test contract: this is the *index-tensor* case — the only kernel in KernelBench
level 1 whose data is used as coordinates rather than as numbers. `targets` is
an int64 tensor, so the importer classifies its placeholder as an `inputIdx`
node (a separate static kind), and the loss lowers to
`softmax; log; gatherRows; negate; mean`.

`EXAMPLE_INPUTS` is supplied explicitly because the test sweep's default
`torch.randn` would produce float targets, which `F.cross_entropy` rejects
outright — the same dtype discipline the IR now mirrors.

`KernelValidationTest/CrossEntropy.lean` proves the imported graph denotes the
composed reference, feeding the target tensor through `denoteWith`'s separate
`idxInputs` stream. Because the IR's `log` is domain-checked, the proof carries
the positivity of the softmax output as an explicit hypothesis rather than
assuming it.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(predictions, targets)


EXAMPLE_SHAPES = ((4, 3), (4,))

EXAMPLE_INPUTS = (
    torch.randn(4, 3),
    torch.randint(0, 3, (4,)),
)
"""Explicit inputs: the targets must be integer class indices, not floats."""
