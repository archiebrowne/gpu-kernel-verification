"""Softmax over the last dimension, as a genuine PyTorch program.

Uses `dim=-1` deliberately: the analyzer records the kwarg verbatim and the
Lean-side importer normalizes the negative dimension against the input rank.
`KernelValidationTest/Softmax.lean` proves the imported graph semantically
equivalent to TorchLean's reference (`Activation.softmaxSpec`).
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(x, dim=-1)


EXAMPLE_SHAPE = (16, 256)
