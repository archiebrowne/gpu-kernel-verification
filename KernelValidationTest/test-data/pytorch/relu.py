"""ReLU, as a genuine PyTorch program.

Test contract: this module is analyzed by `python/fx_analyzer.py` into
`KernelValidationTest/test-data/fxir/relu.fxir.json`, imported into Lean by `#import_fx_graph`, and
`KernelValidationTest/ReLU.lean` proves the imported graph semantically
equivalent to TorchLean's reference implementation (`Activation.reluSpec`).
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x)


EXAMPLE_SHAPE = (16, 256)
