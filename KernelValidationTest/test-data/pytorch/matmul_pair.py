"""Two-input matrix multiply, as a genuine PyTorch program.

Test contract: this exercises the *multi-input* path end to end. Every FX
`placeholder` becomes an `.input` node, and `NN.IR.Graph.denoteWith` feeds the
k-th input node from `inputs[k]` in id order.

The shapes are deliberately asymmetric — `(3,4) @ (4,2)` — so that a graph
which wired the two inputs into the wrong slots could not even typecheck as a
matmul, let alone denote the reference. `KernelValidationTest/MatmulPair.lean`
proves the imported graph denotes `Spec.matMulSpec a b` for all inputs, in
every scalar backend.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.matmul(a, b)


EXAMPLE_SHAPES = ((3, 4), (4, 2))
