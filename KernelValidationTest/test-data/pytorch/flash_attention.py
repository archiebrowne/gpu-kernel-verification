"""Single-head self-attention: the semantic specification of FlashAttention.

FlashAttention (Dao et al. 2022) is an IO-aware *execution strategy* for
exact attention — tiling, online softmax, no materialized score matrix. Its
input/output specification is standard attention: `softmax(Q Kᵀ) V`. That
specification is what a semantic-equivalence proof needs, and it is what this
module expresses (self-attention: Q = K = V = x).

Unscaled (`scale = 1`): the 1/√d scale constant needs const-payload support
in the Lean importer, which is a separate leg.

`KernelValidationTest/FlashAttention.lean` proves the imported graph
semantically equivalent to TorchLean's composed reference
(`matMulSpec / softmaxSpec / swapFirstTwoSpec`).
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(x, x.transpose(0, 1))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, x)


EXAMPLE_SHAPE = (8, 16)
