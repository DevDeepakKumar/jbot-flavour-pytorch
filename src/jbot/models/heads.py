"""DINO / iBOT-style projection head matching jBOT dimensions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class DINOHead(nn.Module):
    """MLP projection head followed by L2 normalization and weight-normalized prototypes.

    Per arXiv:2601.11719:
      - Two hidden layers of sizes 2 * d_model and d_model
      - Bottleneck projection dimension d_proj = d_model // 2
      - Weight-normalized linear prototype layer mapping d_proj -> num_prototypes
    """

    def __init__(
        self,
        d_model: int,
        num_prototypes: int = 256,
        bottleneck_dim: int | None = None,
    ) -> None:
        super().__init__()
        d_proj = bottleneck_dim if bottleneck_dim is not None else max(8, d_model // 2)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_proj),
        )
        self.last_layer = weight_norm(nn.Linear(d_proj, num_prototypes, bias=False))
        # Initialize unit direction scale like DINO/iBOT.
        self.last_layer.parametrizations.weight.original0.data.fill_(1.0)
        self.last_layer.parametrizations.weight.original0.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project embeddings of shape [..., d_model] -> prototype logits [..., num_prototypes]."""
        proj = self.mlp(x)
        proj = F.normalize(proj, dim=-1, p=2)
        return self.last_layer(proj)
