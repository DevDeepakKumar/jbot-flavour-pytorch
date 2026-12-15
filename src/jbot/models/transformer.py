"""Permutation-equivariant Pre-LN Transformer encoder for jet particle clouds."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, token_valid: torch.Tensor) -> torch.Tensor:
        """Apply masked self-attention over [CLS] + particle tokens.

        Args:
            x: Input sequence [B, L, d_model].
            token_valid: Boolean mask [B, L] where True indicates valid (non-pad) tokens.
        """
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, L, D_h]
        q, k, v = qkv.unbind(dim=0)

        # Allow attending only to valid key positions: shape [B, 1, 1, L].
        attn_mask = token_valid[:, None, None, :].to(dtype=torch.bool)
        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.proj_drop(self.proj(out))


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block with FFN width 4 * d_model."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = int(d_model * mlp_ratio)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, token_valid: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), token_valid)
        x = x + self.mlp(self.norm2(x))
        return x


class JetTransformerEncoder(nn.Module):
    """Permutation-equivariant Transformer encoder over jet constituent clouds.

    Uses no positional encoding so output representations depend strictly on the
    set of constituent kinematic vectors, plus a learnable [CLS] token and [MASK] token.
    """

    def __init__(
        self,
        in_features: int = 7,
        d_model: int = 32,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(in_features, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
        particle_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of jets.

        Args:
            features: Constituent features [B, N_p, in_features].
            valid_mask: Boolean mask of real (unpadded) particles [B, N_p].
            particle_mask: Optional boolean mask [B, N_p] where True replaces the
                particle embedding with the learnable [MASK] token.

        Returns:
            cls_emb: Global jet representation [B, d_model].
            part_emb: Local particle representations [B, N_p, d_model].
        """
        bsz, _, _ = features.shape
        x = self.input_proj(features)

        if particle_mask is not None:
            replace = (particle_mask & valid_mask).unsqueeze(-1)
            mask_tok = self.mask_token.expand_as(x)
            x = torch.where(replace, mask_tok, x)

        # Keep padded positions strictly zero before prepending [CLS].
        x = x * valid_mask.unsqueeze(-1).to(dtype=x.dtype)

        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls_tokens, x], dim=1)  # [B, 1 + N_p, d_model]

        cls_valid = torch.ones(bsz, 1, dtype=torch.bool, device=valid_mask.device)
        token_valid = torch.cat([cls_valid, valid_mask.to(dtype=torch.bool)], dim=1)

        for block in self.blocks:
            seq = block(seq, token_valid)

        seq = self.norm(seq)
        cls_emb = seq[:, 0, :]
        part_emb = seq[:, 1:, :] * valid_mask.unsqueeze(-1).to(dtype=seq.dtype)
        return cls_emb, part_emb
