"""Student-teacher jBOT model wrapper with EMA updates."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn

from jbot.models.heads import DINOHead
from jbot.models.transformer import JetTransformerEncoder


@dataclass
class JBOTConfig:
    """Architecture hyperparameters for jBOT-S and jBOT-B."""

    in_features: int = 7
    d_model: int = 32
    depth: int = 2
    num_heads: int = 4
    mlp_ratio: float = 4.0
    num_prototypes: int = 256
    bottleneck_dim: int | None = None
    shared_head: bool = False
    dropout: float = 0.0

    @classmethod
    def small(cls, num_prototypes: int = 256, in_features: int = 7) -> "JBOTConfig":
        """jBOT-S: d_model=32, 2 blocks, 4 heads."""
        return cls(
            in_features=in_features,
            d_model=32,
            depth=2,
            num_heads=4,
            num_prototypes=num_prototypes,
        )

    @classmethod
    def base(cls, num_prototypes: int = 256, in_features: int = 7, num_heads: int = 4) -> "JBOTConfig":
        """jBOT-B: d_model=64, 4 blocks (defaults to 4 heads so d_model % num_heads == 0)."""
        return cls(
            in_features=in_features,
            d_model=64,
            depth=4,
            num_heads=num_heads,
            num_prototypes=num_prototypes,
        )


class JBOTBranch(nn.Module):
    """Single branch (student or teacher) combining encoder + CLS & particle heads."""

    def __init__(self, cfg: JBOTConfig) -> None:
        super().__init__()
        self.backbone = JetTransformerEncoder(
            in_features=cfg.in_features,
            d_model=cfg.d_model,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
        )
        self.cls_head = DINOHead(
            d_model=cfg.d_model,
            num_prototypes=cfg.num_prototypes,
            bottleneck_dim=cfg.bottleneck_dim,
        )
        if cfg.shared_head:
            self.part_head = self.cls_head
        else:
            self.part_head = DINOHead(
                d_model=cfg.d_model,
                num_prototypes=cfg.num_prototypes,
                bottleneck_dim=cfg.bottleneck_dim,
            )

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
        particle_mask: torch.Tensor | None = None,
        eval_part_mask: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        cls_emb, part_emb = self.backbone(features, valid_mask, particle_mask=particle_mask)
        cls_logits = self.cls_head(cls_emb)
        out: Dict[str, torch.Tensor] = {
            "cls_emb": cls_emb,
            "part_emb": part_emb,
            "cls_logits": cls_logits,
        }
        if eval_part_mask is not None:
            out["part_logits_masked"] = (
                self.part_head(part_emb[eval_part_mask])
                if eval_part_mask.any()
                else cls_logits.new_zeros((0, cls_logits.shape[-1]))
            )
        else:
            out["part_logits"] = self.part_head(part_emb)
        return out


class JBOTModel(nn.Module):
    """jBOT self-distillation framework with EMA teacher."""

    def __init__(self, cfg: JBOTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.student = JBOTBranch(cfg)
        self.teacher = copy.deepcopy(self.student)
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        """Update teacher parameters as an EMA of student parameters."""
        for p_s, p_t in zip(self.student.parameters(), self.teacher.parameters()):
            p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)

    @staticmethod
    def cosine_ema_schedule(step: int, total_steps: int, base: float = 0.996, end: float = 1.0) -> float:
        """Cosine momentum schedule rising from `base` to `end`."""
        if total_steps <= 1:
            return end
        progress = min(max(step / (total_steps - 1), 0.0), 1.0)
        return end - (end - base) * (0.5 * (1.0 + math.cos(math.pi * progress)))

    def forward(
        self,
        feat_1: torch.Tensor,
        valid_1: torch.Tensor,
        mask_1: torch.Tensor,
        feat_2: torch.Tensor,
        valid_2: torch.Tensor,
        mask_2: torch.Tensor,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Run student (masked) and teacher (unmasked) forward passes on two views."""
        sel_1 = mask_1 & valid_1
        sel_2 = mask_2 & valid_2
        student_1 = self.student(feat_1, valid_1, particle_mask=mask_1, eval_part_mask=sel_1)
        student_2 = self.student(feat_2, valid_2, particle_mask=mask_2, eval_part_mask=sel_2)
        with torch.no_grad():
            teacher_1 = self.teacher(feat_1, valid_1, particle_mask=None, eval_part_mask=sel_1)
            teacher_2 = self.teacher(feat_2, valid_2, particle_mask=None, eval_part_mask=sel_2)
        return {
            "student_1": student_1,
            "student_2": student_2,
            "teacher_1": teacher_1,
            "teacher_2": teacher_2,
        }

    @torch.no_grad()
    def encode(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
        use_teacher: bool = True,
    ) -> torch.Tensor:
        """Extract frozen [CLS] jet embeddings for downstream anomaly detection."""
        branch = self.teacher if use_teacher else self.student
        cls_emb, _ = branch.backbone(features, valid_mask, particle_mask=None)
        return cls_emb


def build_jbot_s(num_prototypes: int = 256, in_features: int = 7, **kwargs) -> JBOTModel:
    """Construct jBOT-S (d_model=32, depth=2, num_heads=4)."""
    cfg = JBOTConfig(
        in_features=in_features,
        d_model=32,
        depth=2,
        num_heads=4,
        num_prototypes=num_prototypes,
        **kwargs,
    )
    return JBOTModel(cfg)


def build_jbot_b(num_prototypes: int = 256, in_features: int = 7, num_heads: int = 4, **kwargs) -> JBOTModel:
    """Construct jBOT-B (d_model=64, depth=4; note d_model=64 requires num_heads dividing 64)."""
    cfg = JBOTConfig(
        in_features=in_features,
        d_model=64,
        depth=4,
        num_heads=num_heads,
        num_prototypes=num_prototypes,
        **kwargs,
    )
    return JBOTModel(cfg)
