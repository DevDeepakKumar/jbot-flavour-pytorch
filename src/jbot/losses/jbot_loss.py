"""jBOT losses: global [CLS] distillation, local particle distillation, and KoLeo."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class KoLeoLoss(nn.Module):
    """Kozachenko-Leonenko differential entropy regularizer (DINOv2 / jBOT).

    Encourages uniform dispersion of L2-normalized [CLS] embeddings in the batch
    by maximizing log-distance to each sample's nearest neighbor.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.shape[0] < 2:
            return embeddings.new_zeros(())
        z = F.normalize(embeddings, dim=-1, p=2)
        # Pairwise squared Euclidean distances on unit hypersphere: 2 - 2 <z_i, z_j>.
        sim = z @ z.transpose(0, 1)
        dist_sq = torch.clamp(2.0 - 2.0 * sim, min=0.0)
        eye = torch.eye(z.shape[0], device=z.device, dtype=torch.bool)
        dist_sq = dist_sq.masked_fill(eye, float("inf"))
        nn_dist = torch.sqrt(dist_sq.min(dim=-1).values + self.eps)
        return -torch.log(nn_dist + self.eps).mean()


@torch.no_grad()
def sinkhorn_knopp_teacher(
    teacher_logits: torch.Tensor,
    teacher_temp: float,
    n_iterations: int = 3,
) -> torch.Tensor:
    """Apply Sinkhorn-Knopp doubly-stochastic normalization (SwAV / DINOv2 style)."""
    scaled = teacher_logits / teacher_temp
    scaled = scaled - scaled.max()
    q = torch.exp(scaled).t()  # [K, B]
    b = q.shape[1]
    k = q.shape[0]
    q = q / (q.sum() + 1e-12)
    for _ in range(n_iterations):
        q = q / (q.sum(dim=1, keepdim=True) + 1e-12)
        q = q / k
        q = q / (q.sum(dim=0, keepdim=True) + 1e-12)
        q = q / b
    q = q * b
    return q.t()


class JBOTLoss(nn.Module):
    """Combined jBOT objective: L_CLS + L_Part + lambda * L_KoLeo."""

    def __init__(
        self,
        num_prototypes: int = 256,
        student_temp: float = 0.1,
        teacher_temp: float = 0.04,
        center_momentum: float = 0.9,
        cls_weight: float = 1.0,
        part_weight: float = 1.0,
        koleo_weight: float = 0.1,
        use_sinkhorn: bool = False,
    ) -> None:
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.cls_weight = cls_weight
        self.part_weight = part_weight
        self.koleo_weight = koleo_weight
        self.use_sinkhorn = use_sinkhorn

        self.register_buffer("cls_center", torch.zeros(1, num_prototypes))
        self.register_buffer("part_center", torch.zeros(1, num_prototypes))
        self.koleo = KoLeoLoss()

    @torch.no_grad()
    def _teacher_probs(self, logits: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        if self.use_sinkhorn:
            return sinkhorn_knopp_teacher(logits, self.teacher_temp)
        return F.softmax((logits - center) / self.teacher_temp, dim=-1)

    @staticmethod
    def _cross_entropy(student_logits: torch.Tensor, teacher_probs: torch.Tensor, student_temp: float) -> torch.Tensor:
        log_probs = F.log_softmax(student_logits / student_temp, dim=-1)
        return -(teacher_probs * log_probs).sum(dim=-1)

    @torch.no_grad()
    def _update_center(self, buffer: torch.Tensor, batch_logits: torch.Tensor) -> None:
        if batch_logits.numel() == 0:
            return
        batch_center = batch_logits.mean(dim=0, keepdim=True)
        buffer.mul_(self.center_momentum).add_(batch_center, alpha=1.0 - self.center_momentum)

    def forward(
        self,
        outputs: Dict[str, Dict[str, torch.Tensor]],
        valid_1: torch.Tensor,
        mask_1: torch.Tensor,
        valid_2: torch.Tensor,
        mask_2: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        s1, s2 = outputs["student_1"], outputs["student_2"]
        t1, t2 = outputs["teacher_1"], outputs["teacher_2"]

        # 1. Global [CLS] cross-view self-distillation.
        p_t1 = self._teacher_probs(t1["cls_logits"], self.cls_center)
        p_t2 = self._teacher_probs(t2["cls_logits"], self.cls_center)
        loss_cls = 0.5 * (
            self._cross_entropy(s1["cls_logits"], p_t2, self.student_temp).mean()
            + self._cross_entropy(s2["cls_logits"], p_t1, self.student_temp).mean()
        )

        # 2. Local masked particle in-view self-distillation (works for both aug & EMD pairs).
        m1 = mask_1 & valid_1
        m2 = mask_2 & valid_2
        part_losses = []
        t_part_collect = []

        for s_out, t_out, m_sel in ((s1, t1, m1), (s2, t2, m2)):
            if m_sel.any():
                if "part_logits_masked" in s_out:
                    s_tok = s_out["part_logits_masked"]
                    t_tok = t_out["part_logits_masked"]
                else:
                    s_tok = s_out["part_logits"][m_sel]
                    t_tok = t_out["part_logits"][m_sel]
                p_tok = self._teacher_probs(t_tok, self.part_center)
                part_losses.append(self._cross_entropy(s_tok, p_tok, self.student_temp).mean())
                t_part_collect.append(t_tok)

        if part_losses:
            loss_part = torch.stack(part_losses).mean()
        else:
            loss_part = loss_cls.new_zeros(())

        # 3. KoLeo dispersion regularizer on student [CLS] embeddings.
        loss_koleo = 0.5 * (self.koleo(s1["cls_emb"]) + self.koleo(s2["cls_emb"]))

        # Update running centers if not using Sinkhorn-Knopp.
        if self.training and not self.use_sinkhorn:
            self._update_center(self.cls_center, torch.cat([t1["cls_logits"], t2["cls_logits"]], dim=0))
            if t_part_collect:
                self._update_center(self.part_center, torch.cat(t_part_collect, dim=0))

        with torch.no_grad():
            h1 = -(p_t1 * torch.log(torch.clamp(p_t1, min=1e-12))).sum(dim=-1).mean()
            h2 = -(p_t2 * torch.log(torch.clamp(p_t2, min=1e-12))).sum(dim=-1).mean()
            teacher_cls_entropy = 0.5 * (h1 + h2)
            teacher_cls_center_norm = torch.linalg.vector_norm(self.cls_center)
            teacher_part_center_norm = torch.linalg.vector_norm(self.part_center)

        total = (
            self.cls_weight * loss_cls
            + self.part_weight * loss_part
            + self.koleo_weight * loss_koleo
        )
        return {
            "loss": total,
            "loss_cls": loss_cls,
            "loss_part": loss_part,
            "loss_koleo": loss_koleo,
            "teacher_cls_entropy": teacher_cls_entropy,
            "teacher_cls_center_norm": teacher_cls_center_norm,
            "teacher_part_center_norm": teacher_part_center_norm,
        }
