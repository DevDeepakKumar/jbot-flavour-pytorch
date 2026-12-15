"""Physics-informed jet augmentations from jBOT (arXiv:2601.11719)."""

from __future__ import annotations

import math
from typing import Tuple

import torch

from jbot.data.features import wrap_delta_phi


def rotate_jet(
    eta_rel: torch.Tensor,
    phi_rel: torch.Tensor,
    valid_mask: torch.Tensor,
    angles: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Uniformly rotate constituents around the jet axis in (eta_rel, phi_rel)."""
    batch_size = eta_rel.shape[0]
    if angles is None:
        angles = torch.rand(batch_size, 1, device=eta_rel.device, dtype=eta_rel.dtype) * (2.0 * math.pi)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    rot_eta = eta_rel * cos_a - phi_rel * sin_a
    rot_phi = wrap_delta_phi(eta_rel * sin_a + phi_rel * cos_a)
    mask_f = valid_mask.to(dtype=eta_rel.dtype)
    return rot_eta * mask_f, rot_phi * mask_f


def gaussian_smear(
    eta_rel: torch.Tensor,
    phi_rel: torch.Tensor,
    pt: torch.Tensor,
    valid_mask: torch.Tensor,
    sigma_pos: float = 0.01,
    sigma_pt_frac: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply Gaussian angular (and optional pT) smearing to valid constituents."""
    mask_f = valid_mask.to(dtype=eta_rel.dtype)
    smeared_eta = (eta_rel + sigma_pos * torch.randn_like(eta_rel)) * mask_f
    smeared_phi = wrap_delta_phi(phi_rel + sigma_pos * torch.randn_like(phi_rel)) * mask_f
    if sigma_pt_frac > 0.0:
        scale = torch.clamp(1.0 + sigma_pt_frac * torch.randn_like(pt), min=0.05)
        smeared_pt = pt * scale * mask_f
    else:
        smeared_pt = pt * mask_f
    return smeared_eta, smeared_phi, smeared_pt


def collinear_split(
    eta_rel: torch.Tensor,
    phi_rel: torch.Tensor,
    pt: torch.Tensor,
    valid_mask: torch.Tensor,
    split_prob: float = 0.25,
    angular_jitter: float = 0.005,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perform pT-conserving collinear splitting into available padding slots.

    For each jet, valid particles selected with probability `split_prob` are split
    into two daughters with momenta z * pT and (1 - z) * pT so total pT is exact.
    Splitting stops when no padding slots remain in `max_particles`.
    """
    batch_size, max_particles = eta_rel.shape
    out_eta = eta_rel.clone()
    out_phi = phi_rel.clone()
    out_pt = pt.clone()
    out_mask = valid_mask.clone()

    for b in range(batch_size):
        valid_idx = torch.nonzero(valid_mask[b], as_tuple=False).squeeze(-1)
        empty_idx = torch.nonzero(~valid_mask[b], as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0 or empty_idx.numel() == 0:
            continue

        # Prefer splitting randomly chosen valid particles up to empty slot count.
        perm = valid_idx[torch.randperm(valid_idx.numel(), device=eta_rel.device)]
        n_candidates = int((torch.rand(perm.numel(), device=eta_rel.device) < split_prob).sum().item())
        n_splits = min(n_candidates, empty_idx.numel())

        for s in range(n_splits):
            parent = perm[s]
            slot = empty_idx[s]
            z = float(torch.empty((), device=eta_rel.device).uniform_(0.1, 0.9).item())
            p_total = out_pt[b, parent].clone()
            out_pt[b, parent] = z * p_total
            out_pt[b, slot] = (1.0 - z) * p_total

            d_eta = float(torch.randn((), device=eta_rel.device).item()) * angular_jitter
            d_phi = float(torch.randn((), device=eta_rel.device).item()) * angular_jitter
            out_eta[b, slot] = out_eta[b, parent] + d_eta
            out_phi[b, slot] = wrap_delta_phi(out_phi[b, parent] + d_phi)
            out_mask[b, slot] = True

    return out_eta, out_phi, out_pt, out_mask


def augment_jet_batch(
    eta_rel: torch.Tensor,
    phi_rel: torch.Tensor,
    pt: torch.Tensor,
    valid_mask: torch.Tensor,
    sigma_pos: float = 0.01,
    split_prob: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply full baseline jBOT augmentation chain (split -> smear -> rotate)."""
    a_eta, a_phi, a_pt, a_mask = collinear_split(
        eta_rel, phi_rel, pt, valid_mask, split_prob=split_prob
    )
    a_eta, a_phi, a_pt = gaussian_smear(a_eta, a_phi, a_pt, a_mask, sigma_pos=sigma_pos)
    a_eta, a_phi = rotate_jet(a_eta, a_phi, a_mask)
    return a_eta, a_phi, a_pt, a_mask
