"""Transverse-momentum-aware particle masking from jBOT (arXiv:2601.11719)."""

from __future__ import annotations

import torch


def compute_pt_aware_mask(
    pt: torch.Tensor,
    valid_mask: torch.Tensor,
    target_pt_ratio: float = 0.30,
    min_masked: int = 1,
) -> torch.Tensor:
    """Mask random constituents until cumulative pT is closest to `target_pt_ratio`.

    Algorithm (Section 2 of arXiv:2601.11719):
      1. Randomly permute the valid constituent indices of each jet.
      2. Accumulate normalized constituent pT fractions in shuffled order.
      3. Stop either right before or right after crossing `target_pt_ratio`,
         choosing whichever prefix gives cumulative pT closer to `target_pt_ratio`
         (while masking at least `min_masked` particles and leaving >= 1 visible).

    Args:
        pt: Particle transverse momenta [B, N_p].
        valid_mask: Boolean mask of real particles [B, N_p].
        target_pt_ratio: Target fraction of total jet pT to mask (default 0.30).
        min_masked: Minimum masked particles when a jet has >= 2 valid particles.

    Returns:
        Boolean mask [B, N_p] where True indicates a masked constituent.
    """
    batch_size, max_particles = pt.shape
    mask = torch.zeros(batch_size, max_particles, dtype=torch.bool, device=pt.device)

    for b in range(batch_size):
        valid_idx = torch.nonzero(valid_mask[b], as_tuple=False).squeeze(-1)
        n_valid = valid_idx.numel()
        if n_valid <= 1:
            continue

        perm = valid_idx[torch.randperm(n_valid, device=pt.device)]
        perm_pt = torch.clamp(pt[b, perm], min=0.0)
        total_pt = float(perm_pt.sum().item())
        if total_pt <= 0.0:
            n_choose = max(min_masked, int(round(target_pt_ratio * n_valid)))
            n_choose = min(n_choose, n_valid - 1)
            mask[b, perm[:n_choose]] = True
            continue

        cum_frac = torch.cumsum(perm_pt / total_pt, dim=0)
        # First index where cum_frac >= target_pt_ratio.
        above = torch.nonzero(cum_frac >= target_pt_ratio, as_tuple=False).squeeze(-1)
        if above.numel() == 0:
            k_after = n_valid - 1
            k_before = max(1, k_after)
        else:
            idx_cross = int(above[0].item())
            k_after = idx_cross + 1
            k_before = idx_cross

        # Clamp so at least min_masked are masked and at least 1 particle stays visible.
        k_after = min(max(k_after, min_masked), n_valid - 1)
        k_before = min(max(k_before, min_masked), n_valid - 1)

        err_after = abs(float(cum_frac[k_after - 1].item()) - target_pt_ratio)
        err_before = abs(float(cum_frac[k_before - 1].item()) - target_pt_ratio)
        k_best = k_before if err_before <= err_after else k_after

        mask[b, perm[:k_best]] = True

    return mask
