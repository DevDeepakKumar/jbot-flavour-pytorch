"""Transverse-momentum-aware particle masking from jBOT (arXiv:2601.11719)."""

from __future__ import annotations

import torch


def compute_pt_aware_mask(
    pt: torch.Tensor,
    valid_mask: torch.Tensor,
    target_pt_ratio: float = 0.30,
    min_masked: int = 1,
) -> torch.Tensor:
    """Vectorized masking of random constituents until cumulative pT ~= `target_pt_ratio`.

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
    bsz, max_particles = pt.shape
    device = pt.device
    valid = valid_mask.to(dtype=torch.bool)
    n_valid = valid.sum(dim=-1)  # [B]

    # Assign random scores in [0, 1) to valid tokens and 2.0 to padded tokens so valid come first.
    rand_scores = torch.rand(bsz, max_particles, device=device)
    sort_keys = torch.where(valid, rand_scores, torch.full_like(rand_scores, 2.0))
    perm = torch.argsort(sort_keys, dim=-1)  # [B, N_p]

    pt_valid = torch.clamp(pt, min=0.0) * valid.to(dtype=pt.dtype)
    total_pt = pt_valid.sum(dim=-1, keepdim=True)  # [B, 1]
    has_pt = total_pt > 0.0

    # Fallback uniform weights when total_pt == 0.
    uniform_w = valid.to(dtype=pt.dtype) / torch.clamp(n_valid.unsqueeze(-1).to(dtype=pt.dtype), min=1.0)
    norm_pt = torch.where(has_pt, pt_valid / torch.clamp(total_pt, min=1e-12), uniform_w)

    ordered_pt = torch.gather(norm_pt, dim=-1, index=perm)
    cum_frac = torch.cumsum(ordered_pt, dim=-1)  # [B, N_p]

    # For each jet, find first position crossing target_pt_ratio.
    crossed = cum_frac >= target_pt_ratio
    # argmax returns first True index (or 0 if all False -> handle via any()).
    idx_cross = torch.argmax(crossed.to(dtype=torch.int64), dim=-1)
    any_cross = crossed.any(dim=-1)

    max_k = torch.clamp(n_valid - 1, min=0)
    k_after = torch.where(any_cross, idx_cross + 1, max_k)
    k_before = torch.where(any_cross, idx_cross, max_k)

    min_k = torch.clamp(torch.full_like(n_valid, min_masked), max=max_k)
    k_after = torch.clamp(k_after, min=min_k, max=max_k)
    k_before = torch.clamp(k_before, min=min_k, max=max_k)

    # Evaluate cumulative pT errors at k_before and k_after (1-indexed lengths -> 0-indexed gather).
    idx_a = torch.clamp(k_after - 1, min=0).unsqueeze(-1)
    idx_b = torch.clamp(k_before - 1, min=0).unsqueeze(-1)
    err_after = (torch.gather(cum_frac, dim=-1, index=idx_a).squeeze(-1) - target_pt_ratio).abs()
    err_before = (torch.gather(cum_frac, dim=-1, index=idx_b).squeeze(-1) - target_pt_ratio).abs()

    k_best = torch.where(err_before <= err_after, k_before, k_after)
    k_best = torch.where(n_valid > 1, k_best, torch.zeros_like(k_best))

    ranks = torch.arange(max_particles, device=device).unsqueeze(0)  # [1, N_p]
    ordered_mask = (ranks < k_best.unsqueeze(-1)) & (ranks < n_valid.unsqueeze(-1))

    mask = torch.zeros(bsz, max_particles, dtype=torch.bool, device=device)
    mask.scatter_(dim=-1, index=perm, src=ordered_mask)
    return mask & valid
