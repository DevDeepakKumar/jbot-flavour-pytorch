"""Particle-cloud kinematic feature extraction and synthetic jet generator."""

from __future__ import annotations

import math
from typing import Tuple

import torch


def wrap_delta_phi(dphi: torch.Tensor) -> torch.Tensor:
    """Wrap azimuthal angle differences into [-pi, pi]."""
    return torch.remainder(dphi + math.pi, 2.0 * math.pi) - math.pi


def compute_particle_features(
    eta_rel: torch.Tensor,
    phi_rel: torch.Tensor,
    pt: torch.Tensor,
    valid_mask: torch.Tensor,
    energy: torch.Tensor | None = None,
    jet_eta: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute the 7 standard ParT/jBOT constituent kinematic features.

    Features per particle:
        0: delta_eta
        1: delta_phi (wrapped to [-pi, pi])
        2: log(p_T)
        3: log(E)
        4: log(p_T / p_T_jet)
        5: log(E / E_jet)
        6: delta_R = sqrt(delta_eta^2 + delta_phi^2)

    Args:
        eta_rel: Relative pseudorapidity [..., N_p].
        phi_rel: Relative azimuthal angle [..., N_p].
        pt: Constituent transverse momentum (or relative p_T) [..., N_p].
        valid_mask: Boolean mask where True marks real particles [..., N_p].
        energy: Optional constituent energy [..., N_p]. If omitted, approximated
            under the massless limit using eta_abs = eta_rel + jet_eta (or eta_rel).
        jet_eta: Optional jet pseudorapidity [...] or [..., 1] for exact E = pT*cosh(eta).
        eps: Numerical floor for logarithms and denominators.

    Returns:
        Tensor of shape [..., N_p, 7] with padded positions zeroed out.
    """
    dphi = wrap_delta_phi(phi_rel)
    mask_f = valid_mask.to(dtype=pt.dtype)
    pt_safe = torch.clamp(pt, min=eps) * mask_f

    if energy is None:
        if jet_eta is not None:
            j_eta = jet_eta.unsqueeze(-1) if jet_eta.ndim < eta_rel.ndim else jet_eta
            eta_abs = eta_rel + j_eta
        else:
            eta_abs = eta_rel
        energy_safe = pt_safe * torch.cosh(torch.clamp(eta_abs, -5.0, 5.0)) * mask_f
    else:
        energy_safe = torch.clamp(energy, min=eps) * mask_f

    pt_jet = torch.clamp(pt_safe.sum(dim=-1, keepdim=True), min=eps)
    e_jet = torch.clamp(energy_safe.sum(dim=-1, keepdim=True), min=eps)

    log_pt = torch.log(torch.clamp(pt_safe, min=eps))
    log_e = torch.log(torch.clamp(energy_safe, min=eps))
    log_pt_rel = torch.log(torch.clamp(pt_safe / pt_jet, min=eps))
    log_e_rel = torch.log(torch.clamp(energy_safe / e_jet, min=eps))
    delta_r = torch.sqrt(eta_rel.square() + dphi.square() + eps)

    feats = torch.stack(
        [eta_rel, dphi, log_pt, log_e, log_pt_rel, log_e_rel, delta_r],
        dim=-1,
    )
    return feats * mask_f.unsqueeze(-1)


class RobustFeatureScaler:
    """Median / IQR robust feature scaler computed over valid jet constituents."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.median: torch.Tensor | None = None
        self.iqr: torch.Tensor | None = None

    def fit(self, features: torch.Tensor, valid_mask: torch.Tensor) -> "RobustFeatureScaler":
        """Fit per-feature median and IQR on valid (unpadded) particles."""
        flat = features[valid_mask]
        self.median = torch.median(flat, dim=0).values
        q75 = torch.quantile(flat, 0.75, dim=0)
        q25 = torch.quantile(flat, 0.25, dim=0)
        self.iqr = torch.clamp(q75 - q25, min=self.eps)
        return self

    def transform(self, features: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Standardize valid particles and keep padded positions exactly zero."""
        if self.median is None or self.iqr is None:
            raise RuntimeError("RobustFeatureScaler must be fitted before transform().")
        med = self.median.to(device=features.device, dtype=features.dtype)
        iqr = self.iqr.to(device=features.device, dtype=features.dtype)
        scaled = (features - med) / iqr
        return scaled * valid_mask.unsqueeze(-1).to(dtype=features.dtype)


def generate_synthetic_jets(
    num_jets: int,
    max_particles: int = 30,
    jet_class: str = "qcd",
    jet_radius: float = 0.8,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate synthetic particle-cloud jets for testing and prototyping.

    Produces structurally distinct radiation topologies:
      - 'qcd': 1-prong soft collinear shower (quark/gluon background)
      - 'w'  : 2-prong boosted decay (two separated subjets)
      - 'top': 3-prong boosted decay (three separated subjets)

    Returns:
        eta_rel: [num_jets, max_particles]
        phi_rel: [num_jets, max_particles]
        pt_rel:  [num_jets, max_particles] normalized per jet
        valid_mask: Boolean [num_jets, max_particles]
    """
    gen = torch.Generator().manual_seed(seed)
    eta = torch.zeros(num_jets, max_particles)
    phi = torch.zeros(num_jets, max_particles)
    pt = torch.zeros(num_jets, max_particles)
    valid = torch.zeros(num_jets, max_particles, dtype=torch.bool)

    prong_map = {"qcd": 1, "w": 2, "z": 2, "top": 3}
    if jet_class not in prong_map:
        raise ValueError(f"Unsupported jet_class={jet_class!r}. Expected one of {list(prong_map)}.")
    n_prongs = prong_map[jet_class]

    for idx in range(num_jets):
        mult_low = max(6, max_particles // 3)
        mult_high = max_particles + 1
        n_part = int(torch.randint(mult_low, mult_high, (1,), generator=gen).item())
        valid[idx, :n_part] = True

        # Place prong centers inside jet cone.
        if n_prongs == 1:
            centers_eta = torch.zeros(1)
            centers_phi = torch.zeros(1)
            spread = 0.22
        else:
            base_angle = float(torch.rand(1, generator=gen).item()) * 2.0 * math.pi
            sep = 0.28 if n_prongs == 2 else 0.32
            angles = base_angle + torch.arange(n_prongs, dtype=torch.float32) * (2.0 * math.pi / n_prongs)
            centers_eta = sep * torch.cos(angles)
            centers_phi = sep * torch.sin(angles)
            spread = 0.08

        prong_ids = torch.randint(0, n_prongs, (n_part,), generator=gen)
        part_eta = centers_eta[prong_ids] + spread * torch.randn(n_part, generator=gen)
        part_phi = centers_phi[prong_ids] + spread * torch.randn(n_part, generator=gen)

        # Clip softly inside jet radius.
        r = torch.sqrt(part_eta.square() + part_phi.square() + 1e-8)
        clip_scale = torch.clamp(jet_radius / r, max=1.0)
        part_eta = part_eta * clip_scale
        part_phi = wrap_delta_phi(part_phi * clip_scale)

        # Power-law / exponential pT spectrum.
        raw_pt = torch.distributions.Exponential(rate=torch.tensor(3.0)).sample((n_part,)) + 0.02
        # Hard core particles carry larger fraction in QCD vs multi-prong jets.
        if n_prongs == 1:
            raw_pt = raw_pt * torch.exp(-2.0 * r[:n_part] if r.shape[0] == n_part else torch.zeros(n_part))
        raw_pt = raw_pt / raw_pt.sum()

        # Sort descending in pT (standard LHC ordering; model remains permutation-equivariant).
        order = torch.argsort(raw_pt, descending=True)
        eta[idx, :n_part] = part_eta[order]
        phi[idx, :n_part] = part_phi[order]
        pt[idx, :n_part] = raw_pt[order]

    return eta, phi, pt, valid
