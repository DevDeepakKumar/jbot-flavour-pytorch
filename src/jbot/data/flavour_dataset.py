"""Loader and 14-feature engineering for Zenodo 13350327 flavour-tagging ROOT files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import awkward as ak
import numpy as np
import torch
import uproot

from jbot.data.augmentations import gaussian_smear, rotate_jet
from jbot.data.features import compute_particle_features


FLAVOUR_PDG_MAP = {"light": 0, "c": 4, "b": 5}
PDG_TO_FLAVOUR = {0: "light", 4: "c", 5: "b"}

NEEDED_BRANCHES = [
    "jet_pt",
    "jet_eta",
    "jet_phi",
    "jet_flav",
    "trk_pt",
    "trk_eta",
    "trk_phi",
    "trk_d0",
    "trk_z0",
    "trk_d0err",
    "trk_z0err",
    "trk_charge",
]


@dataclass
class FlavourCloudSplit:
    """Container for charged-track flavour-tagging particle clouds."""

    eta_rel: torch.Tensor     # [N, N_p]
    phi_rel: torch.Tensor     # [N, N_p]
    pt: torch.Tensor          # [N, N_p]
    valid_mask: torch.Tensor  # [N, N_p] bool
    jet_eta: torch.Tensor     # [N]
    jet_pt: torch.Tensor      # [N]
    d0: torch.Tensor          # [N, N_p]
    z0: torch.Tensor          # [N, N_p]
    d0err: torch.Tensor       # [N, N_p]
    z0err: torch.Tensor       # [N, N_p]
    charge: torch.Tensor      # [N, N_p]
    flav: torch.Tensor        # [N] int64 PDG code (0=light, 4=c, 5=b)


def compute_flavour_features(
    eta_rel: torch.Tensor,
    phi_rel: torch.Tensor,
    pt: torch.Tensor,
    valid_mask: torch.Tensor,
    d0: torch.Tensor,
    z0: torch.Tensor,
    d0err: torch.Tensor,
    z0err: torch.Tensor,
    charge: torch.Tensor,
    jet_eta: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute the 14 per-track features (7 kinematic + 7 IP/charge).

    Features:
        0..6: [deta, dphi, log_pt, log_E, log_pt_rel, log_E_rel, dR]
        7:    asinh(d0)
        8:    asinh(z0)
        9:    asinh(d0 / d0err)
        10:   asinh(z0 / z0err)
        11:   log(d0err)
        12:   log(z0err)
        13:   charge
    """
    kin = compute_particle_features(
        eta_rel, phi_rel, pt, valid_mask, jet_eta=jet_eta
    )
    mask_f = valid_mask.to(dtype=pt.dtype)
    d0err_safe = torch.clamp(d0err, min=eps)
    z0err_safe = torch.clamp(z0err, min=eps)

    ip_feats = torch.stack(
        [
            torch.asinh(d0),
            torch.asinh(z0),
            torch.asinh(d0 / d0err_safe),
            torch.asinh(z0 / z0err_safe),
            torch.log(d0err_safe),
            torch.log(z0err_safe),
            charge,
        ],
        dim=-1,
    )
    ip_feats = ip_feats * mask_f.unsqueeze(-1)
    return torch.cat([kin, ip_feats], dim=-1)


def augment_flavour_batch(
    eta_rel: torch.Tensor,
    phi_rel: torch.Tensor,
    pt: torch.Tensor,
    valid_mask: torch.Tensor,
    d0: torch.Tensor,
    z0: torch.Tensor,
    d0err: torch.Tensor,
    z0err: torch.Tensor,
    sigma_pos: float = 0.01,
    sigma_ip_frac: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply physics-safe track augmentations (angular smear + jet rotation + IP jitter).

    Skips collinear splitting because displaced-track vertex origin cannot be
    meaningfully split into collinear daughters without truth vertex kinematics.
    """
    a_eta, a_phi, a_pt = gaussian_smear(
        eta_rel, phi_rel, pt, valid_mask, sigma_pos=sigma_pos
    )
    a_eta, a_phi = rotate_jet(a_eta, a_phi, valid_mask)
    mask_f = valid_mask.to(dtype=d0.dtype)
    if sigma_ip_frac > 0.0:
        a_d0 = (d0 + sigma_ip_frac * d0err * torch.randn_like(d0)) * mask_f
        a_z0 = (z0 + sigma_ip_frac * z0err * torch.randn_like(z0)) * mask_f
    else:
        a_d0 = d0 * mask_f
        a_z0 = z0 * mask_f
    return a_eta, a_phi, a_pt, a_d0, a_z0


def _pad_jagged(arr: ak.Array, max_particles: int, fill_value: float = 0.0) -> np.ndarray:
    padded = ak.pad_none(arr, max_particles, axis=1, clip=True)
    filled = ak.fill_none(padded, fill_value)
    return np.ascontiguousarray(ak.to_numpy(filled), dtype=np.float32)


def load_flavour_root_split(
    root_path: str | Path,
    flavour_names: Sequence[str] = ("light", "c", "b"),
    per_class: int = 4000,
    max_particles: int = 30,
    chunk_size: int = 50000,
    seed: int = 42,
) -> tuple[FlavourCloudSplit, np.ndarray]:
    """Stream balanced flavour samples from a Zenodo 13350327 ROOT file."""
    target_pdgs = [FLAVOUR_PDG_MAP[name] for name in flavour_names]
    collected: dict[int, list[dict[str, np.ndarray]]] = {p: [] for p in target_pdgs}
    counts = {p: 0 for p in target_pdgs}

    with uproot.open(str(root_path)) as f:
        tree = f["tree"]
        n_total = tree.num_entries
        for start in range(0, n_total, chunk_size):
            if all(counts[p] >= per_class for p in target_pdgs):
                break
            stop = min(start + chunk_size, n_total)
            arr = tree.arrays(NEEDED_BRANCHES, entry_start=start, entry_stop=stop)
            flav_np = arr["jet_flav"].to_numpy().astype(np.int64)
            n_trks_all = ak.num(arr["trk_pt"], axis=1).to_numpy()

            for pdg in target_pdgs:
                need = per_class - counts[pdg]
                if need <= 0:
                    continue
                idx = np.nonzero((flav_np == pdg) & (n_trks_all >= 2))[0]
                if idx.size == 0:
                    continue
                take = idx[:need]
                sub = arr[take]

                j_eta = sub["jet_eta"].to_numpy().astype(np.float32)
                j_phi = sub["jet_phi"].to_numpy().astype(np.float32)
                j_pt = sub["jet_pt"].to_numpy().astype(np.float32)

                # Track counts before padding define valid_mask.
                n_trks_arr = ak.num(sub["trk_pt"], axis=1).to_numpy()
                valid = np.arange(max_particles)[None, :] < np.minimum(n_trks_arr, max_particles)[:, None]

                t_eta = _pad_jagged(sub["trk_eta"], max_particles)
                t_phi = _pad_jagged(sub["trk_phi"], max_particles)
                t_pt = _pad_jagged(sub["trk_pt"], max_particles)
                d0 = _pad_jagged(sub["trk_d0"], max_particles)
                z0 = _pad_jagged(sub["trk_z0"], max_particles)
                d0err = _pad_jagged(sub["trk_d0err"], max_particles, fill_value=1.0)
                z0err = _pad_jagged(sub["trk_z0err"], max_particles, fill_value=1.0)
                charge = _pad_jagged(sub["trk_charge"], max_particles)

                eta_rel = (t_eta - j_eta[:, None]) * valid
                phi_rel = np.remainder((t_phi - j_phi[:, None]) + np.pi, 2.0 * np.pi) - np.pi
                phi_rel = (phi_rel * valid).astype(np.float32)

                collected[pdg].append(
                    {
                        "eta_rel": eta_rel.astype(np.float32),
                        "phi_rel": phi_rel,
                        "pt": np.clip(t_pt, 0.0, None) * valid,
                        "valid_mask": valid,
                        "jet_eta": j_eta,
                        "jet_pt": j_pt,
                        "d0": d0 * valid,
                        "z0": z0 * valid,
                        "d0err": np.where(valid, np.clip(d0err, 1e-6, None), 1.0),
                        "z0err": np.where(valid, np.clip(z0err, 1e-6, None), 1.0),
                        "charge": charge * valid,
                        "flav": np.full(len(take), pdg, dtype=np.int64),
                    }
                )
                counts[pdg] += len(take)

    for pdg, name in zip(target_pdgs, flavour_names):
        if counts[pdg] < per_class:
            raise RuntimeError(f"Only found {counts[pdg]} jets for {name} (requested {per_class}).")

    merged: dict[str, list[np.ndarray]] = {k: [] for k in collected[target_pdgs[0]][0]}
    for pdg in target_pdgs:
        for chunk in collected[pdg]:
            for k, v in chunk.items():
                merged[k].append(v)

    cat = {k: np.concatenate(v, axis=0) for k, v in merged.items()}
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(cat["flav"]))
    cat = {k: v[perm] for k, v in cat.items()}

    flav_names_out = np.array([PDG_TO_FLAVOUR[int(p)] for p in cat["flav"]])
    split = FlavourCloudSplit(
        eta_rel=torch.from_numpy(cat["eta_rel"]),
        phi_rel=torch.from_numpy(cat["phi_rel"]),
        pt=torch.from_numpy(cat["pt"]),
        valid_mask=torch.from_numpy(cat["valid_mask"]),
        jet_eta=torch.from_numpy(cat["jet_eta"]),
        jet_pt=torch.from_numpy(cat["jet_pt"]),
        d0=torch.from_numpy(cat["d0"]),
        z0=torch.from_numpy(cat["z0"]),
        d0err=torch.from_numpy(cat["d0err"]),
        z0err=torch.from_numpy(cat["z0err"]),
        charge=torch.from_numpy(cat["charge"]),
        flav=torch.from_numpy(cat["flav"]),
    )
    return split, flav_names_out
