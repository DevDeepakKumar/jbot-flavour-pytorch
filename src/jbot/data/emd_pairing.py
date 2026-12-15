"""Energy Mover's Distance (EMD) calculation and similarity pairing (arXiv:2609.17738)."""

from __future__ import annotations

import math
from typing import Literal, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, linprog
from torch.utils.data import Dataset

try:
    import ot  # Python Optimal Transport (optional fast Cython backend)
    _HAS_POT = True
except ImportError:
    _HAS_POT = False


def _pairwise_angular_cost(
    eta_a: np.ndarray,
    phi_a: np.ndarray,
    eta_b: np.ndarray,
    phi_b: np.ndarray,
    jet_radius: float = 0.8,
) -> np.ndarray:
    """Compute pairwise DeltaR / R cost matrix between constituents of two jets."""
    d_eta = eta_a[:, None] - eta_b[None, :]
    d_phi = np.remainder((phi_a[:, None] - phi_b[None, :]) + math.pi, 2.0 * math.pi) - math.pi
    return np.sqrt(d_eta * d_eta + d_phi * d_phi) / jet_radius


def compute_jet_emd(
    eta_a: np.ndarray,
    phi_a: np.ndarray,
    pt_a: np.ndarray,
    eta_b: np.ndarray,
    phi_b: np.ndarray,
    pt_b: np.ndarray,
    jet_radius: float = 0.8,
) -> float:
    """Compute balanced Energy Mover's Distance between two jets with normalized pT.

    Uses POT (`ot.emd2`) if installed, otherwise solves the exact transportation
    linear program via `scipy.optimize.linprog` (HiGHS).
    """
    wa = np.asarray(pt_a, dtype=np.float64)
    wb = np.asarray(pt_b, dtype=np.float64)
    va = wa > 0.0
    vb = wb > 0.0
    if not np.any(va) or not np.any(vb):
        return 0.0

    wa = wa[va] / wa[va].sum()
    wb = wb[vb] / wb[vb].sum()
    cost = _pairwise_angular_cost(eta_a[va], phi_a[va], eta_b[vb], phi_b[vb], jet_radius=jet_radius)

    if _HAS_POT:
        return float(ot.emd2(wa, wb, cost))

    na, nb = len(wa), len(wb)
    if na == 1 and nb == 1:
        return float(cost[0, 0])

    # Exact balanced optimal transport LP: min <C, P> s.t. P 1 = wa, P^T 1 = wb, P >= 0
    row_idx = np.repeat(np.arange(na), nb)
    col_idx = np.tile(np.arange(nb), na)
    n_vars = na * nb

    # Build sparse equality constraints A_eq @ p = b_eq (dropping redundant last constraint).
    from scipy.sparse import coo_matrix

    rows = np.concatenate([row_idx, na + col_idx])
    cols = np.concatenate([np.arange(n_vars), np.arange(n_vars)])
    vals = np.ones(2 * n_vars, dtype=np.float64)
    a_eq = coo_matrix((vals, (rows, cols)), shape=(na + nb, n_vars)).tocsc()[:-1]
    b_eq = np.concatenate([wa, wb])[:-1]

    res = linprog(cost.ravel(), A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        # Fallback upper-bound heuristic if LP solver encounters numerical edge cases.
        r_idx, c_idx = linear_sum_assignment(cost)
        return float(cost[r_idx, c_idx].mean())
    return float(res.fun)


def _prepare_jet_clouds(
    eta_rel: torch.Tensor,
    phi_rel: torch.Tensor,
    pt: torch.Tensor,
    valid_mask: torch.Tensor,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Pre-extract valid (eta, phi, normalized_pt) tuples once for fast EMD pairing."""
    eta_np = eta_rel.detach().cpu().numpy()
    phi_np = phi_rel.detach().cpu().numpy()
    pt_np = (pt * valid_mask.to(dtype=pt.dtype)).detach().cpu().numpy()
    clouds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(eta_np.shape[0]):
        w = np.asarray(pt_np[i], dtype=np.float64)
        mask = w > 0.0
        if np.any(mask):
            w_valid = w[mask]
            w_valid = np.ascontiguousarray(w_valid / w_valid.sum(), dtype=np.float64)
            clouds.append(
                (
                    np.ascontiguousarray(eta_np[i, mask], dtype=np.float64),
                    np.ascontiguousarray(phi_np[i, mask], dtype=np.float64),
                    w_valid,
                )
            )
        else:
            clouds.append((np.zeros(1), np.zeros(1), np.ones(1)))
    return clouds


def _compute_emd_prepared(
    cloud_a: tuple[np.ndarray, np.ndarray, np.ndarray],
    cloud_b: tuple[np.ndarray, np.ndarray, np.ndarray],
    jet_radius: float = 0.8,
) -> float:
    eta_a, phi_a, wa = cloud_a
    eta_b, phi_b, wb = cloud_b
    cost = _pairwise_angular_cost(eta_a, phi_a, eta_b, phi_b, jet_radius=jet_radius)
    if _HAS_POT:
        return float(ot.emd2(wa, wb, cost))
    return compute_jet_emd(eta_a, phi_a, wa, eta_b, phi_b, wb, jet_radius=jet_radius)


def precompute_emd_neighbors(
    eta_rel: torch.Tensor,
    phi_rel: torch.Tensor,
    pt: torch.Tensor,
    valid_mask: torch.Tensor,
    num_neighbors: int = 10,
    jet_radius: float = 0.8,
    labels: torch.Tensor | None = None,
    pairing_mode: Literal["any", "same_class", "same_flavor"] = "any",
    block_size: int | None = None,
    seed: int = 42,
    show_progress: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute top-M smallest-EMD neighbors for each jet in a pool.

    Supports the three controlled pairing modes studied in Table 1 of arXiv:2609.17738:
      - 'any': unconstrained pairing across any jet in the pool
      - 'same_class': pair only with jets sharing the exact class label
      - 'same_flavor': alias for flavor-matched pairing when flavor labels are provided

    When `block_size` is provided and smaller than N, jets are partitioned into
    random blocks of size `block_size` so EMD pairing scales as O(N * block_size).

    Returns:
        neighbor_indices: LongTensor [N, num_neighbors]
        neighbor_emds: FloatTensor [N, num_neighbors]
    """
    n_jets = eta_rel.shape[0]
    if n_jets < 2:
        raise ValueError("Need at least 2 jets to construct EMD similarity pairs.")
    k = min(num_neighbors, n_jets - 1)

    clouds = _prepare_jet_clouds(eta_rel, phi_rel, pt, valid_mask)
    lbl_np = labels.detach().cpu().numpy() if labels is not None else None

    if block_size is None or block_size >= n_jets:
        blocks = [np.arange(n_jets, dtype=np.int64)]
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_jets)
        blocks = [perm[s : s + block_size] for s in range(0, n_jets, block_size)]
        if len(blocks) > 1 and len(blocks[-1]) < k + 1:
            blocks[-2] = np.concatenate([blocks[-2], blocks[-1]])
            blocks.pop()

    neighbor_indices = np.zeros((n_jets, k), dtype=np.int64)
    neighbor_emds = np.zeros((n_jets, k), dtype=np.float32)

    iterator = blocks
    if show_progress:
        from tqdm import tqdm

        iterator = tqdm(blocks, desc="EMD pairing blocks", unit="block")

    for blk in iterator:
        m = len(blk)
        k_blk = min(k, m - 1)
        dists = np.full((m, m), np.inf, dtype=np.float32)
        for ii in range(m):
            gi = int(blk[ii])
            for jj in range(ii + 1, m):
                gj = int(blk[jj])
                if pairing_mode in ("same_class", "same_flavor") and lbl_np is not None:
                    if lbl_np[gi] != lbl_np[gj]:
                        continue
                d = _compute_emd_prepared(clouds[gi], clouds[gj], jet_radius=jet_radius)
                dists[ii, jj] = d
                dists[jj, ii] = d

        for ii in range(m):
            gi = int(blk[ii])
            order = np.argsort(dists[ii])[:k_blk]
            valid_order = [int(blk[idx]) for idx in order if np.isfinite(dists[ii, idx])]
            valid_emds = [float(dists[ii, idx]) for idx in order if np.isfinite(dists[ii, idx])]
            if not valid_order:
                fallback = [int(blk[jj]) for jj in range(m) if jj != ii][:k_blk]
                valid_order = fallback
                valid_emds = [0.0] * len(fallback)
            while len(valid_order) < k:
                pos = len(valid_order) % len(valid_order)
                valid_order.append(valid_order[pos])
                valid_emds.append(valid_emds[pos])
            neighbor_indices[gi] = valid_order[:k]
            neighbor_emds[gi] = valid_emds[:k]

    return torch.from_numpy(neighbor_indices), torch.from_numpy(neighbor_emds)


class EMDPairDataset(Dataset):
    """Dataset returning augmentation-free EMD-paired jet views (x_anchor, x_pair)."""

    def __init__(
        self,
        eta_rel: torch.Tensor,
        phi_rel: torch.Tensor,
        pt: torch.Tensor,
        valid_mask: torch.Tensor,
        neighbor_indices: torch.Tensor,
        jet_eta: torch.Tensor | None = None,
    ) -> None:
        self.eta_rel = eta_rel
        self.phi_rel = phi_rel
        self.pt = pt
        self.valid_mask = valid_mask
        self.neighbor_indices = neighbor_indices
        self.jet_eta = jet_eta

    def __len__(self) -> int:
        return self.eta_rel.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        nbr_pool = self.neighbor_indices[idx]
        choice = int(torch.randint(0, nbr_pool.numel(), (1,)).item())
        pair_idx = int(nbr_pool[choice].item())
        sample = {
            "eta_1": self.eta_rel[idx],
            "phi_1": self.phi_rel[idx],
            "pt_1": self.pt[idx],
            "mask_1": self.valid_mask[idx],
            "eta_2": self.eta_rel[pair_idx],
            "phi_2": self.phi_rel[pair_idx],
            "pt_2": self.pt[pair_idx],
            "mask_2": self.valid_mask[pair_idx],
        }
        if self.jet_eta is not None:
            sample["jet_eta_1"] = self.jet_eta[idx]
            sample["jet_eta_2"] = self.jet_eta[pair_idx]
        return sample
