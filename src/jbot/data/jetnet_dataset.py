"""Real LHC JetNet30 dataset loader and feature preparation for jBOT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch


JETNET_TYPES = ["g", "q", "t", "w", "z"]


@dataclass
class JetCloudSplit:
    """Container for a JetNet particle-cloud split."""

    eta_rel: torch.Tensor     # [N, N_p]
    phi_rel: torch.Tensor     # [N, N_p]
    pt: torch.Tensor          # [N, N_p] physical constituent pT (pt_rel * jet_pt)
    valid_mask: torch.Tensor  # [N, N_p] bool
    jet_eta: torch.Tensor     # [N]
    jet_pt: torch.Tensor      # [N]
    jet_type: torch.Tensor    # [N] long class index


def _read_local_jetnet_hdf5(
    jet_types: Sequence[str],
    data_dir: Path,
    max_particles: int,
    split: str,
    split_fraction: Sequence[float],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Read cached JetNet HDF5 files directly without hitting Zenodo over HTTP."""
    from jetnet.datasets import JetNet
    from jetnet.datasets.utils import getSplitting

    use_150 = max_particles > 30
    p_list, j_list = [], []
    for jt in jet_types:
        dname = f"{jt}{'150' if use_150 else ''}"
        hdf5_path = data_dir / f"{dname}.hdf5"
        with h5py.File(hdf5_path, "r") as f:
            pf = np.array(f["particle_features"])[:, :max_particles]
            jf = np.array(f["jet_features"])
        class_idx = JETNET_TYPES.index(jt)
        jf = np.concatenate(
            (
                np.full([len(jf), 1], class_idx, dtype=jf.dtype),
                jf[:, :3],
                np.minimum(jf[:, 3:], max_particles),
            ),
            axis=1,
        )
        p_list.append(pf)
        j_list.append(jf)

    p_np = np.concatenate(p_list, axis=0)
    j_np = np.concatenate(j_list, axis=0)

    length = len(p_np)
    lcut, rcut = getSplitting(length, split, JetNet.SPLITS, list(split_fraction))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(length)
    return p_np[perm][lcut:rcut], j_np[perm][lcut:rcut]


def load_jetnet30_split(
    jet_types: str | Sequence[str],
    data_dir: str | Path,
    split: str = "train",
    max_particles: int = 30,
    split_fraction: Sequence[float] = (0.7, 0.15, 0.15),
    download: bool = False,
    max_jets: int | None = None,
    seed: int = 42,
) -> JetCloudSplit:
    """Load real LHC JetNet30 data into PyTorch tensors.

    Reads local `<type>.hdf5` files directly when present (avoiding Zenodo API
    rate limits), falling back to `JetNet.getData(..., download=True)` if missing.
    """
    types_list = JETNET_TYPES if jet_types == "all" else (
        [jet_types] if isinstance(jet_types, str) else sorted(set(jet_types), key=JETNET_TYPES.index)
    )
    data_path = Path(data_dir)
    use_150 = max_particles > 30
    all_cached = all((data_path / f"{jt}{'150' if use_150 else ''}.hdf5").is_file() for jt in types_list)

    if all_cached:
        p_np, j_np = _read_local_jetnet_hdf5(
            types_list, data_path, max_particles, split, split_fraction, seed
        )
    else:
        from jetnet.datasets import JetNet

        p_np, j_np = JetNet.getData(
            jet_type=types_list,
            data_dir=str(data_path),
            particle_features=["etarel", "phirel", "ptrel", "mask"],
            jet_features=["type", "pt", "eta", "mass", "num_particles"],
            num_particles=max_particles,
            split=split,
            split_fraction=list(split_fraction),
            seed=seed,
            download=download,
        )

    if p_np is None or j_np is None:
        raise RuntimeError(f"Failed to load JetNet data for jet_types={jet_types}, split={split}.")

    n_total = p_np.shape[0]
    if max_jets is not None and max_jets < n_total:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_total, size=max_jets, replace=False)
        idx.sort()
        p_np = p_np[idx]
        j_np = j_np[idx]

    eta_rel = torch.from_numpy(np.ascontiguousarray(p_np[:, :, 0], dtype=np.float32))
    phi_rel = torch.from_numpy(np.ascontiguousarray(p_np[:, :, 1], dtype=np.float32))
    pt_rel = torch.from_numpy(np.ascontiguousarray(p_np[:, :, 2], dtype=np.float32))
    valid_mask = torch.from_numpy(np.ascontiguousarray(p_np[:, :, 3] > 0.5))

    jet_type = torch.from_numpy(np.ascontiguousarray(j_np[:, 0], dtype=np.int64))
    jet_pt = torch.from_numpy(np.ascontiguousarray(j_np[:, 1], dtype=np.float32))
    jet_eta = torch.from_numpy(np.ascontiguousarray(j_np[:, 2], dtype=np.float32))

    # Convert fractional pt_rel to physical GeV pT and zero out padded entries.
    pt = torch.clamp(pt_rel, min=0.0) * jet_pt.unsqueeze(-1) * valid_mask.to(dtype=torch.float32)
    eta_rel = eta_rel * valid_mask.to(dtype=torch.float32)
    phi_rel = phi_rel * valid_mask.to(dtype=torch.float32)

    return JetCloudSplit(
        eta_rel=eta_rel,
        phi_rel=phi_rel,
        pt=pt,
        valid_mask=valid_mask,
        jet_eta=jet_eta,
        jet_pt=jet_pt,
        jet_type=jet_type,
    )
