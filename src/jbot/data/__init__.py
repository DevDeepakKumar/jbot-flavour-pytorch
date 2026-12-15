"""Data utilities for jet kinematics, augmentations, masking, and EMD pairing."""

from jbot.data.features import (
    RobustFeatureScaler,
    compute_particle_features,
    generate_synthetic_jets,
)
from jbot.data.augmentations import (
    collinear_split,
    gaussian_smear,
    rotate_jet,
    augment_jet_batch,
)
from jbot.data.masking import compute_pt_aware_mask
from jbot.data.emd_pairing import EMDPairDataset, compute_jet_emd, precompute_emd_neighbors
from jbot.data.flavour_dataset import (
    FlavourCloudSplit,
    augment_flavour_batch,
    compute_flavour_features,
    compute_flavour_features_v2,
    compute_lifetime_signed_ip,
    load_flavour_root_split,
)
from jbot.data.jetnet_dataset import JetCloudSplit, load_jetnet30_split

__all__ = [
    "RobustFeatureScaler",
    "compute_particle_features",
    "generate_synthetic_jets",
    "collinear_split",
    "gaussian_smear",
    "rotate_jet",
    "augment_jet_batch",
    "compute_pt_aware_mask",
    "EMDPairDataset",
    "compute_jet_emd",
    "precompute_emd_neighbors",
    "JetCloudSplit",
    "load_jetnet30_split",
    "FlavourCloudSplit",
    "augment_flavour_batch",
    "compute_flavour_features",
    "compute_flavour_features_v2",
    "compute_lifetime_signed_ip",
    "load_flavour_root_split",
]
