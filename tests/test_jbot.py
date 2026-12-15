"""Unit and integration tests for jBOT PyTorch architecture and EMD pairing."""

from __future__ import annotations

from pathlib import Path
import torch

from jbot.data.augmentations import augment_jet_batch, collinear_split, rotate_jet
from jbot.data.emd_pairing import EMDPairDataset, compute_jet_emd, precompute_emd_neighbors
from jbot.data.features import RobustFeatureScaler, compute_particle_features, generate_synthetic_jets
from jbot.data.flavour_dataset import (
    augment_flavour_batch,
    compute_flavour_features,
    compute_flavour_features_v2,
    compute_lifetime_signed_ip,
)
from jbot.data.jetnet_dataset import load_jetnet30_split
from jbot.data.masking import compute_pt_aware_mask
from jbot.eval.anomaly_detection import AnomalyDetector, compute_roc_auc
from jbot.losses.jbot_loss import JBOTLoss
from jbot.models.jbot import build_jbot_b, build_jbot_s


def test_feature_shape_and_padding() -> None:
    eta, phi, pt, valid = generate_synthetic_jets(12, max_particles=30, jet_class="qcd", seed=10)
    feats = compute_particle_features(eta, phi, pt, valid)
    assert feats.shape == (12, 30, 7)
    assert torch.all(feats[~valid] == 0.0)

    scaler = RobustFeatureScaler().fit(feats, valid)
    scaled = scaler.transform(feats, valid)
    assert torch.all(scaled[~valid] == 0.0)


def test_augmentations_preserve_pt_and_rotation_invariance() -> None:
    eta, phi, pt, valid = generate_synthetic_jets(8, max_particles=30, jet_class="qcd", seed=11)
    s_eta, s_phi, s_pt, s_valid = collinear_split(eta, phi, pt, valid, split_prob=0.5)
    # Collinear splitting must conserve total jet pT exactly.
    orig_sum = (pt * valid.float()).sum(dim=-1)
    split_sum = (s_pt * s_valid.float()).sum(dim=-1)
    assert torch.allclose(orig_sum, split_sum, atol=1e-5)

    r_eta, r_phi = rotate_jet(eta, phi, valid)
    r_orig = torch.sqrt(eta.square() + phi.square()) * valid.float()
    r_rot = torch.sqrt(r_eta.square() + r_phi.square()) * valid.float()
    assert torch.allclose(r_orig, r_rot, atol=1e-5)

    a_eta, a_phi, a_pt, a_valid = augment_jet_batch(eta, phi, pt, valid)
    assert a_eta.shape == (8, 30)
    assert torch.all(a_pt[~a_valid] == 0.0)


def test_pt_aware_masking_targets_30_percent() -> None:
    eta, phi, pt, valid = generate_synthetic_jets(32, max_particles=30, jet_class="top", seed=12)
    mask = compute_pt_aware_mask(pt, valid, target_pt_ratio=0.30)
    assert torch.all(~mask[~valid])  # Never mask padded slots.
    for b in range(32):
        assert mask[b].any()
        assert (~mask[b] & valid[b]).any()
    masked_frac = (pt * mask.float()).sum(dim=-1) / (pt * valid.float()).sum(dim=-1)
    assert 0.15 <= float(masked_frac.mean().item()) <= 0.45


def test_emd_pairing_self_distance_zero_and_dataset() -> None:
    eta, phi, pt, valid = generate_synthetic_jets(10, max_particles=20, jet_class="qcd", seed=13)
    d_self = compute_jet_emd(
        eta[0].numpy(), phi[0].numpy(), pt[0].numpy(),
        eta[0].numpy(), phi[0].numpy(), pt[0].numpy(),
    )
    assert d_self < 1e-6

    nbr_idx, nbr_emd = precompute_emd_neighbors(eta, phi, pt, valid, num_neighbors=3)
    assert nbr_idx.shape == (10, 3)
    assert nbr_emd.shape == (10, 3)
    assert torch.all(nbr_emd >= 0.0)

    # Verify block_size scaling path returns valid neighbor indices and EMDs.
    blk_idx, blk_emd = precompute_emd_neighbors(eta, phi, pt, valid, num_neighbors=3, block_size=5)
    assert blk_idx.shape == (10, 3)
    assert blk_emd.shape == (10, 3)

    jet_eta = torch.linspace(-1.5, 1.5, 10)
    ds = EMDPairDataset(eta, phi, pt, valid, nbr_idx, jet_eta=jet_eta)
    sample = ds[0]
    assert set(sample.keys()) == {
        "eta_1", "phi_1", "pt_1", "mask_1", "jet_eta_1",
        "eta_2", "phi_2", "pt_2", "mask_2", "jet_eta_2",
    }


def test_transformer_permutation_equivariance_and_padding_invariance() -> None:
    model = build_jbot_s(num_prototypes=64)
    model.eval()
    eta, phi, pt, valid = generate_synthetic_jets(4, max_particles=20, jet_class="w", seed=14)
    feats = compute_particle_features(eta, phi, pt, valid)

    with torch.no_grad():
        cls1, part1 = model.student.backbone(feats, valid)
        perm = torch.randperm(20)
        cls2, part2 = model.student.backbone(feats[:, perm], valid[:, perm])

    assert torch.allclose(cls1, cls2, atol=1e-5)
    assert torch.allclose(part1[:, perm], part2, atol=1e-5)

    # Mutating padded coordinates must have zero effect on output.
    feats_mut = feats.clone()
    feats_mut[~valid] = 999.0
    with torch.no_grad():
        cls3, _ = model.student.backbone(feats_mut, valid)
    assert torch.allclose(cls1, cls3, atol=1e-5)


def test_jbot_backward_and_ema_teacher_update() -> None:
    for builder in (build_jbot_s, build_jbot_b):
        model = builder(num_prototypes=64)
        criterion = JBOTLoss(num_prototypes=64)

        eta1, phi1, pt1, v1 = generate_synthetic_jets(6, max_particles=20, jet_class="qcd", seed=15)
        eta2, phi2, pt2, v2 = generate_synthetic_jets(6, max_particles=20, jet_class="qcd", seed=16)
        f1 = compute_particle_features(eta1, phi1, pt1, v1)
        f2 = compute_particle_features(eta2, phi2, pt2, v2)
        m1 = compute_pt_aware_mask(pt1, v1, 0.30)
        m2 = compute_pt_aware_mask(pt2, v2, 0.30)

        out = model(f1, v1, m1, f2, v2, m2)
        losses = criterion(out, v1, m1, v2, m2)
        assert torch.isfinite(losses["loss"])
        assert torch.isfinite(losses["teacher_cls_entropy"])
        assert float(losses["teacher_cls_center_norm"].item()) >= 0.0
        losses["loss"].backward()

        # Also verify Sinkhorn-Knopp teacher normalization path.
        sinkhorn_crit = JBOTLoss(num_prototypes=64, use_sinkhorn=True)
        sinkhorn_losses = sinkhorn_crit(out, v1, m1, v2, m2)
        assert torch.isfinite(sinkhorn_losses["loss"])

        # Verify gradients flow to student and NOT to teacher.
        assert any(p.grad is not None for p in model.student.parameters())
        assert all(p.grad is None for p in model.teacher.parameters())

        before = model.teacher.backbone.cls_token.clone()
        with torch.no_grad():
            model.student.backbone.cls_token.add_(1.0)
        model.update_teacher(momentum=0.9)
        after = model.teacher.backbone.cls_token
        assert not torch.allclose(before, after)


def test_anomaly_detectors_separate_clusters() -> None:
    torch.manual_seed(0)
    ref = torch.randn(100, 32) - 1.5
    test_qcd = torch.randn(40, 32) - 1.5
    test_sig = torch.randn(40, 32) + 2.0

    for metric in ("knn", "cosine", "cosine_centroid", "mahalanobis"):
        det = AnomalyDetector(metric=metric, knn_k=5, normalize_embeddings=True).fit(ref)
        auc = compute_roc_auc(det.score(test_qcd), det.score(test_sig))
        assert auc > 0.90


def test_flavour_14_features_and_augmentations() -> None:
    eta, phi, pt, valid = generate_synthetic_jets(8, max_particles=20, jet_class="qcd", seed=21)
    d0 = torch.randn(8, 20) * valid.float()
    z0 = torch.randn(8, 20) * valid.float()
    d0err = torch.where(valid, torch.full((8, 20), 0.05), torch.ones((8, 20)))
    z0err = torch.where(valid, torch.full((8, 20), 0.10), torch.ones((8, 20)))
    chg = torch.where(valid, torch.ones((8, 20)), torch.zeros((8, 20)))

    feats = compute_flavour_features(eta, phi, pt, valid, d0, z0, d0err, z0err, chg)
    assert feats.shape == (8, 20, 14)
    assert torch.isfinite(feats).all()
    assert torch.all(feats[~valid] == 0.0)

    a_eta, a_phi, a_pt, a_d0, a_z0 = augment_flavour_batch(eta, phi, pt, valid, d0, z0, d0err, z0err)
    assert a_eta.shape == (8, 20)
    assert torch.all(a_d0[~valid] == 0.0)
    assert torch.all(a_z0[~valid] == 0.0)

    model = build_jbot_b(in_features=14, num_prototypes=64)
    m1 = compute_pt_aware_mask(a_pt, valid, 0.30)
    out = model(feats, valid, m1, feats, valid, m1)
    assert out["student_1"]["cls_emb"].shape == (8, 64)

    d0_s, z0_s = compute_lifetime_signed_ip(eta, phi, d0, z0)
    assert torch.allclose(d0_s.abs(), d0.abs())
    assert torch.allclose(z0_s.abs(), z0.abs())
    jet_pt = torch.full((8,), 60.0)
    feats18 = compute_flavour_features_v2(
        eta, phi, pt, valid, d0_s, z0_s, d0err, z0err, chg, jet_pt, d0err, d0err, d0err
    )
    assert feats18.shape == (8, 20, 18)
    assert torch.isfinite(feats18).all()
    assert torch.all(feats18[~valid] == 0.0)


def test_real_jetnet30_loader_if_present() -> None:
    data_dir = Path("/Users/deepak/axis_college/JBOT_test/data/jetnet")
    if not (data_dir / "g.hdf5").exists():
        return
    sp = load_jetnet30_split(["g", "q"], data_dir=data_dir, split="test", max_jets=32)
    assert sp.eta_rel.shape == (32, 30)
    assert sp.pt.shape == (32, 30)
    assert sp.valid_mask.any()
    feats = compute_particle_features(
        sp.eta_rel, sp.phi_rel, sp.pt, sp.valid_mask, jet_eta=sp.jet_eta
    )
    assert feats.shape == (32, 30, 7)
    assert torch.isfinite(feats).all()
    assert torch.all(feats[~sp.valid_mask] == 0.0)


if __name__ == "__main__":
    test_feature_shape_and_padding()
    test_augmentations_preserve_pt_and_rotation_invariance()
    test_pt_aware_masking_targets_30_percent()
    test_emd_pairing_self_distance_zero_and_dataset()
    test_transformer_permutation_equivariance_and_padding_invariance()
    test_jbot_backward_and_ema_teacher_update()
    test_anomaly_detectors_separate_clusters()
    test_flavour_14_features_and_augmentations()
    test_real_jetnet30_loader_if_present()
    print("ALL TESTS PASSED")
