"""End-to-end smoke test and prototype training script for jBOT + EMD pairing."""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from jbot.data.augmentations import augment_jet_batch
from jbot.data.emd_pairing import EMDPairDataset, precompute_emd_neighbors
from jbot.data.features import (
    RobustFeatureScaler,
    compute_particle_features,
    generate_synthetic_jets,
)
from jbot.data.masking import compute_pt_aware_mask
from jbot.eval.anomaly_detection import AnomalyDetector, compute_roc_auc
from jbot.losses.jbot_loss import JBOTLoss
from jbot.models.jbot import build_jbot_b, build_jbot_s


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_smoke_experiment(
    variant: str = "jBOT-S",
    mode: str = "emd",
    epochs: int = 8,
    batch_size: int = 64,
    num_train_qcd: int = 320,
    max_particles: int = 30,
    device_name: str = "auto",
) -> dict[str, float]:
    """Train jBOT on synthetic QCD jets and evaluate anomaly detection AUC."""
    torch.manual_seed(42)
    device = select_device(device_name)

    # 1. Generate synthetic QCD pre-training, QCD reference, and test (QCD + W + top) jets.
    tr_eta, tr_phi, tr_pt, tr_valid = generate_synthetic_jets(num_train_qcd, max_particles, "qcd", seed=1)
    ref_eta, ref_phi, ref_pt, ref_valid = generate_synthetic_jets(200, max_particles, "qcd", seed=2)
    te_qcd_eta, te_qcd_phi, te_qcd_pt, te_qcd_valid = generate_synthetic_jets(150, max_particles, "qcd", seed=3)
    te_w_eta, te_w_phi, te_w_pt, te_w_valid = generate_synthetic_jets(150, max_particles, "w", seed=4)
    te_t_eta, te_t_phi, te_t_pt, te_t_valid = generate_synthetic_jets(150, max_particles, "top", seed=5)

    # Fit robust feature scaler on pre-training QCD jets.
    raw_train_feats = compute_particle_features(tr_eta, tr_phi, tr_pt, tr_valid)
    scaler = RobustFeatureScaler().fit(raw_train_feats, tr_valid)

    # 2. Build model & loss.
    if variant == "jBOT-S":
        model = build_jbot_s(num_prototypes=128).to(device)
    elif variant == "jBOT-B":
        model = build_jbot_b(num_prototypes=128).to(device)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    criterion = JBOTLoss(num_prototypes=128, teacher_temp=0.07, use_sinkhorn=True).to(device)
    optimizer = torch.optim.AdamW(model.student.parameters(), lr=5e-4, weight_decay=1e-2)

    if mode == "emd":
        nbr_idx, _ = precompute_emd_neighbors(
            tr_eta, tr_phi, tr_pt, tr_valid, num_neighbors=8, jet_radius=0.8
        )
        dataset = EMDPairDataset(tr_eta, tr_phi, tr_pt, tr_valid, nbr_idx)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    elif mode == "aug":
        loader = DataLoader(
            list(zip(tr_eta, tr_phi, tr_pt, tr_valid)),
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    total_steps = max(1, epochs * len(loader))
    step = 0

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_cls = 0.0
        epoch_part = 0.0
        epoch_koleo = 0.0
        for batch in loader:
            if mode == "emd":
                e1, p1, pt1, v1 = batch["eta_1"], batch["phi_1"], batch["pt_1"], batch["mask_1"]
                e2, p2, pt2, v2 = batch["eta_2"], batch["phi_2"], batch["pt_2"], batch["mask_2"]
            else:
                b_eta, b_phi, b_pt, b_valid = batch
                e1, p1, pt1, v1 = augment_jet_batch(b_eta, b_phi, b_pt, b_valid)
                e2, p2, pt2, v2 = augment_jet_batch(b_eta, b_phi, b_pt, b_valid)

            m1 = compute_pt_aware_mask(pt1, v1, target_pt_ratio=0.30)
            m2 = compute_pt_aware_mask(pt2, v2, target_pt_ratio=0.30)

            f1 = scaler.transform(compute_particle_features(e1, p1, pt1, v1), v1).to(device)
            f2 = scaler.transform(compute_particle_features(e2, p2, pt2, v2), v2).to(device)
            v1_d, v2_d = v1.to(device), v2.to(device)
            m1_d, m2_d = m1.to(device), m2.to(device)

            outputs = model(f1, v1_d, m1_d, f2, v2_d, m2_d)
            losses = criterion(outputs, v1_d, m1_d, v2_d, m2_d)

            optimizer.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.student.parameters(), max_norm=3.0)
            optimizer.step()

            mom = model.cosine_ema_schedule(step, total_steps, base=0.99, end=0.999)
            model.update_teacher(mom)
            step += 1
            epoch_loss += float(losses["loss"].item())
            epoch_cls += float(losses["loss_cls"].item())
            epoch_part += float(losses["loss_part"].item())
            epoch_koleo += float(losses["loss_koleo"].item())

        n_batches = len(loader)
        print(
            f"[{variant} | {mode}] Epoch {epoch + 1:02d}/{epochs:02d} "
            f"total={epoch_loss / n_batches:.4f} "
            f"(cls={epoch_cls / n_batches:.4f}, "
            f"part={epoch_part / n_batches:.4f}, "
            f"koleo={epoch_koleo / n_batches:.4f})"
        )

    # 3. Frozen-encoder zero-classifier anomaly detection.
    model.eval()
    def encode_set(eta, phi, pt, valid):
        feats = scaler.transform(compute_particle_features(eta, phi, pt, valid), valid).to(device)
        return model.encode(feats, valid.to(device), use_teacher=True)

    ref_emb = encode_set(ref_eta, ref_phi, ref_pt, ref_valid)
    qcd_emb = encode_set(te_qcd_eta, te_qcd_phi, te_qcd_pt, te_qcd_valid)
    w_emb = encode_set(te_w_eta, te_w_phi, te_w_pt, te_w_valid)
    t_emb = encode_set(te_t_eta, te_t_phi, te_t_pt, te_t_valid)

    results: dict[str, float] = {}
    for metric in ("knn", "cosine", "mahalanobis"):
        detector = AnomalyDetector(metric=metric, knn_k=5).fit(ref_emb)
        s_qcd = detector.score(qcd_emb)
        auc_w = compute_roc_auc(s_qcd, detector.score(w_emb))
        auc_t = compute_roc_auc(s_qcd, detector.score(t_emb))
        results[f"{metric}_W_auc"] = auc_w
        results[f"{metric}_top_auc"] = auc_t
        print(f"  {metric:12s} -> W AUC: {auc_w:.4f} | top AUC: {auc_t:.4f}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test jBOT + EMD similarity pairing")
    parser.add_argument("--variant", default="jBOT-S", choices=["jBOT-S", "jBOT-B"])
    parser.add_argument("--mode", default="emd", choices=["emd", "aug"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-train-qcd", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run_smoke_experiment(
        variant=args.variant,
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_train_qcd=args.num_train_qcd,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
