"""Train and evaluate jBOT (aug or EMD-paired) on the real LHC JetNet30 dataset."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from jbot.data.augmentations import augment_jet_batch
from jbot.data.emd_pairing import EMDPairDataset, precompute_emd_neighbors
from jbot.data.features import RobustFeatureScaler, compute_particle_features
from jbot.data.jetnet_dataset import JetCloudSplit, load_jetnet30_split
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


@torch.no_grad()
def encode_split(
    model: torch.nn.Module,
    split: JetCloudSplit,
    scaler: RobustFeatureScaler,
    device: torch.device,
    batch_size: int = 1024,
) -> torch.Tensor:
    """Encode a JetCloudSplit in batches using the frozen EMA teacher."""
    model.eval()
    chunks: list[torch.Tensor] = []
    n = split.eta_rel.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        raw_feats = compute_particle_features(
            split.eta_rel[start:end],
            split.phi_rel[start:end],
            split.pt[start:end],
            split.valid_mask[start:end],
            jet_eta=split.jet_eta[start:end],
        )
        feats = scaler.transform(raw_feats, split.valid_mask[start:end]).to(device)
        emb = model.encode(feats, split.valid_mask[start:end].to(device), use_teacher=True)
        chunks.append(emb.cpu())
    return torch.cat(chunks, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate jBOT on real JetNet30")
    parser.add_argument("--data-dir", default="data/jetnet")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--variant", default="jBOT-S", choices=["jBOT-S", "jBOT-B"])
    parser.add_argument("--mode", default="emd", choices=["emd", "aug"])
    parser.add_argument("--pairing-mode", default="any", choices=["any", "same_class", "same_flavor"])
    parser.add_argument("--max-train-jets", type=int, default=4000)
    parser.add_argument("--max-ref-jets", type=int, default=5000)
    parser.add_argument("--max-test-jets", type=int, default=5000)
    parser.add_argument("--emd-neighbors", type=int, default=10)
    parser.add_argument("--emd-block-size", type=int, default=500)
    parser.add_argument("--emd-cache", default="")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--num-prototypes", type=int, default=256)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    print(f"Running on device={device} | variant={args.variant} | mode={args.mode}")

    # 1. Load real JetNet30 QCD (g, q) train/valid/test and signal (w, z, t) test splits.
    qcd_train = load_jetnet30_split(
        ["g", "q"], args.data_dir, split="train", download=args.download,
        max_jets=args.max_train_jets, seed=args.seed,
    )
    qcd_ref = load_jetnet30_split(
        ["g", "q"], args.data_dir, split="valid", download=args.download,
        max_jets=args.max_ref_jets, seed=args.seed,
    )
    qcd_test = load_jetnet30_split(
        ["g", "q"], args.data_dir, split="test", download=args.download,
        max_jets=args.max_test_jets, seed=args.seed,
    )
    sig_splits = {
        sig: load_jetnet30_split(
            sig, args.data_dir, split="test", download=args.download,
            max_jets=args.max_test_jets, seed=args.seed,
        )
        for sig in ("w", "z", "t")
    }
    print(
        f"Loaded JetNet30: train_qcd={qcd_train.eta_rel.shape[0]}, "
        f"ref_qcd={qcd_ref.eta_rel.shape[0]}, test_qcd={qcd_test.eta_rel.shape[0]}, "
        f"signals={{w:{sig_splits['w'].eta_rel.shape[0]}, "
        f"z:{sig_splits['z'].eta_rel.shape[0]}, t:{sig_splits['t'].eta_rel.shape[0]}}}"
    )

    # Fit robust median/IQR scaler on real QCD pre-training jets.
    raw_train_feats = compute_particle_features(
        qcd_train.eta_rel, qcd_train.phi_rel, qcd_train.pt, qcd_train.valid_mask,
        jet_eta=qcd_train.jet_eta,
    )
    scaler = RobustFeatureScaler().fit(raw_train_feats, qcd_train.valid_mask)

    # 2. Build DataLoader for aug or EMD similarity pairing.
    if args.mode == "emd":
        cache_path = Path(args.emd_cache) if args.emd_cache else None
        if cache_path is not None and cache_path.exists():
            cached = torch.load(cache_path, weights_only=True)
            nbr_idx = cached["neighbor_indices"]
            print(f"Loaded cached EMD neighbors from {cache_path}")
        else:
            t0 = time.time()
            nbr_idx, nbr_emd = precompute_emd_neighbors(
                qcd_train.eta_rel,
                qcd_train.phi_rel,
                qcd_train.pt,
                qcd_train.valid_mask,
                num_neighbors=args.emd_neighbors,
                jet_radius=0.8,
                labels=qcd_train.jet_type,
                pairing_mode=args.pairing_mode,
                block_size=args.emd_block_size,
                seed=args.seed,
                show_progress=True,
            )
            print(
                f"Precomputed EMD neighbors in {time.time() - t0:.1f}s "
                f"(mean top-k EMD={float(nbr_emd.mean()):.4f})"
            )
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"neighbor_indices": nbr_idx, "neighbor_emds": nbr_emd}, cache_path)
        dataset = EMDPairDataset(
            qcd_train.eta_rel, qcd_train.phi_rel, qcd_train.pt, qcd_train.valid_mask,
            nbr_idx, jet_eta=qcd_train.jet_eta,
        )
    else:
        dataset = TensorDataset(
            qcd_train.eta_rel, qcd_train.phi_rel, qcd_train.pt,
            qcd_train.valid_mask, qcd_train.jet_eta,
        )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    # 3. Initialize model, loss, and AdamW + cosine LR schedule.
    if args.variant == "jBOT-S":
        model = build_jbot_s(num_prototypes=args.num_prototypes).to(device)
    else:
        model = build_jbot_b(num_prototypes=args.num_prototypes).to(device)

    criterion = JBOTLoss(
        num_prototypes=args.num_prototypes,
        student_temp=0.1,
        teacher_temp=0.07,
        koleo_weight=0.1,
        use_sinkhorn=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.student.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    total_steps = max(1, args.epochs * len(loader))
    step = 0

    for epoch in range(args.epochs):
        model.train()
        tot, cls_l, part_l, kol_l = 0.0, 0.0, 0.0, 0.0
        for batch in loader:
            if args.mode == "emd":
                e1, p1, pt1, v1, jeta1 = (
                    batch["eta_1"], batch["phi_1"], batch["pt_1"], batch["mask_1"], batch["jet_eta_1"]
                )
                e2, p2, pt2, v2, jeta2 = (
                    batch["eta_2"], batch["phi_2"], batch["pt_2"], batch["mask_2"], batch["jet_eta_2"]
                )
            else:
                b_eta, b_phi, b_pt, b_valid, b_jeta = batch
                e1, p1, pt1, v1 = augment_jet_batch(b_eta, b_phi, b_pt, b_valid)
                e2, p2, pt2, v2 = augment_jet_batch(b_eta, b_phi, b_pt, b_valid)
                jeta1, jeta2 = b_jeta, b_jeta

            m1 = compute_pt_aware_mask(pt1, v1, target_pt_ratio=0.30)
            m2 = compute_pt_aware_mask(pt2, v2, target_pt_ratio=0.30)

            f1 = scaler.transform(
                compute_particle_features(e1, p1, pt1, v1, jet_eta=jeta1), v1
            ).to(device)
            f2 = scaler.transform(
                compute_particle_features(e2, p2, pt2, v2, jet_eta=jeta2), v2
            ).to(device)
            v1_d, v2_d = v1.to(device), v2.to(device)
            m1_d, m2_d = m1.to(device), m2.to(device)

            out = model(f1, v1_d, m1_d, f2, v2_d, m2_d)
            losses = criterion(out, v1_d, m1_d, v2_d, m2_d)

            optimizer.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.student.parameters(), max_norm=3.0)
            optimizer.step()

            mom = model.cosine_ema_schedule(step, total_steps, base=0.996, end=1.0)
            model.update_teacher(mom)
            step += 1

            tot += float(losses["loss"].item())
            cls_l += float(losses["loss_cls"].item())
            part_l += float(losses["loss_part"].item())
            kol_l += float(losses["loss_koleo"].item())

        scheduler.step()
        nb = len(loader)
        print(
            f"[{args.variant} | {args.mode}] Ep {epoch + 1:02d}/{args.epochs:02d} "
            f"loss={tot / nb:.4f} (cls={cls_l / nb:.4f}, part={part_l / nb:.4f}, koleo={kol_l / nb:.4f})"
        )

    # 4. Frozen-encoder zero-classifier anomaly detection on real JetNet30 test splits.
    ref_emb = encode_split(model, qcd_ref, scaler, device)
    qcd_emb = encode_split(model, qcd_test, scaler, device)
    sig_embs = {sig: encode_split(model, sp, scaler, device) for sig, sp in sig_splits.items()}

    metrics: dict[str, dict[str, float]] = {}
    print("\n=== JetNet30 Anomaly Detection ROC AUC (Frozen Teacher) ===")
    for metric_name in ("knn", "cosine", "cosine_centroid", "mahalanobis"):
        detector = AnomalyDetector(metric=metric_name, knn_k=args.knn_k).fit(ref_emb)
        s_qcd = detector.score(qcd_emb)
        s_sigs = {sig: detector.score(emb) for sig, emb in sig_embs.items()}
        combined_sig_scores = np.concatenate([s_sigs["w"], s_sigs["z"], s_sigs["t"]])

        row = {
            "w": compute_roc_auc(s_qcd, s_sigs["w"]),
            "z": compute_roc_auc(s_qcd, s_sigs["z"]),
            "t": compute_roc_auc(s_qcd, s_sigs["t"]),
            "combined": compute_roc_auc(s_qcd, combined_sig_scores),
        }
        metrics[metric_name] = row
        print(
            f"  {metric_name:16s} | W: {row['w']:.4f} | Z: {row['z']:.4f} "
            f"| t: {row['t']:.4f} | Combined: {row['combined']:.4f}"
        )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"args": vars(args), "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
