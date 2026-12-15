"""Reproduce Figure 4 (arXiv:2601.11719): 6-panel learning curves vs epoch.

Upper row: Total loss, L_[CLS], L_Part
Lower row: L_KoLeo, Teacher [CLS] entropy, Teacher centering norm ||c||_2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from jbot.data.augmentations import augment_jet_batch
from jbot.data.features import RobustFeatureScaler, compute_particle_features
from jbot.data.flavour_dataset import (
    augment_flavour_batch,
    compute_flavour_features,
    load_flavour_root_split,
)
from jbot.data.jetnet_dataset import JetCloudSplit, load_jetnet30_split
from jbot.data.masking import compute_pt_aware_mask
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


def teacher_temp_schedule(
    epoch: int, warmup_epochs: int, start_temp: float, final_temp: float
) -> float:
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return final_temp
    return start_temp + (final_temp - start_temp) * (epoch / warmup_epochs)


def plot_figure_4(history: dict[str, list[float]], out_path: Path, title: str) -> None:
    epochs = np.arange(1, len(history["loss"]) + 1)
    panels = [
        ("loss", "Total Loss", "#1f77b4"),
        ("loss_cls", r"$\mathcal{L}_{\mathrm{[CLS]}}$", "#d62728"),
        ("loss_part", r"$\mathcal{L}_{\mathrm{Part}}$", "#2ca02c"),
        ("loss_koleo", r"$\mathcal{L}_{\mathrm{KoLeo}}$", "#9467bd"),
        ("teacher_cls_entropy", "Teacher [CLS] Entropy", "#ff7f0e"),
        ("teacher_cls_center_norm", "Teacher Centering Norm", "#8c564b"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2))
    for ax, (key, ylabel, color) in zip(axes.ravel(), panels):
        ax.plot(epochs, history[key], color=color, linewidth=2.0, marker="o", markersize=3.5)
        ax.set_title(ylabel, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Figure 4 learning curves to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 4 jBOT-B learning curves")
    parser.add_argument("--dataset", default="flavour", choices=["flavour", "jetnet30"])
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--variant", default="jBOT-B", choices=["jBOT-S", "jBOT-B"])
    parser.add_argument("--per-class", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--num-prototypes", type=int, default=256)
    parser.add_argument("--teacher-temp-start", type=float, default=0.04)
    parser.add_argument("--teacher-temp-end", type=float, default=0.07)
    parser.add_argument("--temp-warmup-epochs", type=int, default=5)
    parser.add_argument("--use-sinkhorn", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-png", default="results/flavour_figure4_learning_curves.png")
    parser.add_argument("--output-json", default="results/flavour_figure4_history.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    t0 = time.time()

    if args.dataset == "flavour":
        data_dir = Path(args.data_dir or "data/flavour")
        sp, _ = load_flavour_root_split(
            data_dir / "train_small.root", ("light", "c", "b"), per_class=args.per_class, seed=args.seed
        )
        raw = compute_flavour_features(
            sp.eta_rel, sp.phi_rel, sp.pt, sp.valid_mask,
            sp.d0, sp.z0, sp.d0err, sp.z0err, sp.charge, jet_eta=sp.jet_eta,
        )
        scaler = RobustFeatureScaler().fit(raw, sp.valid_mask)
        in_features = 14
        ds = TensorDataset(
            sp.eta_rel, sp.phi_rel, sp.pt, sp.valid_mask, sp.jet_eta,
            sp.d0, sp.z0, sp.d0err, sp.z0err, sp.charge,
        )
        title = f"Learning Curves for {args.variant} on Flavour Jets (light, c, b; 14-feat, AUG)"
    else:
        data_dir = Path(args.data_dir or "data/jetnet")
        splits = [
            load_jetnet30_split(jt, data_dir, split="train", max_jets=args.per_class, seed=args.seed)
            for jt in ("g", "q", "w", "z", "t")
        ]
        sp = JetCloudSplit(
            eta_rel=torch.cat([s.eta_rel for s in splits], dim=0),
            phi_rel=torch.cat([s.phi_rel for s in splits], dim=0),
            pt=torch.cat([s.pt for s in splits], dim=0),
            valid_mask=torch.cat([s.valid_mask for s in splits], dim=0),
            jet_eta=torch.cat([s.jet_eta for s in splits], dim=0),
            jet_pt=torch.cat([s.jet_pt for s in splits], dim=0),
            jet_type=torch.cat([s.jet_type for s in splits], dim=0),
        )
        raw = compute_particle_features(sp.eta_rel, sp.phi_rel, sp.pt, sp.valid_mask, jet_eta=sp.jet_eta)
        scaler = RobustFeatureScaler().fit(raw, sp.valid_mask)
        in_features = 7
        ds = TensorDataset(sp.eta_rel, sp.phi_rel, sp.pt, sp.valid_mask, sp.jet_eta)
        title = f"Learning Curves for {args.variant} on 5-Class JetNet30 (g, q, w, z, t; AUG)"

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    model = (build_jbot_s if args.variant == "jBOT-S" else build_jbot_b)(
        in_features=in_features, num_prototypes=args.num_prototypes
    ).to(device)
    criterion = JBOTLoss(
        num_prototypes=args.num_prototypes,
        student_temp=0.1,
        teacher_temp=args.teacher_temp_start,
        center_momentum=0.9,
        koleo_weight=0.1,
        use_sinkhorn=args.use_sinkhorn,
    ).to(device)
    optimizer = torch.optim.AdamW(model.student.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    keys = [
        "loss",
        "loss_cls",
        "loss_part",
        "loss_koleo",
        "teacher_cls_entropy",
        "teacher_cls_center_norm",
    ]
    history: dict[str, list[float]] = {k: [] for k in keys}
    total_steps = max(1, args.epochs * len(loader))
    step = 0

    print(f"Running {args.variant} Figure 4 on dataset={args.dataset} | device={device} | sinkhorn={args.use_sinkhorn}")
    for ep in range(args.epochs):
        criterion.teacher_temp = teacher_temp_schedule(
            ep, args.temp_warmup_epochs, args.teacher_temp_start, args.teacher_temp_end
        )
        model.train()
        sums = {k: 0.0 for k in keys}
        for batch in loader:
            if args.dataset == "flavour":
                b_eta, b_phi, b_pt, b_v, b_je, b_d0, b_z0, b_d0e, b_z0e, b_chg = batch
                e1, p1, pt1, d01, z01 = augment_flavour_batch(b_eta, b_phi, b_pt, b_v, b_d0, b_z0, b_d0e, b_z0e)
                e2, p2, pt2, d02, z02 = augment_flavour_batch(b_eta, b_phi, b_pt, b_v, b_d0, b_z0, b_d0e, b_z0e)
                v1, v2 = b_v, b_v
                f1 = scaler.transform(
                    compute_flavour_features(e1, p1, pt1, v1, d01, z01, b_d0e, b_z0e, b_chg, jet_eta=b_je), v1
                ).to(device)
                f2 = scaler.transform(
                    compute_flavour_features(e2, p2, pt2, v2, d02, z02, b_d0e, b_z0e, b_chg, jet_eta=b_je), v2
                ).to(device)
            else:
                b_eta, b_phi, b_pt, b_v, b_je = batch
                e1, p1, pt1, v1 = augment_jet_batch(b_eta, b_phi, b_pt, b_v)
                e2, p2, pt2, v2 = augment_jet_batch(b_eta, b_phi, b_pt, b_v)
                f1 = scaler.transform(compute_particle_features(e1, p1, pt1, v1, jet_eta=b_je), v1).to(device)
                f2 = scaler.transform(compute_particle_features(e2, p2, pt2, v2, jet_eta=b_je), v2).to(device)

            m1 = compute_pt_aware_mask(pt1, v1, target_pt_ratio=0.30).to(device)
            m2 = compute_pt_aware_mask(pt2, v2, target_pt_ratio=0.30).to(device)
            v1_d, v2_d = v1.to(device), v2.to(device)

            out = model(f1, v1_d, m1, f2, v2_d, m2)
            losses = criterion(out, v1_d, m1, v2_d, m2)

            optimizer.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.student.parameters(), max_norm=3.0)
            optimizer.step()

            model.update_teacher(model.cosine_ema_schedule(step, total_steps, base=0.996, end=1.0))
            step += 1
            for k in keys:
                sums[k] += float(losses[k].item())

        scheduler.step()
        nb = len(loader)
        for k in keys:
            history[k].append(sums[k] / nb)
        print(
            f"  Ep {ep + 1:02d}/{args.epochs:02d} | loss={history['loss'][-1]:.4f} "
            f"cls={history['loss_cls'][-1]:.4f} part={history['loss_part'][-1]:.4f} "
            f"koleo={history['loss_koleo'][-1]:.4f} H_cls={history['teacher_cls_entropy'][-1]:.3f} "
            f"||c||={history['teacher_cls_center_norm'][-1]:.3f}",
            flush=True,
        )

    plot_figure_4(history, Path(args.output_png), title)
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"elapsed_sec": round(time.time() - t0, 2), "args": vars(args), "history": history}, indent=2)
    )


if __name__ == "__main__":
    main()
