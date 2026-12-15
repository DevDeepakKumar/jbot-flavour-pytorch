"""Reproduce Figure 6 (arXiv:2601.11719): 2D t-SNE evolution of [CLS] embeddings.

Top row:    Pre-training on all 5 classes (g, q, t, w, z) without labels, then fine-tuning.
Middle row: Pre-training on 3 classes (t, q, g) without labels, then fine-tuning.
Bottom row: Pre-training on 2 classes (q, g) without labels (no fine-tuning).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, TensorDataset

from jbot.data.augmentations import augment_jet_batch
from jbot.data.emd_pairing import EMDPairDataset, precompute_emd_neighbors
from jbot.data.features import RobustFeatureScaler, compute_particle_features
from jbot.data.jetnet_dataset import JetCloudSplit, load_jetnet30_split
from jbot.data.masking import compute_pt_aware_mask
from jbot.losses.jbot_loss import JBOTLoss
from jbot.models.jbot import build_jbot_b, build_jbot_s


CLASS_ORDER = ["g", "q", "w", "z", "t"]
CLASS_LABELS = {"g": "g (gluon)", "q": "q (quark)", "w": "W boson", "z": "Z boson", "t": "t (top)"}
CLASS_COLORS = {
    "g": "#1f77b4",  # blue
    "q": "#2ca02c",  # green
    "w": "#ff7f0e",  # orange
    "z": "#9467bd",  # purple
    "t": "#d62728",  # red
}


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_balanced_split(
    jet_types: Sequence[str],
    data_dir: str | Path,
    split: str,
    per_class: int,
    seed: int,
) -> tuple[JetCloudSplit, np.ndarray]:
    """Load `per_class` jets for each requested jet type and concatenate."""
    splits = [
        load_jetnet30_split(jt, data_dir=data_dir, split=split, max_jets=per_class, seed=seed)
        for jt in jet_types
    ]
    merged = JetCloudSplit(
        eta_rel=torch.cat([s.eta_rel for s in splits], dim=0),
        phi_rel=torch.cat([s.phi_rel for s in splits], dim=0),
        pt=torch.cat([s.pt for s in splits], dim=0),
        valid_mask=torch.cat([s.valid_mask for s in splits], dim=0),
        jet_eta=torch.cat([s.jet_eta for s in splits], dim=0),
        jet_pt=torch.cat([s.jet_pt for s in splits], dim=0),
        jet_type=torch.cat([s.jet_type for s in splits], dim=0),
    )
    class_names = np.concatenate([np.full(len(s.eta_rel), jt) for jt, s in zip(jet_types, splits)])
    return merged, class_names


@torch.no_grad()
def extract_cls_embeddings(
    model: torch.nn.Module,
    test_split: JetCloudSplit,
    scaler: RobustFeatureScaler,
    device: torch.device,
    use_teacher: bool = True,
    batch_size: int = 512,
) -> np.ndarray:
    """Extract L2-normalized [CLS] embeddings for all 5 evaluation classes."""
    branch = model.teacher if use_teacher else model.student
    branch.eval()
    embs: list[torch.Tensor] = []
    n = test_split.eta_rel.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        raw = compute_particle_features(
            test_split.eta_rel[start:end],
            test_split.phi_rel[start:end],
            test_split.pt[start:end],
            test_split.valid_mask[start:end],
            jet_eta=test_split.jet_eta[start:end],
        )
        feats = scaler.transform(raw, test_split.valid_mask[start:end]).to(device)
        cls_emb, _ = branch.backbone(feats, test_split.valid_mask[start:end].to(device), particle_mask=None)
        cls_emb = F.normalize(cls_emb, dim=-1, p=2)
        embs.append(cls_emb.cpu())
    return torch.cat(embs, dim=0).numpy()


def compute_tsne_2d(embeddings: np.ndarray, perplexity: float = 35.0, seed: int = 42) -> np.ndarray:
    """Project [N, D] embeddings into 2D via PCA-initialized t-SNE."""
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=750,
        random_state=seed,
    )
    return tsne.fit_transform(embeddings)


def finetune_backbone(
    model: torch.nn.Module,
    train_split: JetCloudSplit,
    train_class_names: np.ndarray,
    train_classes: Sequence[str],
    scaler: RobustFeatureScaler,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> float:
    """Fine-tune student backbone + linear classifier head with class labels."""
    class_to_idx = {c: i for i, c in enumerate(train_classes)}
    labels = torch.tensor([class_to_idx[c] for c in train_class_names], dtype=torch.long)

    raw_feats = compute_particle_features(
        train_split.eta_rel, train_split.phi_rel, train_split.pt, train_split.valid_mask,
        jet_eta=train_split.jet_eta,
    )
    feats = scaler.transform(raw_feats, train_split.valid_mask)
    ds = TensorDataset(feats, train_split.valid_mask, labels)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    backbone = model.student.backbone
    classifier = nn.Linear(model.cfg.d_model, len(train_classes)).to(device)
    opt = torch.optim.AdamW(
        list(backbone.parameters()) + list(classifier.parameters()),
        lr=lr,
        weight_decay=1e-2,
    )
    ce = nn.CrossEntropyLoss()

    last_acc = 0.0
    for ep in range(epochs):
        backbone.train()
        classifier.train()
        correct, total = 0, 0
        for b_f, b_v, b_y in loader:
            b_f, b_v, b_y = b_f.to(device), b_v.to(device), b_y.to(device)
            cls_emb, _ = backbone(b_f, b_v, particle_mask=None)
            logits = classifier(cls_emb)
            loss = ce(logits, b_y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=3.0)
            opt.step()
            correct += int((logits.argmax(dim=-1) == b_y).sum().item())
            total += int(b_y.numel())
        last_acc = correct / max(1, total)
        print(f"    [fine-tune {','.join(train_classes)}] Ep {ep + 1:02d}/{epochs:02d} acc={last_acc:.4f}")
    return last_acc


def run_row(
    row_name: str,
    train_classes: Sequence[str],
    do_finetune: bool,
    test_split: JetCloudSplit,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[tuple[str, np.ndarray]], dict[str, float]]:
    """Pre-train jBOT on `train_classes` and capture t-SNE snapshots."""
    print(f"\n=== Row: {row_name} | classes={list(train_classes)} | mode={args.mode} ===")
    train_split, train_names = load_balanced_split(
        train_classes, args.data_dir, split="train", per_class=args.train_per_class, seed=args.seed
    )
    raw_train = compute_particle_features(
        train_split.eta_rel, train_split.phi_rel, train_split.pt, train_split.valid_mask,
        jet_eta=train_split.jet_eta,
    )
    scaler = RobustFeatureScaler().fit(raw_train, train_split.valid_mask)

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

    if args.mode == "emd":
        nbr_idx, _ = precompute_emd_neighbors(
            train_split.eta_rel,
            train_split.phi_rel,
            train_split.pt,
            train_split.valid_mask,
            num_neighbors=10,
            jet_radius=0.8,
            block_size=args.emd_block_size,
            seed=args.seed,
            show_progress=True,
        )
        ds = EMDPairDataset(
            train_split.eta_rel, train_split.phi_rel, train_split.pt, train_split.valid_mask,
            nbr_idx, jet_eta=train_split.jet_eta,
        )
    else:
        ds = TensorDataset(
            train_split.eta_rel, train_split.phi_rel, train_split.pt,
            train_split.valid_mask, train_split.jet_eta,
        )

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    total_steps = max(1, args.pretrain_epochs * len(loader))
    snapshot_epochs = sorted({0, max(1, args.pretrain_epochs // 4), max(2, (2 * args.pretrain_epochs) // 3), args.pretrain_epochs})

    panels: list[tuple[str, np.ndarray]] = []
    # Epoch 0 snapshot (untrained initialization).
    emb0 = extract_cls_embeddings(model, test_split, scaler, device, use_teacher=True)
    panels.append(("Epoch 0 (Init)", compute_tsne_2d(emb0, perplexity=args.perplexity, seed=args.seed)))

    step = 0
    last_loss = 0.0
    for epoch in range(1, args.pretrain_epochs + 1):
        model.train()
        ep_loss = 0.0
        for batch in loader:
            if args.mode == "emd":
                e1, p1, pt1, v1, je1 = (
                    batch["eta_1"], batch["phi_1"], batch["pt_1"], batch["mask_1"], batch["jet_eta_1"]
                )
                e2, p2, pt2, v2, je2 = (
                    batch["eta_2"], batch["phi_2"], batch["pt_2"], batch["mask_2"], batch["jet_eta_2"]
                )
            else:
                b_eta, b_phi, b_pt, b_valid, b_je = batch
                e1, p1, pt1, v1 = augment_jet_batch(b_eta, b_phi, b_pt, b_valid)
                e2, p2, pt2, v2 = augment_jet_batch(b_eta, b_phi, b_pt, b_valid)
                je1, je2 = b_je, b_je

            m1 = compute_pt_aware_mask(pt1, v1, target_pt_ratio=0.30)
            m2 = compute_pt_aware_mask(pt2, v2, target_pt_ratio=0.30)
            f1 = scaler.transform(compute_particle_features(e1, p1, pt1, v1, jet_eta=je1), v1).to(device)
            f2 = scaler.transform(compute_particle_features(e2, p2, pt2, v2, jet_eta=je2), v2).to(device)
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
            ep_loss += float(losses["loss"].item())

        last_loss = ep_loss / max(1, len(loader))
        if epoch in snapshot_epochs:
            print(f"  [{row_name}] Epoch {epoch:02d}/{args.pretrain_epochs:02d} loss={last_loss:.4f} -> running t-SNE")
            emb = extract_cls_embeddings(model, test_split, scaler, device, use_teacher=True)
            title = f"Epoch {epoch} (Pre-trained)" if epoch == args.pretrain_epochs else f"Epoch {epoch}"
            panels.append((title, compute_tsne_2d(emb, perplexity=args.perplexity, seed=args.seed)))

    ft_acc = None
    if do_finetune:
        ft_acc = finetune_backbone(
            model, train_split, train_names, train_classes, scaler, device,
            epochs=args.finetune_epochs, batch_size=args.batch_size, lr=args.finetune_lr,
        )
        # After supervised fine-tuning of student backbone, project student [CLS] embeddings.
        emb_ft = extract_cls_embeddings(model, test_split, scaler, device, use_teacher=False)
        panels.append((f"Fine-tuned ({ft_acc * 100:.1f}% acc)", compute_tsne_2d(emb_ft, perplexity=args.perplexity, seed=args.seed)))

    summary = {"final_pretrain_loss": last_loss}
    if ft_acc is not None:
        summary["finetune_train_acc"] = ft_acc
    return panels, summary


def render_figure_6(
    rows: list[tuple[str, list[tuple[str, np.ndarray]]]],
    test_names: np.ndarray,
    output_path: Path,
    variant: str,
    mode: str,
) -> None:
    """Plot the 3x5 Figure 6 grid of 2D t-SNE projections."""
    n_rows = len(rows)
    n_cols = max(len(panels) for _, panels in rows)

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.4 * n_cols, 3.3 * n_rows), squeeze=False
    )

    for r_idx, (row_label, panels) in enumerate(rows):
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            if c_idx >= len(panels):
                ax.axis("off")
                continue

            col_title, coords = panels[c_idx]
            for jt in CLASS_ORDER:
                mask = test_names == jt
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=7,
                    alpha=0.55,
                    color=CLASS_COLORS[jt],
                    label=CLASS_LABELS[jt] if (r_idx == 0 and c_idx == 0) else None,
                    edgecolors="none",
                    rasterized=True,
                )

            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_title, fontsize=11, fontweight="bold", pad=8)
            else:
                # Show fine-tune accuracy or epoch title subtly if column titles differ.
                if "Fine-tuned" in col_title or "Pre-trained" in col_title:
                    ax.set_title(col_title, fontsize=9.5, pad=5)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10.5, fontweight="bold", labelpad=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        frameon=True,
        markerscale=2.5,
        fontsize=10,
    )
    fig.suptitle(
        f"2D t-SNE Evolution of [CLS] Representations on Real LHC JetNet30 ({variant}, {mode.upper()})",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Figure 6 plot to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 6 t-SNE evolution plot on JetNet30")
    parser.add_argument("--data-dir", default="data/jetnet")
    parser.add_argument("--variant", default="jBOT-B", choices=["jBOT-S", "jBOT-B"])
    parser.add_argument("--mode", default="aug", choices=["aug", "emd"])
    parser.add_argument("--train-per-class", type=int, default=2500)
    parser.add_argument("--test-per-class", type=int, default=500)
    parser.add_argument("--pretrain-epochs", type=int, default=24)
    parser.add_argument("--finetune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-3)
    parser.add_argument("--num-prototypes", type=int, default=256)
    parser.add_argument("--emd-block-size", type=int, default=300)
    parser.add_argument("--perplexity", type=float, default=35.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-png", default="results/figure6_tsne_evolution.png")
    parser.add_argument("--output-json", default="results/figure6_tsne_summary.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    t0 = time.time()
    print(f"Generating Figure 6 on device={device} | variant={args.variant} | mode={args.mode}")

    # Shared test probe across all 5 JetNet30 classes (g, q, w, z, t).
    test_split, test_names = load_balanced_split(
        CLASS_ORDER, args.data_dir, split="test", per_class=args.test_per_class, seed=args.seed
    )

    row_specs = [
        ("Pretrain: all 5\n(g, q, t, w, z)\n+ Fine-tune", ["g", "q", "t", "w", "z"], True),
        ("Pretrain: 3\n(t, q, g)\n+ Fine-tune", ["t", "q", "g"], True),
        ("Pretrain: 2\n(q, g only)\nUnsupervised", ["q", "g"], False),
    ]

    rows_data = []
    summaries = {}
    for label, classes, ft in row_specs:
        panels, info = run_row(label, classes, ft, test_split, args, device)
        rows_data.append((label, panels))
        summaries["_".join(classes)] = info

    render_figure_6(rows_data, test_names, Path(args.output_png), args.variant, args.mode)

    summary_path = Path(args.output_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({"elapsed_sec": round(time.time() - t0, 2), "rows": summaries}, indent=2)
    )


if __name__ == "__main__":
    main()
