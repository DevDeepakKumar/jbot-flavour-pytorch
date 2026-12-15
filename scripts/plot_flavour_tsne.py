"""Figure 6-style 2D t-SNE evolution for light vs c vs b flavour jets (Zenodo 13350327).

Uses 14 per-track features (7 kinematics + 7 d0/z0 impact-parameter/charge) and
physics-safe augmentations (`aug`: rotation + angular/IP Gaussian smearing).

Rows:
  Top:    Pre-training on all 3 flavours (light, c, b) without labels, then fine-tuning.
  Middle: Pre-training on 2 flavours (light, b; c held out) without labels, then fine-tuning.
  Bottom: Pre-training on light jets only (unsupervised background).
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

from jbot.data.features import RobustFeatureScaler
from jbot.data.flavour_dataset import (
    FlavourCloudSplit,
    augment_flavour_batch,
    compute_flavour_features,
    load_flavour_root_split,
)
from jbot.data.masking import compute_pt_aware_mask
from jbot.eval.anomaly_detection import AnomalyDetector, compute_roc_auc
from jbot.losses.jbot_loss import JBOTLoss
from jbot.models.jbot import build_jbot_b, build_jbot_s


FLAVOUR_ORDER = ["light", "c", "b"]
FLAVOUR_LABELS = {"light": "light (u/d/s/g)", "c": "c-jet", "b": "b-jet"}
FLAVOUR_COLORS = {
    "light": "#1f77b4",  # blue
    "c": "#ff7f0e",      # orange
    "b": "#d62728",      # red
}


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_to_raw_features(sp: FlavourCloudSplit) -> torch.Tensor:
    return compute_flavour_features(
        sp.eta_rel, sp.phi_rel, sp.pt, sp.valid_mask,
        sp.d0, sp.z0, sp.d0err, sp.z0err, sp.charge,
        jet_eta=sp.jet_eta,
    )


@torch.no_grad()
def extract_cls_embeddings(
    model: torch.nn.Module,
    test_split: FlavourCloudSplit,
    scaler: RobustFeatureScaler,
    device: torch.device,
    use_teacher: bool = True,
    batch_size: int = 512,
) -> np.ndarray:
    branch = model.teacher if use_teacher else model.student
    branch.eval()
    raw = split_to_raw_features(test_split)
    feats = scaler.transform(raw, test_split.valid_mask)
    embs: list[torch.Tensor] = []
    n = feats.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        cls_emb, _ = branch.backbone(
            feats[start:end].to(device),
            test_split.valid_mask[start:end].to(device),
            particle_mask=None,
        )
        embs.append(F.normalize(cls_emb, dim=-1, p=2).cpu())
    return torch.cat(embs, dim=0).numpy()


def compute_tsne_2d(embeddings: np.ndarray, perplexity: float = 35.0, seed: int = 42) -> np.ndarray:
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
    train_split: FlavourCloudSplit,
    train_names: np.ndarray,
    train_classes: Sequence[str],
    val_split: FlavourCloudSplit,
    val_names: np.ndarray,
    scaler: RobustFeatureScaler,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> tuple[float, float]:
    class_to_idx = {c: i for i, c in enumerate(train_classes)}
    tr_y = torch.tensor([class_to_idx[c] for c in train_names], dtype=torch.long)
    tr_feats = scaler.transform(split_to_raw_features(train_split), train_split.valid_mask)
    loader = DataLoader(TensorDataset(tr_feats, train_split.valid_mask, tr_y), batch_size=batch_size, shuffle=True)

    # Validation subset restricted to fine-tune classes.
    val_mask_cls = np.isin(val_names, list(train_classes))
    val_y = torch.tensor([class_to_idx[c] for c in val_names[val_mask_cls]], dtype=torch.long)
    val_feats = scaler.transform(split_to_raw_features(val_split), val_split.valid_mask)[val_mask_cls]
    val_valid = val_split.valid_mask[val_mask_cls]

    backbone = model.student.backbone
    classifier = nn.Linear(model.cfg.d_model, len(train_classes)).to(device)
    opt = torch.optim.AdamW(
        list(backbone.parameters()) + list(classifier.parameters()), lr=lr, weight_decay=1e-2
    )
    ce = nn.CrossEntropyLoss()

    tr_acc, val_acc = 0.0, 0.0
    for ep in range(epochs):
        backbone.train()
        classifier.train()
        correct, total = 0, 0
        for bf, bv, by in loader:
            bf, bv, by = bf.to(device), bv.to(device), by.to(device)
            cls_emb, _ = backbone(bf, bv, particle_mask=None)
            logits = classifier(cls_emb)
            loss = ce(logits, by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=3.0)
            opt.step()
            correct += int((logits.argmax(dim=-1) == by).sum().item())
            total += int(by.numel())
        tr_acc = correct / max(1, total)

        backbone.eval()
        classifier.eval()
        with torch.no_grad():
            v_cls, _ = backbone(val_feats.to(device), val_valid.to(device), particle_mask=None)
            v_logits = classifier(v_cls).cpu()
            val_acc = float((v_logits.argmax(dim=-1) == val_y).float().mean().item())
        print(f"    [fine-tune {','.join(train_classes)}] Ep {ep + 1:02d}/{epochs:02d} tr_acc={tr_acc:.4f} val_acc={val_acc:.4f}")

    return tr_acc, val_acc


def run_row(
    row_name: str,
    train_classes: Sequence[str],
    do_finetune: bool,
    val_split: FlavourCloudSplit,
    val_names: np.ndarray,
    test_split: FlavourCloudSplit,
    test_names: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[tuple[str, np.ndarray]], dict[str, float]]:
    print(f"\n=== Row: {row_name.replace(chr(10), ' ')} | classes={list(train_classes)} ===")
    train_split, train_names = load_flavour_root_split(
        Path(args.data_dir) / "train_small.root",
        flavour_names=train_classes,
        per_class=args.train_per_class,
        max_particles=args.max_particles,
        seed=args.seed,
    )
    scaler = RobustFeatureScaler().fit(split_to_raw_features(train_split), train_split.valid_mask)

    if args.variant == "jBOT-S":
        model = build_jbot_s(in_features=14, num_prototypes=args.num_prototypes).to(device)
    else:
        model = build_jbot_b(in_features=14, num_prototypes=args.num_prototypes).to(device)

    criterion = JBOTLoss(
        num_prototypes=args.num_prototypes,
        student_temp=0.1,
        teacher_temp=0.07,
        koleo_weight=0.1,
        use_sinkhorn=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.student.parameters(), lr=args.lr, weight_decay=1e-2)

    ds = TensorDataset(
        train_split.eta_rel,
        train_split.phi_rel,
        train_split.pt,
        train_split.valid_mask,
        train_split.jet_eta,
        train_split.d0,
        train_split.z0,
        train_split.d0err,
        train_split.z0err,
        train_split.charge,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    total_steps = max(1, args.pretrain_epochs * len(loader))
    snapshot_epochs = sorted({
        0,
        max(1, args.pretrain_epochs // 4),
        max(2, (2 * args.pretrain_epochs) // 3),
        args.pretrain_epochs,
    })

    panels: list[tuple[str, np.ndarray]] = []
    emb0 = extract_cls_embeddings(model, test_split, scaler, device, use_teacher=True)
    panels.append(("Epoch 0 (Init)", compute_tsne_2d(emb0, perplexity=args.perplexity, seed=args.seed)))

    step = 0
    last_loss = 0.0
    for epoch in range(1, args.pretrain_epochs + 1):
        model.train()
        ep_loss = 0.0
        for b_eta, b_phi, b_pt, b_v, b_je, b_d0, b_z0, b_d0e, b_z0e, b_chg in loader:
            e1, p1, pt1, d01, z01 = augment_flavour_batch(b_eta, b_phi, b_pt, b_v, b_d0, b_z0, b_d0e, b_z0e)
            e2, p2, pt2, d02, z02 = augment_flavour_batch(b_eta, b_phi, b_pt, b_v, b_d0, b_z0, b_d0e, b_z0e)

            m1 = compute_pt_aware_mask(pt1, b_v, target_pt_ratio=0.30)
            m2 = compute_pt_aware_mask(pt2, b_v, target_pt_ratio=0.30)

            f1 = scaler.transform(
                compute_flavour_features(e1, p1, pt1, b_v, d01, z01, b_d0e, b_z0e, b_chg, jet_eta=b_je), b_v
            ).to(device)
            f2 = scaler.transform(
                compute_flavour_features(e2, p2, pt2, b_v, d02, z02, b_d0e, b_z0e, b_chg, jet_eta=b_je), b_v
            ).to(device)

            v_d = b_v.to(device)
            m1_d, m2_d = m1.to(device), m2.to(device)
            out = model(f1, v_d, m1_d, f2, v_d, m2_d)
            losses = criterion(out, v_d, m1_d, v_d, m2_d)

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
            print(f"  Epoch {epoch:02d}/{args.pretrain_epochs:02d} loss={last_loss:.4f} -> running t-SNE")
            emb = extract_cls_embeddings(model, test_split, scaler, device, use_teacher=True)
            title = f"Epoch {epoch} (Pre-trained)" if epoch == args.pretrain_epochs else f"Epoch {epoch}"
            panels.append((title, compute_tsne_2d(emb, perplexity=args.perplexity, seed=args.seed)))

    summary: dict[str, float] = {"final_pretrain_loss": last_loss}

    # Evaluate zero-classifier anomaly detection on unsupervised light-only row (or any pre-trained row).
    ref_light = extract_cls_embeddings(model, val_split, scaler, device, use_teacher=True)[val_names == "light"]
    te_emb = extract_cls_embeddings(model, test_split, scaler, device, use_teacher=True)
    for metric in ("knn", "mahalanobis"):
        det = AnomalyDetector(metric=metric, knn_k=10).fit(ref_light)
        s_light = det.score(te_emb[test_names == "light"])
        summary[f"pretrain_{metric}_c_auc"] = compute_roc_auc(s_light, det.score(te_emb[test_names == "c"]))
        summary[f"pretrain_{metric}_b_auc"] = compute_roc_auc(s_light, det.score(te_emb[test_names == "b"]))
    print(
        f"  Pretrain AD vs light | knn c={summary['pretrain_knn_c_auc']:.4f} b={summary['pretrain_knn_b_auc']:.4f}"
        f" | mahal c={summary['pretrain_mahalanobis_c_auc']:.4f} b={summary['pretrain_mahalanobis_b_auc']:.4f}"
    )

    if do_finetune:
        tr_acc, val_acc = finetune_backbone(
            model, train_split, train_names, train_classes, val_split, val_names,
            scaler, device, epochs=args.finetune_epochs, batch_size=args.batch_size, lr=args.finetune_lr,
        )
        summary["finetune_train_acc"] = tr_acc
        summary["finetune_val_acc"] = val_acc
        emb_ft = extract_cls_embeddings(model, test_split, scaler, device, use_teacher=False)
        panels.append((f"Fine-tuned ({val_acc * 100:.1f}% val)", compute_tsne_2d(emb_ft, perplexity=args.perplexity, seed=args.seed)))

    return panels, summary


def render_figure_6(
    rows: list[tuple[str, list[tuple[str, np.ndarray]]]],
    test_names: np.ndarray,
    output_path: Path,
    variant: str,
) -> None:
    n_rows = len(rows)
    n_cols = max(len(panels) for _, panels in rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.3 * n_rows), squeeze=False)

    for r_idx, (row_label, panels) in enumerate(rows):
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            if c_idx >= len(panels):
                ax.axis("off")
                continue
            col_title, coords = panels[c_idx]
            for fl in FLAVOUR_ORDER:
                mask = test_names == fl
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=8,
                    alpha=0.55,
                    color=FLAVOUR_COLORS[fl],
                    label=FLAVOUR_LABELS[fl] if (r_idx == 0 and c_idx == 0) else None,
                    edgecolors="none",
                    rasterized=True,
                )
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_title, fontsize=11, fontweight="bold", pad=8)
            elif "Fine-tuned" in col_title or "Pre-trained" in col_title:
                ax.set_title(col_title, fontsize=9.5, pad=5)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10.5, fontweight="bold", labelpad=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
        ncol=3, frameon=True, markerscale=2.5, fontsize=10.5,
    )
    fig.suptitle(
        f"2D t-SNE Evolution of [CLS] Representations: light vs c vs b Jets ({variant}, 14-feat, AUG)",
        fontsize=13, fontweight="bold", y=1.03,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Flavour Figure 6 plot to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 6 t-SNE for light vs c vs b flavour jets")
    parser.add_argument("--data-dir", default="data/flavour")
    parser.add_argument("--variant", default="jBOT-B", choices=["jBOT-S", "jBOT-B"])
    parser.add_argument("--max-particles", type=int, default=30)
    parser.add_argument("--train-per-class", type=int, default=4000)
    parser.add_argument("--val-per-class", type=int, default=1500)
    parser.add_argument("--test-per-class", type=int, default=800)
    parser.add_argument("--pretrain-epochs", type=int, default=24)
    parser.add_argument("--finetune-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-3)
    parser.add_argument("--num-prototypes", type=int, default=256)
    parser.add_argument("--perplexity", type=float, default=35.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-png", default="results/flavour_figure6_tsne.png")
    parser.add_argument("--output-json", default="results/flavour_figure6_summary.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    t0 = time.time()
    print(f"Generating Flavour Figure 6 on device={device} | variant={args.variant} | 14 features | mode=aug")

    val_split, val_names = load_flavour_root_split(
        Path(args.data_dir) / "validate_small.root",
        flavour_names=FLAVOUR_ORDER,
        per_class=args.val_per_class,
        max_particles=args.max_particles,
        seed=args.seed,
    )
    test_split, test_names = load_flavour_root_split(
        Path(args.data_dir) / "test_small.root",
        flavour_names=FLAVOUR_ORDER,
        per_class=args.test_per_class,
        max_particles=args.max_particles,
        seed=args.seed,
    )

    row_specs = [
        ("Pretrain: all 3\n(light, c, b)\n+ Fine-tune", ["light", "c", "b"], True),
        ("Pretrain: 2\n(light, b; c unseen)\n+ Fine-tune", ["light", "b"], True),
        ("Pretrain: 1\n(light only)\nUnsupervised", ["light"], False),
    ]

    rows_data = []
    summaries = {}
    for label, classes, ft in row_specs:
        panels, info = run_row(
            label, classes, ft, val_split, val_names, test_split, test_names, args, device
        )
        rows_data.append((label, panels))
        summaries["_".join(classes)] = info

    render_figure_6(rows_data, test_names, Path(args.output_png), args.variant)
    summary_path = Path(args.output_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 2), "rows": summaries}, indent=2))


if __name__ == "__main__":
    main()
