"""Complete 100-epoch paper evaluation suite for Flavour-jBOT (light vs c vs b).

Generates all figures and tables needed for a paper under `results/paper_100ep/`:
  1. fig4_learning_curves_100ep.png  (6-panel 100-epoch loss/entropy/centering curves)
  2. fig6_tsne_evolution_100ep.png   (3-row 2D t-SNE evolution across epochs 0, 25, 65, 100, fine-tuned)
  3. fig_roc_rejection_100ep.png     (b vs light, c vs light ROC + 1/FPR background rejection)
  4. fig_label_efficiency_and_cm_100ep.png (1%/10%/100% fine-tune vs scratch + confusion matrix)
  5. paper_results_100ep.json        (all quantitative metrics and training histories)
"""

from __future__ import annotations

import argparse
import copy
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
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset

from jbot.data.features import RobustFeatureScaler
from jbot.data.flavour_dataset import (
    FlavourCloudSplit,
    augment_flavour_batch,
    compute_flavour_features_v2,
    compute_lifetime_signed_ip,
    load_flavour_root_split,
)
from jbot.data.masking import compute_pt_aware_mask
from jbot.eval.anomaly_detection import AnomalyDetector
from jbot.losses.jbot_loss import JBOTLoss
from jbot.models.jbot import build_jbot_b


FLAVOUR_ORDER = ["light", "c", "b"]
FLAVOUR_LABELS = {"light": "light (u/d/s/g)", "c": "c-jet", "b": "b-jet"}
FLAVOUR_COLORS = {"light": "#1f77b4", "c": "#ff7f0e", "b": "#d62728"}
IN_FEATURES = 18


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_to_raw_v2(sp: FlavourCloudSplit) -> torch.Tensor:
    d0s, z0s = compute_lifetime_signed_ip(sp.eta_rel, sp.phi_rel, sp.d0, sp.z0)
    return compute_flavour_features_v2(
        sp.eta_rel, sp.phi_rel, sp.pt, sp.valid_mask,
        d0s, z0s, sp.d0err, sp.z0err, sp.charge,
        sp.jet_pt, sp.pterr, sp.phierr, sp.ctgthetaerr,
        jet_eta=sp.jet_eta,
    )


@torch.no_grad()
def encode_split(
    model: torch.nn.Module,
    sp: FlavourCloudSplit,
    scaler: RobustFeatureScaler,
    device: torch.device,
    use_teacher: bool = True,
    batch_size: int = 1024,
) -> np.ndarray:
    branch = model.teacher if use_teacher else model.student
    branch.eval()
    feats = scaler.transform(split_to_raw_v2(sp), sp.valid_mask)
    chunks: list[torch.Tensor] = []
    for s in range(0, feats.shape[0], batch_size):
        e = min(s + batch_size, feats.shape[0])
        cls_emb, _ = branch.backbone(feats[s:e].to(device), sp.valid_mask[s:e].to(device), particle_mask=None)
        chunks.append(F.normalize(cls_emb, dim=-1, p=2).cpu())
    return torch.cat(chunks, dim=0).numpy()


def compute_tsne_2d(embeddings: np.ndarray, perplexity: float = 35.0, seed: int = 42) -> np.ndarray:
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=750,
        random_state=seed,
    ).fit_transform(embeddings)


def teacher_temp_schedule(epoch: int, warmup_epochs: int = 10, start: float = 0.04, end: float = 0.07) -> float:
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return end
    return start + (end - start) * (epoch / warmup_epochs)


def pretrain_100ep(
    train_split: FlavourCloudSplit,
    scaler: RobustFeatureScaler,
    tsne_probe_split: FlavourCloudSplit,
    epochs: int,
    batch_size: int,
    lr: float,
    snapshot_epochs: set[int],
    device: torch.device,
    tag: str,
    seed: int,
) -> tuple[torch.nn.Module, dict[str, list[float]], list[tuple[str, np.ndarray]]]:
    """Pre-train jBOT-B fully on device with EMA centering and capture history + t-SNE."""
    model = build_jbot_b(in_features=IN_FEATURES, num_prototypes=256).to(device)
    criterion = JBOTLoss(
        num_prototypes=256,
        student_temp=0.1,
        teacher_temp=0.04,
        center_momentum=0.9,
        koleo_weight=0.1,
        use_sinkhorn=False,
    ).to(device)
    optimizer = torch.optim.AdamW(model.student.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    # Move training tensors to device once so vectorized aug/mask/features run on MPS.
    d0_signed, z0_signed = compute_lifetime_signed_ip(
        train_split.eta_rel, train_split.phi_rel, train_split.d0, train_split.z0
    )
    eta = train_split.eta_rel.to(device)
    phi = train_split.phi_rel.to(device)
    pt = train_split.pt.to(device)
    valid = train_split.valid_mask.to(device)
    jet_eta = train_split.jet_eta.to(device)
    jet_pt = train_split.jet_pt.to(device)
    d0s = d0_signed.to(device)
    z0s = z0_signed.to(device)
    d0e = train_split.d0err.to(device)
    z0e = train_split.z0err.to(device)
    pte = train_split.pterr.to(device)
    phe = train_split.phierr.to(device)
    cte = train_split.ctgthetaerr.to(device)
    chg = train_split.charge.to(device)
    med = scaler.median.to(device)
    iqr = scaler.iqr.to(device)

    n_train = eta.shape[0]
    n_batches = max(1, n_train // batch_size)
    total_steps = max(1, epochs * n_batches)

    keys = [
        "loss", "loss_cls", "loss_part", "loss_koleo",
        "teacher_cls_entropy", "teacher_cls_center_norm",
    ]
    history: dict[str, list[float]] = {k: [] for k in keys}
    tsne_panels: list[tuple[str, np.ndarray]] = []

    if 0 in snapshot_epochs:
        emb0 = encode_split(model, tsne_probe_split, scaler, device, use_teacher=True)
        tsne_panels.append(("Epoch 0 (Init)", compute_tsne_2d(emb0, seed=seed)))

    step = 0
    for ep in range(epochs):
        criterion.teacher_temp = teacher_temp_schedule(ep, warmup_epochs=10, start=0.04, end=0.07)
        model.train()
        perm = torch.randperm(n_train, device=device)
        sums = {k: 0.0 for k in keys}

        for b_idx in range(n_batches):
            idx = perm[b_idx * batch_size : (b_idx + 1) * batch_size]
            bv = valid[idx]
            bd0e, bz0e = d0e[idx], z0e[idx]
            bje, bjpt = jet_eta[idx], jet_pt[idx]
            bpte, bphe, bcte, bchg = pte[idx], phe[idx], cte[idx], chg[idx]

            e1, p1, pt1, d01, z01 = augment_flavour_batch(
                eta[idx], phi[idx], pt[idx], bv, d0s[idx], z0s[idx], bd0e, bz0e
            )
            e2, p2, pt2, d02, z02 = augment_flavour_batch(
                eta[idx], phi[idx], pt[idx], bv, d0s[idx], z0s[idx], bd0e, bz0e
            )
            m1 = compute_pt_aware_mask(pt1, bv, target_pt_ratio=0.30)
            m2 = compute_pt_aware_mask(pt2, bv, target_pt_ratio=0.30)

            raw1 = compute_flavour_features_v2(
                e1, p1, pt1, bv, d01, z01, bd0e, bz0e, bchg, bjpt, bpte, bphe, bcte, jet_eta=bje
            )
            raw2 = compute_flavour_features_v2(
                e2, p2, pt2, bv, d02, z02, bd0e, bz0e, bchg, bjpt, bpte, bphe, bcte, jet_eta=bje
            )
            vf = bv.unsqueeze(-1).to(dtype=raw1.dtype)
            f1 = ((raw1 - med) / iqr) * vf
            f2 = ((raw2 - med) / iqr) * vf

            out = model(f1, bv, m1, f2, bv, m2)
            losses = criterion(out, bv, m1, bv, m2)

            optimizer.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.student.parameters(), max_norm=3.0)
            optimizer.step()

            model.update_teacher(model.cosine_ema_schedule(step, total_steps, base=0.996, end=1.0))
            step += 1
            for k in keys:
                sums[k] += float(losses[k].item())

        scheduler.step()
        for k in keys:
            history[k].append(sums[k] / n_batches)

        ep_num = ep + 1
        if ep_num in {1, 10, 25, 50, 75, epochs} or ep_num in snapshot_epochs:
            print(
                f"  [{tag}] Ep {ep_num:03d}/{epochs:03d} | loss={history['loss'][-1]:.4f} "
                f"cls={history['loss_cls'][-1]:.4f} part={history['loss_part'][-1]:.4f} "
                f"koleo={history['loss_koleo'][-1]:.4f} H={history['teacher_cls_entropy'][-1]:.3f} "
                f"||c||={history['teacher_cls_center_norm'][-1]:.3f}",
                flush=True,
            )
        if ep_num in snapshot_epochs:
            emb = encode_split(model, tsne_probe_split, scaler, device, use_teacher=True)
            lbl = f"Epoch {ep_num} (Pre-trained)" if ep_num == epochs else f"Epoch {ep_num}"
            tsne_panels.append((lbl, compute_tsne_2d(emb, seed=seed)))

    return model, history, tsne_panels


def train_classifier(
    base_model: torch.nn.Module,
    train_split: FlavourCloudSplit,
    train_names: np.ndarray,
    classes: Sequence[str],
    val_split: FlavourCloudSplit,
    val_names: np.ndarray,
    test_split: FlavourCloudSplit,
    scaler: RobustFeatureScaler,
    device: torch.device,
    fraction: float = 1.0,
    epochs: int = 25,
    batch_size: int = 256,
    head_lr: float = 1e-3,
    backbone_lr_mult: float = 0.3,
    seed: int = 42,
) -> tuple[torch.nn.Module, np.ndarray, float]:
    """Fine-tune (or train from scratch) with optional subsampling fraction and best-val checkpointing."""
    model = copy.deepcopy(base_model).to(device)
    cls_map = {c: i for i, c in enumerate(classes)}

    tr_mask = np.isin(train_names, list(classes))
    tr_idx = np.nonzero(tr_mask)[0]
    if fraction < 1.0:
        rng = np.random.default_rng(seed)
        chosen = []
        for c in classes:
            c_idx = np.nonzero(train_names == c)[0]
            n_take = max(10, int(round(len(c_idx) * fraction)))
            chosen.append(rng.choice(c_idx, size=n_take, replace=False))
        tr_idx = np.concatenate(chosen)

    tr_feats_all = scaler.transform(split_to_raw_v2(train_split), train_split.valid_mask)
    tr_feats = tr_feats_all[tr_idx]
    tr_valid = train_split.valid_mask[tr_idx]
    tr_y = torch.tensor([cls_map[n] for n in train_names[tr_idx]], dtype=torch.long)

    va_mask = np.isin(val_names, list(classes))
    va_feats = scaler.transform(split_to_raw_v2(val_split), val_split.valid_mask)[va_mask]
    va_valid = val_split.valid_mask[va_mask]
    va_y = torch.tensor([cls_map[n] for n in val_names[va_mask]], dtype=torch.long)

    te_feats = scaler.transform(split_to_raw_v2(test_split), test_split.valid_mask)

    loader = DataLoader(TensorDataset(tr_feats, tr_valid, tr_y), batch_size=min(batch_size, len(tr_idx)), shuffle=True)
    backbone = model.student.backbone
    classifier = nn.Sequential(
        nn.Linear(model.cfg.d_model, model.cfg.d_model),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(model.cfg.d_model, len(classes)),
    ).to(device)

    opt = torch.optim.AdamW(
        [
            {"params": backbone.parameters(), "lr": head_lr * backbone_lr_mult},
            {"params": classifier.parameters(), "lr": head_lr},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    ce = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = None

    for ep in range(1, epochs + 1):
        backbone.train()
        classifier.train()
        for bf, bv, by in loader:
            bf, bv, by = bf.to(device), bv.to(device), by.to(device)
            cls_emb, _ = backbone(bf, bv, particle_mask=None)
            loss = ce(classifier(cls_emb), by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), max_norm=3.0)
            opt.step()
        scheduler.step()

        backbone.eval()
        classifier.eval()
        with torch.no_grad():
            v_logits = []
            for s in range(0, va_feats.shape[0], 1024):
                e = min(s + 1024, va_feats.shape[0])
                emb, _ = backbone(va_feats[s:e].to(device), va_valid[s:e].to(device), particle_mask=None)
                v_logits.append(classifier(emb).cpu())
            v_cat = torch.cat(v_logits, dim=0)
            v_loss = float(ce(v_cat, va_y).item())
            v_acc = float((v_cat.argmax(dim=-1) == va_y).float().mean().item())
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_val_acc = v_acc
                best_state = (
                    {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in classifier.state_dict().items()},
                )

    assert best_state is not None
    backbone.load_state_dict({k: v.to(device) for k, v in best_state[0].items()})
    classifier.load_state_dict({k: v.to(device) for k, v in best_state[1].items()})
    backbone.eval()
    classifier.eval()

    probs: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, te_feats.shape[0], 1024):
            e = min(s + 1024, te_feats.shape[0])
            emb, _ = backbone(te_feats[s:e].to(device), test_split.valid_mask[s:e].to(device), particle_mask=None)
            probs.append(F.softmax(classifier(emb), dim=-1).cpu().numpy())
    return model, np.concatenate(probs, axis=0), best_val_acc


def binary_roc(bkg_scores: np.ndarray, sig_scores: np.ndarray) -> dict[str, object]:
    y_true = np.concatenate([np.zeros(len(bkg_scores)), np.ones(len(sig_scores))])
    y_score = np.concatenate([bkg_scores, sig_scores])
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = float(roc_auc_score(y_true, y_score))
    rej_50 = float(1.0 / max(1e-6, float(np.interp(0.50, tpr, fpr))))
    rej_70 = float(1.0 / max(1e-6, float(np.interp(0.70, tpr, fpr))))
    return {"fpr": fpr, "tpr": tpr, "auc": auc, "rej_50": rej_50, "rej_70": rej_70}


def render_fig4(
    hist_all: dict[str, list[float]],
    hist_light: dict[str, list[float]],
    out_path: Path,
) -> None:
    epochs = np.arange(1, len(hist_all["loss"]) + 1)
    panels = [
        ("loss", "Total Loss"),
        ("loss_cls", r"$\mathcal{L}_{\mathrm{[CLS]}}$"),
        ("loss_part", r"$\mathcal{L}_{\mathrm{Part}}$"),
        ("loss_koleo", r"$\mathcal{L}_{\mathrm{KoLeo}}$"),
        ("teacher_cls_entropy", "Teacher [CLS] Entropy"),
        ("teacher_cls_center_norm", "Teacher Centering Norm"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2))
    for ax, (k, title) in zip(axes.ravel(), panels):
        ax.plot(epochs, hist_all[k], color="#d62728", linewidth=2.0, label="Pre-train 3-class (light, c, b)")
        ax.plot(epochs, hist_light[k], color="#1f77b4", linewidth=1.8, linestyle="--", label="Pre-train light-only")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=9, loc="upper right")
    fig.suptitle(
        "Figure 4: 100-Epoch Learning Curves for jBOT-B (18-feat Signed-IP, EMA Centering)",
        fontsize=13.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def render_fig6(
    rows: list[tuple[str, list[tuple[str, np.ndarray]]]],
    probe_names: np.ndarray,
    out_path: Path,
) -> None:
    n_rows = len(rows)
    n_cols = max(len(p) for _, p in rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.3 * n_rows), squeeze=False)

    for r_idx, (row_label, panels) in enumerate(rows):
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            if c_idx >= len(panels):
                ax.axis("off")
                continue
            col_title, coords = panels[c_idx]
            for fl in FLAVOUR_ORDER:
                m = probe_names == fl
                ax.scatter(
                    coords[m, 0], coords[m, 1], s=8, alpha=0.55,
                    color=FLAVOUR_COLORS[fl],
                    label=FLAVOUR_LABELS[fl] if (r_idx == 0 and c_idx == 0) else None,
                    edgecolors="none", rasterized=True,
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
        "Figure 6: 2D t-SNE Evolution of [CLS] Representations over 100 Epochs (jBOT-B, 18-feat Signed-IP)",
        fontsize=13, fontweight="bold", y=1.03,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def render_roc_figure(
    curves_b: list[tuple[str, str, str, dict[str, object]]],
    curves_c: list[tuple[str, str, str, dict[str, object]]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))
    for ax, curves, ttl, yl in [
        (axes[0], curves_b, "b-jet vs. light-jet ROC", "True Positive Rate (b efficiency)"),
        (axes[1], curves_c, "c-jet vs. light-jet ROC", "True Positive Rate (c efficiency)"),
    ]:
        for lbl, col, ls, res in curves:
            ax.plot(res["fpr"], res["tpr"], color=col, linestyle=ls, linewidth=2.0,
                    label=f"{lbl} (AUC={res['auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k:", linewidth=1.0, alpha=0.6)
        ax.set_title(ttl, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("False Positive Rate (light mistag)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.2, loc="lower right")

    ax = axes[2]
    for lbl, col, ls, res in curves_b:
        tpr = np.asarray(res["tpr"])
        fpr = np.asarray(res["fpr"])
        mask = (tpr >= 0.15) & (fpr > 0)
        ax.plot(tpr[mask], 1.0 / fpr[mask], color=col, linestyle=ls, linewidth=2.0,
                label=f"{lbl} (@70%={res['rej_70']:.1f}x)")
    ax.set_yscale("log")
    ax.set_xlim(0.15, 1.0)
    ax.set_title("b vs. light Background Rejection (1 / FPR)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("b-tagging Efficiency (TPR)")
    ax.set_ylabel("light-jet Rejection (1 / FPR)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right")

    fig.suptitle(
        "100-Epoch Flavour-jBOT ROC & Background Rejection (Unsupervised vs. Scratch vs. Fine-tuned)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def render_label_eff_and_cm(
    label_eff: dict[str, dict[str, dict[str, float]]],
    cm_norm: np.ndarray,
    out_path: Path,
) -> None:
    fracs = ["1%", "10%", "100%"]
    x = np.arange(len(fracs))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    for ax, metric_key, title in [
        (axes[0], "b_vs_light_auc", "Label Efficiency: b vs light ROC AUC"),
        (axes[1], "c_vs_light_auc", "Label Efficiency: c vs light ROC AUC"),
    ]:
        y_ft = [label_eff["jbot_finetuned"][f][metric_key] for f in fracs]
        y_sc = [label_eff["supervised_scratch"][f][metric_key] for f in fracs]
        ax.plot(x, y_ft, "o-", color="#d62728", linewidth=2.2, label="jBOT-B (100ep Pre-trained + Fine-tuned)")
        ax.plot(x, y_sc, "s--", color="#1f77b4", linewidth=2.0, label="Supervised jBOT-B (From Scratch)")
        for xi, yf, ys in zip(x, y_ft, y_sc):
            ax.annotate(f"{yf:.3f}", (xi, yf), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#d62728")
            ax.annotate(f"{ys:.3f}", (xi, ys), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.5, color="#1f77b4")
        ax.set_xticks(x)
        ax.set_xticklabels(fracs)
        ax.set_xlabel("Labeled Fine-Tuning Fraction")
        ax.set_ylabel("Test ROC AUC")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[2]
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(3))
    ax.set_xticklabels(FLAVOUR_ORDER)
    ax.set_yticklabels(FLAVOUR_ORDER)
    ax.set_xlabel("Predicted Flavour")
    ax.set_ylabel("True Flavour")
    ax.set_title("Normalized 3-Class Confusion Matrix (100%)", fontsize=11.5, fontweight="bold")
    for i in range(3):
        for j in range(3):
            val = cm_norm[i, j]
            ax.text(j, i, f"{val * 100:.1f}%", ha="center", va="center",
                    color="white" if val > 0.5 else "black", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Downstream Label Efficiency (1% / 10% / 100%) & Confusion Matrix (test_small.root)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 100-epoch paper evaluation suite")
    parser.add_argument("--data-dir", default="data/flavour")
    parser.add_argument("--out-dir", default="results/paper_100ep")
    parser.add_argument("--train-per-class", type=int, default=6000)
    parser.add_argument("--val-per-class", type=int, default=4000)
    parser.add_argument("--test-per-class", type=int, default=8000)
    parser.add_argument("--tsne-per-class", type=int, default=700)
    parser.add_argument("--pretrain-epochs", type=int, default=100)
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Starting 100-epoch paper suite on device={device} | train_per_class={args.train_per_class}")

    data_dir = Path(args.data_dir)
    tr_all, tr_all_names = load_flavour_root_split(
        data_dir / "train_small.root", FLAVOUR_ORDER, per_class=args.train_per_class, seed=args.seed
    )
    tr_lb, tr_lb_names = load_flavour_root_split(
        data_dir / "train_small.root", ["light", "b"], per_class=args.train_per_class, seed=args.seed
    )
    tr_light, _ = load_flavour_root_split(
        data_dir / "train_small.root", ["light"], per_class=args.train_per_class, seed=args.seed
    )
    val_all, val_names = load_flavour_root_split(
        data_dir / "validate_small.root", FLAVOUR_ORDER, per_class=args.val_per_class, seed=args.seed
    )
    test_all, test_names = load_flavour_root_split(
        data_dir / "test_small.root", FLAVOUR_ORDER, per_class=args.test_per_class, seed=args.seed
    )
    tsne_probe, tsne_probe_names = load_flavour_root_split(
        data_dir / "test_small.root", FLAVOUR_ORDER, per_class=args.tsne_per_class, seed=args.seed + 1
    )

    scaler_all = RobustFeatureScaler().fit(split_to_raw_v2(tr_all), tr_all.valid_mask)
    scaler_lb = RobustFeatureScaler().fit(split_to_raw_v2(tr_lb), tr_lb.valid_mask)
    scaler_light = RobustFeatureScaler().fit(split_to_raw_v2(tr_light), tr_light.valid_mask)

    snaps = {0, 25, 65, args.pretrain_epochs}

    print("\n=== Stage 1: 100-epoch Pre-training (all 3: light, c, b) ===")
    model_all, hist_all, tsne_all = pretrain_100ep(
        tr_all, scaler_all, tsne_probe, args.pretrain_epochs, args.batch_size, args.lr, snaps, device, "all-3", args.seed
    )
    torch.save(model_all.state_dict(), ckpt_dir / "jbot_b_all3_100ep.pt")

    print("\n=== Stage 2: 100-epoch Pre-training (light, b; c unseen) ===")
    model_lb, hist_lb, tsne_lb = pretrain_100ep(
        tr_lb, scaler_lb, tsne_probe, args.pretrain_epochs, args.batch_size, args.lr, snaps, device, "light-b", args.seed
    )
    torch.save(model_lb.state_dict(), ckpt_dir / "jbot_b_lb_100ep.pt")

    print("\n=== Stage 3: 100-epoch Pre-training (light-only unsupervised) ===")
    model_light, hist_light, tsne_light = pretrain_100ep(
        tr_light, scaler_light, tsne_probe, args.pretrain_epochs, args.batch_size, args.lr, snaps, device, "light-only", args.seed
    )
    torch.save(model_light.state_dict(), ckpt_dir / "jbot_b_light_100ep.pt")

    render_fig4(hist_all, hist_light, out_dir / "fig4_learning_curves_100ep.png")

    # Fine-tune Row 2 (light, b) for Figure 6
    ft_lb_model, _, ft_lb_val_acc = train_classifier(
        model_lb, tr_lb, tr_lb_names, ["light", "b"], val_all, val_names, test_all, scaler_lb,
        device, fraction=1.0, epochs=args.finetune_epochs, seed=args.seed,
    )
    emb_ft_lb = encode_split(ft_lb_model, tsne_probe, scaler_lb, device, use_teacher=False)
    tsne_lb.append((f"Fine-tuned ({ft_lb_val_acc * 100:.1f}% val)", compute_tsne_2d(emb_ft_lb, seed=args.seed)))

    # Stage 4: Label-efficiency probing (1%, 10%, 100%) for pre-trained vs supervised from scratch
    print("\n=== Stage 4: Label-Efficiency & Supervised-from-Scratch Comparison ===")
    label_eff: dict[str, dict[str, dict[str, float]]] = {"jbot_finetuned": {}, "supervised_scratch": {}}
    m_l, m_c, m_b = test_names == "light", test_names == "c", test_names == "b"
    y_test_int = np.array([{"light": 0, "c": 1, "b": 2}[n] for n in test_names])
    eps = 1e-8

    ft_full_model = None
    ft_full_probs = None
    sc_full_probs = None

    for tag_frac, frac in [("1%", 0.01), ("10%", 0.10), ("100%", 1.0)]:
        # Pre-trained + Fine-tuned
        m_ft, p_ft, _ = train_classifier(
            model_all, tr_all, tr_all_names, FLAVOUR_ORDER, val_all, val_names, test_all, scaler_all,
            device, fraction=frac, epochs=args.finetune_epochs, seed=args.seed,
        )
        # Supervised from scratch
        scratch_init = build_jbot_b(in_features=IN_FEATURES, num_prototypes=256).to(device)
        _, p_sc, _ = train_classifier(
            scratch_init, tr_all, tr_all_names, FLAVOUR_ORDER, val_all, val_names, test_all, scaler_all,
            device, fraction=frac, epochs=args.finetune_epochs, backbone_lr_mult=1.0, seed=args.seed,
        )
        for key_name, probs in [("jbot_finetuned", p_ft), ("supervised_scratch", p_sc)]:
            sb = np.log((probs[:, 2] + eps) / (probs[:, 0] + eps))
            sc = np.log((probs[:, 1] + eps) / (probs[:, 0] + eps))
            rb = binary_roc(sb[m_l], sb[m_b])
            rc = binary_roc(sc[m_l], sc[m_c])
            acc = float((probs.argmax(axis=-1) == y_test_int).mean())
            label_eff[key_name][tag_frac] = {
                "b_vs_light_auc": rb["auc"],
                "b_vs_light_rej70": rb["rej_70"],
                "c_vs_light_auc": rc["auc"],
                "c_vs_light_rej70": rc["rej_70"],
                "test_3class_acc": acc,
            }
            print(
                f"  [{tag_frac:4s} | {key_name:18s}] b_AUC={rb['auc']:.4f} (rej70={rb['rej_70']:.1f}x) "
                f"c_AUC={rc['auc']:.4f} acc={acc:.4f}",
                flush=True,
            )
        if tag_frac == "100%":
            ft_full_model = m_ft
            ft_full_probs = p_ft
            sc_full_probs = p_sc

    assert ft_full_model is not None and ft_full_probs is not None and sc_full_probs is not None
    emb_ft_all = encode_split(ft_full_model, tsne_probe, scaler_all, device, use_teacher=False)
    ft_all_acc = label_eff["jbot_finetuned"]["100%"]["test_3class_acc"]
    tsne_all.append((f"Fine-tuned ({ft_all_acc * 100:.1f}% test)", compute_tsne_2d(emb_ft_all, seed=args.seed)))

    render_fig6(
        [
            ("Pretrain: all 3\n(light, c, b)\n+ Fine-tune", tsne_all),
            ("Pretrain: 2\n(light, b; c unseen)\n+ Fine-tune", tsne_lb),
            ("Pretrain: 1\n(light only)\nUnsupervised", tsne_light),
        ],
        tsne_probe_names,
        out_dir / "fig6_tsne_evolution_100ep.png",
    )

    # ROC & Rejection curves (Unsupervised light-only, Pretrained 3-cls, Scratch 100%, Fine-tuned 100%)
    curves_b: list[tuple[str, str, str, dict[str, object]]] = []
    curves_c: list[tuple[str, str, str, dict[str, object]]] = []
    unsupervised_summary: dict[str, dict[str, float]] = {}

    for mdl, sc_obj, prefix, cmap in [
        (model_light, scaler_light, "Unsup light-only", {"knn": ("#1f77b4", "--"), "mahalanobis": ("#17becf", "--")}),
        (model_all, scaler_all, "Pretrain 3-cls", {"knn": ("#ff7f0e", "-."), "mahalanobis": ("#9467bd", "-.")}),
    ]:
        ref_emb = encode_split(mdl, val_all, sc_obj, device, use_teacher=True)[val_names == "light"]
        te_emb = encode_split(mdl, test_all, sc_obj, device, use_teacher=True)
        for metric in ("knn", "mahalanobis"):
            det = AnomalyDetector(metric=metric, knn_k=args.knn_k).fit(ref_emb)
            s_l = det.score(te_emb[m_l])
            rb = binary_roc(s_l, det.score(te_emb[m_b]))
            rc = binary_roc(s_l, det.score(te_emb[m_c]))
            col, ls = cmap[metric]
            curves_b.append((f"{prefix} ({metric})", col, ls, rb))
            curves_c.append((f"{prefix} ({metric})", col, ls, rc))
            unsupervised_summary[f"{prefix}_{metric}"] = {
                "b_vs_light_auc": rb["auc"],
                "b_vs_light_rej70": rb["rej_70"],
                "c_vs_light_auc": rc["auc"],
                "c_vs_light_rej70": rc["rej_70"],
            }

    for lbl, probs, col, ls in [
        ("Scratch 100%", sc_full_probs, "#2ca02c", ":"),
        ("Fine-tuned 100%", ft_full_probs, "#d62728", "-"),
    ]:
        sb = np.log((probs[:, 2] + eps) / (probs[:, 0] + eps))
        sc_arr = np.log((probs[:, 1] + eps) / (probs[:, 0] + eps))
        curves_b.append((lbl, col, ls, binary_roc(sb[m_l], sb[m_b])))
        curves_c.append((lbl, col, ls, binary_roc(sc_arr[m_l], sc_arr[m_c])))

    render_roc_figure(curves_b, curves_c, out_dir / "fig_roc_rejection_100ep.png")

    cm_norm = confusion_matrix(y_test_int, ft_full_probs.argmax(axis=-1), normalize="true")
    render_label_eff_and_cm(label_eff, cm_norm, out_dir / "fig_label_efficiency_and_cm_100ep.png")

    final_payload = {
        "elapsed_sec": round(time.time() - t0, 2),
        "args": vars(args),
        "unsupervised_zero_classifier": unsupervised_summary,
        "label_efficiency": label_eff,
        "finetuned_2cls_lb_val_acc": ft_lb_val_acc,
        "confusion_matrix_normalized": cm_norm.tolist(),
        "histories": {"all_3": hist_all, "light_b": hist_lb, "light_only": hist_light},
    }
    (out_dir / "paper_results_100ep.json").write_text(json.dumps(final_payload, indent=2))
    print(f"\nCompleted full 100-epoch paper suite in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
