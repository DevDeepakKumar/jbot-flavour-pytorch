"""Train and plot ROC curves (+ HEP background rejection) for light vs c vs b jets.

Compares:
  1. Unsupervised light-only pre-trained jBOT-B (k-NN, Cosine, Mahalanobis)
  2. Unsupervised 3-class (light, c, b) pre-trained jBOT-B (k-NN, Cosine, Mahalanobis)
  3. Supervised fine-tuned jBOT-B classifier probabilities (b vs light, c vs light)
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
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset

from jbot.data.features import RobustFeatureScaler
from jbot.data.flavour_dataset import (
    FlavourCloudSplit,
    augment_flavour_batch,
    compute_flavour_features,
    load_flavour_root_split,
)
from jbot.data.masking import compute_pt_aware_mask
from jbot.eval.anomaly_detection import AnomalyDetector
from jbot.losses.jbot_loss import JBOTLoss
from jbot.models.jbot import build_jbot_b, build_jbot_s


FLAVOUR_ORDER = ["light", "c", "b"]


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_to_raw(sp: FlavourCloudSplit) -> torch.Tensor:
    return compute_flavour_features(
        sp.eta_rel, sp.phi_rel, sp.pt, sp.valid_mask,
        sp.d0, sp.z0, sp.d0err, sp.z0err, sp.charge,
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
    feats = scaler.transform(split_to_raw(sp), sp.valid_mask)
    chunks: list[torch.Tensor] = []
    for s in range(0, feats.shape[0], batch_size):
        e = min(s + batch_size, feats.shape[0])
        cls_emb, _ = branch.backbone(feats[s:e].to(device), sp.valid_mask[s:e].to(device), particle_mask=None)
        chunks.append(F.normalize(cls_emb, dim=-1, p=2).cpu())
    return torch.cat(chunks, dim=0).numpy()


def pretrain_jbot(
    train_split: FlavourCloudSplit,
    scaler: RobustFeatureScaler,
    variant: str,
    epochs: int,
    batch_size: int,
    lr: float,
    num_prototypes: int,
    device: torch.device,
    tag: str,
) -> torch.nn.Module:
    model = (build_jbot_s if variant == "jBOT-S" else build_jbot_b)(
        in_features=14, num_prototypes=num_prototypes
    ).to(device)
    criterion = JBOTLoss(
        num_prototypes=num_prototypes,
        student_temp=0.1,
        teacher_temp=0.07,
        koleo_weight=0.1,
        use_sinkhorn=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.student.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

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
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    total_steps = max(1, epochs * len(loader))
    step = 0

    for ep in range(1, epochs + 1):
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

            model.update_teacher(model.cosine_ema_schedule(step, total_steps, base=0.996, end=1.0))
            step += 1
            ep_loss += float(losses["loss"].item())
        scheduler.step()
        if ep in {1, epochs // 2, epochs}:
            print(f"  [{tag}] Ep {ep:02d}/{epochs:02d} loss={ep_loss / len(loader):.4f}", flush=True)

    return model


def finetune_and_predict_probs(
    model: torch.nn.Module,
    train_split: FlavourCloudSplit,
    train_names: np.ndarray,
    val_split: FlavourCloudSplit,
    val_names: np.ndarray,
    test_split: FlavourCloudSplit,
    scaler: RobustFeatureScaler,
    device: torch.device,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> np.ndarray:
    """Fine-tune on {light, c, b} keeping best val-loss checkpoint and return test probs."""
    cls_map = {"light": 0, "c": 1, "b": 2}
    tr_y = torch.tensor([cls_map[n] for n in train_names], dtype=torch.long)
    va_y = torch.tensor([cls_map[n] for n in val_names], dtype=torch.long)

    tr_feats = scaler.transform(split_to_raw(train_split), train_split.valid_mask)
    va_feats = scaler.transform(split_to_raw(val_split), val_split.valid_mask)
    te_feats = scaler.transform(split_to_raw(test_split), test_split.valid_mask)

    loader = DataLoader(TensorDataset(tr_feats, train_split.valid_mask, tr_y), batch_size=batch_size, shuffle=True)
    backbone = model.student.backbone
    classifier = nn.Sequential(
        nn.Linear(model.cfg.d_model, model.cfg.d_model),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(model.cfg.d_model, 3),
    ).to(device)
    opt = torch.optim.AdamW(
        list(backbone.parameters()) + list(classifier.parameters()), lr=lr, weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    ce = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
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
                v_emb, _ = backbone(va_feats[s:e].to(device), val_split.valid_mask[s:e].to(device), particle_mask=None)
                v_logits.append(classifier(v_emb).cpu())
            v_logits_cat = torch.cat(v_logits, dim=0)
            v_loss = float(ce(v_logits_cat, va_y).item())
            v_acc = float((v_logits_cat.argmax(dim=-1) == va_y).float().mean().item())
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = (
                    {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in classifier.state_dict().items()},
                )
        if ep in {1, epochs // 2, epochs}:
            print(f"  [finetune] Ep {ep:02d}/{epochs:02d} val_loss={v_loss:.4f} val_acc={v_acc:.4f}", flush=True)

    assert best_state is not None
    backbone.load_state_dict({k: v.to(device) for k, v in best_state[0].items()})
    classifier.load_state_dict({k: v.to(device) for k, v in best_state[1].items()})
    backbone.eval()
    classifier.eval()

    probs: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, te_feats.shape[0], 1024):
            e = min(s + 1024, te_feats.shape[0])
            t_emb, _ = backbone(te_feats[s:e].to(device), test_split.valid_mask[s:e].to(device), particle_mask=None)
            probs.append(F.softmax(classifier(t_emb), dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def binary_roc(bkg_scores: np.ndarray, sig_scores: np.ndarray) -> dict[str, object]:
    y_true = np.concatenate([np.zeros(len(bkg_scores)), np.ones(len(sig_scores))])
    y_score = np.concatenate([bkg_scores, sig_scores])
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = float(roc_auc_score(y_true, y_score))
    # Compute background rejection 1/FPR at 50% and 70% signal efficiency.
    rej_50 = float(1.0 / max(1e-6, float(np.interp(0.50, tpr, fpr))))
    rej_70 = float(1.0 / max(1e-6, float(np.interp(0.70, tpr, fpr))))
    return {"fpr": fpr, "tpr": tpr, "auc": auc, "rej_50": rej_50, "rej_70": rej_70}


def plot_roc_figure(
    curves_b_vs_l: list[tuple[str, str, str, dict[str, object]]],
    curves_c_vs_l: list[tuple[str, str, str, dict[str, object]]],
    out_path: Path,
    variant: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel 1: b vs light ROC
    ax = axes[0]
    for label, color, ls, res in curves_b_vs_l:
        ax.plot(res["fpr"], res["tpr"], color=color, linestyle=ls, linewidth=2.0,
                label=f"{label} (AUC={res['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", linewidth=1.0, alpha=0.6)
    ax.set_title("b-jet vs. light-jet ROC", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("False Positive Rate (light mistag)")
    ax.set_ylabel("True Positive Rate (b efficiency)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel 2: c vs light ROC
    ax = axes[1]
    for label, color, ls, res in curves_c_vs_l:
        ax.plot(res["fpr"], res["tpr"], color=color, linestyle=ls, linewidth=2.0,
                label=f"{label} (AUC={res['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", linewidth=1.0, alpha=0.6)
    ax.set_title("c-jet vs. light-jet ROC", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("False Positive Rate (light mistag)")
    ax.set_ylabel("True Positive Rate (c efficiency)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel 3: Background rejection (1/FPR) vs signal efficiency (HEP flavour-tagging view)
    ax = axes[2]
    for label, color, ls, res in curves_b_vs_l:
        tpr = np.asarray(res["tpr"])
        fpr = np.asarray(res["fpr"])
        mask = (tpr >= 0.15) & (fpr > 0)
        ax.plot(tpr[mask], 1.0 / fpr[mask], color=color, linestyle=ls, linewidth=2.0,
                label=f"{label} (@70%={res['rej_70']:.1f}x)")
    ax.set_yscale("log")
    ax.set_xlim(0.15, 1.0)
    ax.set_title("b vs. light Background Rejection (1 / FPR)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("b-tagging Efficiency (TPR)")
    ax.set_ylabel("light-jet Rejection (1 / FPR)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        f"Flavour-jBOT ROC & Rejection Curves on Zenodo 13350327 ({variant}, 14-feat, AUG)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved ROC figure to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and plot ROC curves for light vs c vs b")
    parser.add_argument("--data-dir", default="data/flavour")
    parser.add_argument("--variant", default="jBOT-B", choices=["jBOT-S", "jBOT-B"])
    parser.add_argument("--train-per-class", type=int, default=12000)
    parser.add_argument("--val-per-class", type=int, default=4000)
    parser.add_argument("--test-per-class", type=int, default=8000)
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-png", default="results/flavour_roc_curves.png")
    parser.add_argument("--output-json", default="results/flavour_roc_summary.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    t0 = time.time()
    print(f"Running ROC evaluation on device={device} | train_per_class={args.train_per_class}")

    data_dir = Path(args.data_dir)
    tr_all, tr_all_names = load_flavour_root_split(
        data_dir / "train_small.root", FLAVOUR_ORDER, per_class=args.train_per_class, seed=args.seed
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

    scaler_light = RobustFeatureScaler().fit(split_to_raw(tr_light), tr_light.valid_mask)
    scaler_all = RobustFeatureScaler().fit(split_to_raw(tr_all), tr_all.valid_mask)

    # 1. Unsupervised light-only pretraining
    model_light = pretrain_jbot(
        tr_light, scaler_light, args.variant, args.pretrain_epochs, args.batch_size, args.lr, 256, device, "light-only"
    )
    # 2. Unsupervised 3-class pretraining + supervised fine-tuning
    model_all = pretrain_jbot(
        tr_all, scaler_all, args.variant, args.pretrain_epochs, args.batch_size, args.lr, 256, device, "all-3"
    )

    curves_b_l: list[tuple[str, str, str, dict[str, object]]] = []
    curves_c_l: list[tuple[str, str, str, dict[str, object]]] = []
    summary: dict[str, dict[str, float]] = {}

    def eval_unsupervised(model: torch.nn.Module, scaler: RobustFeatureScaler, prefix: str, color_map: dict[str, tuple[str, str]]) -> None:
        ref_emb = encode_split(model, val_all, scaler, device, use_teacher=True)[val_names == "light"]
        te_emb = encode_split(model, test_all, scaler, device, use_teacher=True)
        m_l = test_names == "light"
        m_c = test_names == "c"
        m_b = test_names == "b"
        for metric in ("knn", "mahalanobis"):
            det = AnomalyDetector(metric=metric, knn_k=args.knn_k).fit(ref_emb)
            s_l = det.score(te_emb[m_l])
            res_b = binary_roc(s_l, det.score(te_emb[m_b]))
            res_c = binary_roc(s_l, det.score(te_emb[m_c]))
            col, ls = color_map[metric]
            lbl = f"{prefix} ({metric})"
            curves_b_l.append((lbl, col, ls, res_b))
            curves_c_l.append((lbl, col, ls, res_c))
            summary[f"{prefix}_{metric}"] = {
                "b_vs_light_auc": res_b["auc"],
                "b_vs_light_rej70": res_b["rej_70"],
                "c_vs_light_auc": res_c["auc"],
                "c_vs_light_rej70": res_c["rej_70"],
            }

    eval_unsupervised(
        model_light, scaler_light, "Unsup light-only",
        {"knn": ("#1f77b4", "--"), "mahalanobis": ("#17becf", "--")},
    )
    eval_unsupervised(
        model_all, scaler_all, "Pretrain 3-cls",
        {"knn": ("#ff7f0e", "-."), "mahalanobis": ("#9467bd", "-.")},
    )

    # 3. Fine-tuned classifier ROC (standard log-likelihood ratios p_b / (p_b + p_l) & p_c / (p_c + p_l))
    probs = finetune_and_predict_probs(
        model_all, tr_all, tr_all_names, val_all, val_names, test_all, scaler_all, device,
        epochs=args.finetune_epochs, batch_size=args.batch_size, lr=args.lr,
    )
    m_l = test_names == "light"
    m_c = test_names == "c"
    m_b = test_names == "b"

    eps = 1e-8
    score_b_vs_l = np.log((probs[:, 2] + eps) / (probs[:, 0] + eps))
    score_c_vs_l = np.log((probs[:, 1] + eps) / (probs[:, 0] + eps))
    # ATLAS-style composite discriminant D_b = log(p_b / (0.18 * p_c + 0.82 * p_light))
    score_db = np.log((probs[:, 2] + eps) / (0.18 * probs[:, 1] + 0.82 * probs[:, 0] + eps))

    res_ft_b = binary_roc(score_b_vs_l[m_l], score_b_vs_l[m_b])
    res_ft_c = binary_roc(score_c_vs_l[m_l], score_c_vs_l[m_c])
    res_ft_db = binary_roc(score_db[m_l], score_db[m_b])

    curves_b_l.append(("Fine-tuned D_bl", "#d62728", "-", res_ft_b))
    curves_c_l.append(("Fine-tuned D_cl", "#d62728", "-", res_ft_c))

    summary["finetuned_classifier"] = {
        "b_vs_light_auc": res_ft_b["auc"],
        "b_vs_light_rej70": res_ft_b["rej_70"],
        "b_vs_light_rej50": res_ft_b["rej_50"],
        "c_vs_light_auc": res_ft_c["auc"],
        "c_vs_light_rej70": res_ft_c["rej_70"],
        "c_vs_light_rej50": res_ft_c["rej_50"],
        "b_vs_light_Db_auc": res_ft_db["auc"],
        "b_vs_light_Db_rej70": res_ft_db["rej_70"],
        "test_3class_acc": float(
            (probs.argmax(axis=-1) == np.array([{"light": 0, "c": 1, "b": 2}[n] for n in test_names])).mean()
        ),
    }

    print("\n=== Flavour ROC & Rejection Summary ===")
    print(json.dumps(summary, indent=2))

    plot_roc_figure(curves_b_l, curves_c_l, Path(args.output_png), args.variant)
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 2), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
