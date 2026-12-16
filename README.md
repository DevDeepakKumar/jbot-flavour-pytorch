# jBOT + EMD Similarity Pairing (PyTorch)

Clean, modular PyTorch implementation of:
- **jBOT** (*jBOT: Semantic Jet Representation Clustering Emerges from Self-Distillation*, `arXiv:2601.11719` / *SciPost Phys.* 21, 053)
- **EMD Similarity Pairing** (*Similarity Pairing with Energy Mover's Distance for Self-Supervised Pre-Training at the LHC*, `arXiv:2609.17738`)

## Architecture Map

- `src/jbot/data/features.py`: 7 constituent kinematic features (`deta`, `dphi`, `log_pt`, `log_E`, `log_pt_rel`, `log_E_rel`, `dR`), median/IQR `RobustFeatureScaler`, and synthetic multi-prong jet generator (`qcd`, `w`, `z`, `top`) for fast prototyping.
- `src/jbot/data/jetnet_dataset.py`: Real LHC `JetNet30` loader (`g`, `q`, `w`, `z`, `t`) converting fractional `ptrel` + `jet_pt` + `jet_eta` into physical constituent kinematics.
- `src/jbot/data/flavour_dataset.py`: Real `light` vs. `c` vs. `b` flavour-tagging loader (`Zenodo 13350327` ROOT files via `uproot` + `awkward`), 14-feature engineering (7 kinematics + `asinh(d0)`, `asinh(z0)`, IP significances, errors, charge), and physics-safe track augmentations.
- `src/jbot/data/augmentations.py`: Physics-informed jet augmentations (uniform axis rotation, Gaussian angular smearing, $p_{\text{T}}$-conserving collinear splitting).
- `src/jbot/data/masking.py`: Transverse-momentum-aware (~30% cumulative $p_{\text{T}}$) constituent masking.
- `src/jbot/data/emd_pairing.py`: Balanced Energy Mover's Distance (`POT` if available, exact `scipy.optimize.linprog` fallback) and `EMDPairDataset` supporting `any` / `same_class` / `same_flavor` pairing modes and scalable block-wise EMD neighbor search.
- `src/jbot/models/transformer.py`: Permutation-equivariant Pre-LN Transformer encoder (`[CLS]` + `[MASK]` tokens, padding-safe attention via `scaled_dot_product_attention`).
- `src/jbot/models/heads.py`: DINO/iBOT MLP projection head ($2d \to d \to d/2$ L2-normalized bottleneck $\to$ weight-normalized prototypes).
- `src/jbot/models/jbot.py`: Student–Teacher EMA framework (`build_jbot_s`, `build_jbot_b`).
- `src/jbot/losses/jbot_loss.py`: Cross-view `[CLS]` distillation + masked-particle distillation + KoLeo entropy regularizer + centering / Sinkhorn-Knopp, plus teacher `[CLS]` entropy and centering-norm diagnostics.
- `src/jbot/eval/anomaly_detection.py`: Zero-classifier `AnomalyDetector` (`knn`, `cosine`, `cosine_centroid`, `mahalanobis`) + ROC-AUC evaluation.

## Running with `hepenv`

```bash
# Unit & architecture verification tests
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python tests/test_jbot.py

# End-to-end EMD-paired smoke run (uses MPS on Apple Silicon automatically)
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/train_and_eval_smoke.py --mode emd --epochs 4

# End-to-end augmentation-based jBOT smoke run
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/train_and_eval_smoke.py --mode aug --epochs 4

# Real LHC JetNet30 training & anomaly detection benchmark (augmentation & EMD pairing)
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/train_jetnet30.py --mode aug --epochs 15 --download
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/train_jetnet30.py --mode emd --epochs 15 --emd-cache data/jetnet/emd_cache.pt

# JetNet30 Figure 6 t-SNE evolution plot (g, q, w, z, t)
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/plot_tsne_evolution.py

# Light vs c vs b flavour-tagging dataset (Zenodo 13350327) + Figure 6 t-SNE evolution
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/download_flavour_data.py
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/plot_flavour_tsne.py

# Light vs c vs b ROC & HEP background-rejection curves (unsupervised + fine-tuned)
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/eval_flavour_roc.py

# Figure 4 learning curves (Total loss, L_[CLS], L_Part, L_KoLeo, teacher entropy, centering norm)
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/plot_learning_curves.py --dataset flavour
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/plot_learning_curves.py --dataset jetnet30

# Complete 100-epoch paper evaluation suite (Step A 18-feat signed-IP + all 4 figures)
PYTHONPATH=src /Users/deepak/miniconda3/envs/hepenv/bin/python scripts/run_paper_suite_100ep.py
```

## Standalone End-to-End Notebooks

- [`jbot_jetnet30_end_to_end.ipynb`](jbot_jetnet30_end_to_end.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DevDeepakKumar/jbot-flavour-pytorch/blob/main/jbot_jetnet30_end_to_end.ipynb): Self-contained Colab-ready JetNet30 (`g, q, W, Z, t`) `jBOT-B` notebook (`PRETRAIN_EPOCHS = 50`, `TRAIN_PER_CLASS = 4000`, direct Zenodo download with no `jetnet` dependency conflicts) covering both `aug` and `emd` similarity pairing, Figure 4, Figure 6, `aug` vs. `emd` anomaly detection ROC curves, and `1% / 10% / 100%` label efficiency.
- [`jbot_flavour_end_to_end.ipynb`](jbot_flavour_end_to_end.ipynb): Self-contained, beginner-friendly notebook with a Markdown explanation cell before every code cell, covering Zenodo 13350327 downloads, ROOT streaming, 18-feature lifetime-signed IP engineering, `jBOT-B` self-distillation, $k$-NN/Mahalanobis anomaly detection, `1% / 10% / 100%` fine-tuning vs. from-scratch training, and all 4 paper plots.

## Verified Results (`results/`)

- **JetNet30 Figure 6 (`jBOT-B`, `aug`, `2,500`/class):** `results/figure6_tsne_evolution.png` (`results/figure6_tsne_summary.json`)
- **Flavour Figure 6 (`jBOT-B`, `14`-feat, `aug`, `4,000`/class):** `results/flavour_figure6_tsne.png` (`results/flavour_figure6_summary.json`)
- **Flavour ROC & Rejection (`jBOT-B`, `14`-feat, `12,000`/class train, `8,000`/class test):** `results/flavour_roc_curves.png` (`results/flavour_roc_summary.json`)
  - Fine-tuned `b` vs. `light`: **AUC `0.9534`**, light rejection **`186.0×` @ 70% eff** (`1,142.9×` @ 50% eff)
  - Fine-tuned `c` vs. `light`: **AUC `0.7710`** (`3.12×` @ 70% eff)
  - Pre-trained 3-class $k$-NN (zero labels): `b` vs. `light` **AUC `0.8218`**, `c` vs. `light` **AUC `0.6251`**
  - Unsupervised `light`-only $k$-NN: `b` vs. `light` **AUC `0.7397`**, `c` vs. `light` **AUC `0.5807`**
- **Flavour Figure 4 Learning Curves (`jBOT-B`, `14`-feat, `8,000`/class, `30` epochs, EMA centering):** `results/flavour_figure4_learning_curves.png` (`results/flavour_figure4_history.json`)
  - Total loss `9.8432 → 5.6244`, $\mathcal{L}_{\text{[CLS]}}$ `4.7053 → 1.6904`, $\mathcal{L}_{\text{Part}}$ `5.0641 → 3.9178`, $\mathcal{L}_{\text{KoLeo}}$ `0.7373 → 0.1624`

Optional speedup / real-data packages for `hepenv`:
- `POT` (`pip install POT`) for fast Cython optimal transport in `emd_pairing.py`
- `jetnet` (`pip install jetnet`) to load the real LHC JetNet30/150 dataset
- `uproot` + `awkward` + `matplotlib` to stream the flavour-tagging ROOT files and render plots
