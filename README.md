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
- `src/jbot/losses/jbot_loss.py`: Cross-view `[CLS]` distillation + masked-particle distillation + KoLeo entropy regularizer + centering / Sinkhorn-Knopp.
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
```

Optional speedup / real-data packages for `hepenv`:
- `POT` (`pip install POT`) for fast Cython optimal transport in `emd_pairing.py`
- `jetnet` (`pip install jetnet`) to load the real LHC JetNet30/150 dataset
- `uproot` + `awkward` + `matplotlib` to stream the flavour-tagging ROOT files and render Figure 6 t-SNE plots
