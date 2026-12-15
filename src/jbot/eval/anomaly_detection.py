"""Unsupervised anomaly scoring (k-NN, Cosine, Mahalanobis) on frozen jBOT embeddings."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors


class AnomalyDetector:
    """Zero-classifier anomaly scorer fitted on frozen Standard Model QCD embeddings."""

    def __init__(
        self,
        metric: Literal["knn", "cosine", "cosine_centroid", "mahalanobis"] = "knn",
        knn_k: int = 5,
        normalize_embeddings: bool = True,
    ) -> None:
        self.metric = metric
        self.knn_k = knn_k
        self.normalize_embeddings = normalize_embeddings

        self._nn: NearestNeighbors | None = None
        self._centroid: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._inv_cov: np.ndarray | None = None

    def _prepare(self, embeddings: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(embeddings, torch.Tensor):
            z = embeddings.detach().cpu()
            if self.normalize_embeddings:
                z = F.normalize(z, dim=-1, p=2)
            return z.numpy().astype(np.float64)
        arr = np.asarray(embeddings, dtype=np.float64)
        if self.normalize_embeddings:
            norms = np.linalg.norm(arr, axis=-1, keepdims=True)
            arr = arr / np.clip(norms, 1e-12, None)
        return arr

    def fit(self, ref_qcd_embeddings: torch.Tensor | np.ndarray) -> "AnomalyDetector":
        """Fit reference QCD distribution statistics or k-NN index."""
        ref = self._prepare(ref_qcd_embeddings)
        if self.metric == "knn":
            k = min(self.knn_k, len(ref))
            self._nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
            self._nn.fit(ref)
        elif self.metric == "cosine":
            k = min(self.knn_k, len(ref))
            self._nn = NearestNeighbors(n_neighbors=k, metric="cosine")
            self._nn.fit(ref)
        elif self.metric == "cosine_centroid":
            centroid = ref.mean(axis=0, keepdims=True)
            norm = np.linalg.norm(centroid, axis=-1, keepdims=True)
            self._centroid = centroid / np.clip(norm, 1e-12, None)
        elif self.metric == "mahalanobis":
            self._mean = ref.mean(axis=0, keepdims=True)
            lw = LedoitWolf(assume_centered=False).fit(ref)
            self._inv_cov = np.linalg.pinv(lw.covariance_)
        else:
            raise ValueError(f"Unsupported anomaly metric: {self.metric!r}")
        return self

    def score(self, test_embeddings: torch.Tensor | np.ndarray) -> np.ndarray:
        """Return higher scores for more anomalous (signal-like) jets."""
        test = self._prepare(test_embeddings)
        if self.metric in ("knn", "cosine"):
            if self._nn is None:
                raise RuntimeError("Call fit() before score().")
            dists, _ = self._nn.kneighbors(test)
            return dists.mean(axis=1)
        if self.metric == "cosine_centroid":
            if self._centroid is None:
                raise RuntimeError("Call fit() before score().")
            # Unit vectors -> cosine similarity in [-1, 1]; anomaly score = 1 - cos_sim.
            cos_sim = (test @ self._centroid.T).squeeze(-1)
            return 1.0 - cos_sim
        if self.metric == "mahalanobis":
            if self._mean is None or self._inv_cov is None:
                raise RuntimeError("Call fit() before score().")
            diff = test - self._mean
            # Quadratic form diag(diff @ inv_cov @ diff.T)
            quad = np.einsum("bi,ij,bj->b", diff, self._inv_cov, diff)
            return np.sqrt(np.clip(quad, 0.0, None))
        raise ValueError(f"Unsupported anomaly metric: {self.metric!r}")


def compute_roc_auc(qcd_scores: np.ndarray, signal_scores: np.ndarray) -> float:
    """Compute ROC AUC distinguishing anomalous signal jets (1) from QCD (0)."""
    y_true = np.concatenate([np.zeros(len(qcd_scores)), np.ones(len(signal_scores))])
    y_score = np.concatenate([qcd_scores, signal_scores])
    return float(roc_auc_score(y_true, y_score))
