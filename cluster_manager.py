from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import config as cfg


@dataclass
class DensityResult:
    labels: List[str]  # density label per lane: low/medium/high
    raw_cluster_indices: List[int]  # original KMeans cluster index per lane


class ClusterManager:
    """
    Maintains an unsupervised clustering model (K-Means) for traffic density.

    Features per lane: [vehicle_count, occupancy_ratio]
    We rank clusters by average feature magnitude to map them to low/medium/high.
    """

    def __init__(self, k_clusters: int) -> None:
        self.k_clusters = k_clusters
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=k_clusters, n_init=10, random_state=42)
        self._is_fitted = False

    def _rank_clusters(self, centers_scaled: np.ndarray) -> List[int]:
        # centers are in scaled space; ranking by L2 norm is reasonable
        norms = np.linalg.norm(centers_scaled, axis=1)
        # Smaller norm -> lower density
        ranked_indices = list(np.argsort(norms))
        return ranked_indices

    def _labels_for_indices(self, indices: List[int]) -> List[str]:
        if self.k_clusters == 2:
            mapping = {indices[0]: "low", indices[1]: "high"}
        elif self.k_clusters == 3:
            mapping = {indices[0]: "low", indices[1]: "medium", indices[2]: "high"}
        else:
            # General case: map lowest to highest onto a gradient
            names = ["L1", "L2", "L3", "L4", "L5", "L6"]
            mapping = {idx: names[min(i, len(names) - 1)] for i, idx in enumerate(indices)}
        return [mapping[i] for i in range(self.k_clusters)]

    def fit_or_update(self, features: np.ndarray) -> None:
        """
        Fit scaler and kmeans for the first time; subsequently refit on a sliding window of features.
        features: shape (num_samples, 2)
        """
        if features.shape[0] < self.k_clusters:
            return
        X = self.scaler.fit_transform(features)
        self.kmeans.fit(X)
        self._is_fitted = True

    def predict_density(self, current_features: np.ndarray) -> DensityResult:
        if not self._is_fitted:
            # Before fit, fallback to simple rule based on vehicle_count only
            counts = current_features[:, 0]
            # Heuristics for 3 buckets
            thresholds = np.quantile(counts, [0.33, 0.66]) if counts.size > 2 else np.array([1.0, 2.0])
            labels: List[str] = []
            for c in counts:
                if c <= thresholds[0]:
                    labels.append("low")
                elif c <= thresholds[1]:
                    labels.append("medium")
                else:
                    labels.append("high")
            return DensityResult(labels=labels, raw_cluster_indices=[-1] * len(labels))

        X = self.scaler.transform(current_features)
        cluster_indices = self.kmeans.predict(X)
        ranked = self._rank_clusters(self.kmeans.cluster_centers_)
        cluster_index_to_label = self._labels_for_indices(ranked)
        labels = [cluster_index_to_label[idx] for idx in cluster_indices]
        return DensityResult(labels=labels, raw_cluster_indices=cluster_indices.tolist())

    def green_time_for_label(self, label: str) -> float:
        mult = cfg.DENSITY_MULTIPLIER.get(label, 1.0)
        duration = cfg.BASE_GREEN_TIME * mult
        duration = max(cfg.MIN_GREEN_TIME, min(cfg.MAX_GREEN_TIME, duration))
        return float(duration)


