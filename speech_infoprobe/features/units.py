"""Discrete acoustic units via k-means over SSL features.

Standard recipe from the textless-NLP line of work: fit k-means on a layer's
frame features, then quantise each frame to its nearest centroid. The resulting
integer stream is what entropy / MI over *discrete* units operates on.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.cluster import MiniBatchKMeans


class DiscreteUnitModel:
    """k-means quantiser over speech features.

    Parameters
    ----------
    n_units : int
        Codebook size (typical: 50, 100, 200, 500).
    """

    def __init__(self, n_units: int = 100, random_state: Optional[int] = None,
                 batch_size: int = 10000):
        self.n_units = n_units
        self.km = MiniBatchKMeans(
            n_clusters=n_units,
            random_state=random_state,
            batch_size=batch_size,
            n_init="auto",
            max_no_improvement=20,
        )
        self._fitted = False

    def fit(self, features: np.ndarray) -> "DiscreteUnitModel":
        self.km.fit(np.asarray(features, dtype=np.float64))
        self._fitted = True
        return self

    def encode(self, features: np.ndarray) -> np.ndarray:
        """Map frames to unit ids (shape (N,))."""
        if not self._fitted:
            raise RuntimeError("call fit() before encode()")
        return self.km.predict(np.asarray(features, dtype=np.float64))

    @property
    def centroids(self) -> np.ndarray:
        return self.km.cluster_centers_

