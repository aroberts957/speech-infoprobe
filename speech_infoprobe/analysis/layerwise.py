"""Layer-wise information profiles.

Given per-layer features (and optional labels, e.g. forced-aligned phones), run
the estimators across layers and assemble a tidy table. This is the workhorse
behind the "information per layer" curves in the README.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from ..estimators.coding_rate import coding_rate, normalised_coding_rate
from ..estimators.entropy import kozachenko_leonenko_entropy, gaussian_entropy
from ..estimators.intrinsic_dim import twonn, mle_id, participation_ratio
from ..estimators.mi import ksg_mi


@dataclass
class LayerReport:
    """One row of a layer-wise analysis."""

    layer: int
    coding_rate: float
    norm_coding_rate: float
    kl_entropy: float
    gaussian_entropy: float
    twonn_id: float
    mle_id: float
    participation_ratio: float
    mi_with_labels: Optional[float] = None

    def as_dict(self) -> Dict[str, float]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _one_hot(labels: np.ndarray) -> np.ndarray:
    classes = np.unique(labels)
    table = {c: i for i, c in enumerate(classes)}
    out = np.zeros((labels.shape[0], len(classes)))
    for i, l in enumerate(labels):
        out[i, table[l]] = 1.0
    return out


def analyse_layer(
    features: np.ndarray,
    labels: Optional[np.ndarray] = None,
    layer_index: int = 0,
    eps: float = 0.5,
    k: int = 3,
) -> LayerReport:
    """Compute the full estimator panel for a single layer's features."""
    feats = np.asarray(features, dtype=np.float64)
    centred = feats - feats.mean(axis=0, keepdims=True)

    mi = None
    if labels is not None:
        # MI(features; label) -- KSG on continuous features vs one-hot label.
        # one-hot is degenerate for KSG, so we use the label integer code with
        # tiny jitter; fine for a relative layer comparison.
        y = labels.astype(np.float64)[:, None]
        mi = ksg_mi(feats, y, k=k)

    return LayerReport(
        layer=layer_index,
        coding_rate=coding_rate(centred, eps),
        norm_coding_rate=normalised_coding_rate(centred, eps, center=False),
        kl_entropy=kozachenko_leonenko_entropy(feats, k=k),
        gaussian_entropy=gaussian_entropy(feats),
        twonn_id=twonn(feats),
        mle_id=mle_id(feats),
        participation_ratio=participation_ratio(feats),
        mi_with_labels=mi,
    )


def layerwise_profile(
    layer_features: Dict[int, np.ndarray],
    labels: Optional[np.ndarray] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    **kwargs,
) -> List[LayerReport]:
    """Run :func:`analyse_layer` over every provided layer, sorted by index."""
    reports: List[LayerReport] = []
    items = sorted(layer_features.items())
    for n, (idx, feats) in enumerate(items):
        reports.append(analyse_layer(feats, labels, layer_index=idx, **kwargs))
        if progress is not None:
            progress(n + 1, len(items))
    return reports


def reports_to_table(reports: List[LayerReport]) -> Dict[str, List[float]]:
    """Transpose a list of reports into column-oriented arrays for plotting."""
    if not reports:
        return {}
    keys = list(reports[0].as_dict().keys())
    return {key: [r.as_dict()[key] for r in reports] for key in keys}


def conditional_unit_entropy(units: np.ndarray, n_units: int) -> float:
    r"""First-order (bigram) conditional entropy H(u_t | u_{t-1}) of a unit stream.

    Captures temporal redundancy the unigram entropy misses. Computed from the
    empirical transition matrix.
    """
    import math

    trans = np.zeros((n_units, n_units), dtype=np.float64)
    for a, b in zip(units[:-1], units[1:]):
        trans[a, b] += 1.0
    row_sums = trans.sum(axis=1, keepdims=True)
    state_prob = row_sums.squeeze() / max(row_sums.sum(), 1.0)

    h = 0.0
    for i in range(n_units):
        if row_sums[i] == 0:
            continue
        p = trans[i] / row_sums[i]
        p = p[p > 0]
        h += state_prob[i] * float(-np.sum(p * np.log(p)))
    return h
