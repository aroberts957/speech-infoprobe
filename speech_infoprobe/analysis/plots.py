"""Matplotlib helpers for layer-wise information profiles.

Kept deliberately small and dependency-light. Every function returns the
``matplotlib`` Axes so callers can restyle / save as they like.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional plotting dependency
    plt = None


def _require_mpl():
    if plt is None:
        raise ImportError("plotting needs matplotlib; `pip install matplotlib`")


def plot_layer_curve(
    layers: Sequence[int],
    values: Sequence[float],
    ylabel: str,
    ax=None,
    label: Optional[str] = None,
    marker: str = "o",
):
    """Plot a single quantity against layer index."""
    _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(layers, values, marker=marker, label=label)
    ax.set_xlabel("encoder layer")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if label:
        ax.legend()
    return ax


def plot_information_profile(table: Dict[str, List[float]], keys=None,
                             normalise: bool = True):
    """Overlay several normalised estimator curves on one axis.

    Useful for the canonical "where does phonetic info peak" figure: MI with
    phone labels typically rises then falls across wav2vec2 layers, while the
    coding rate keeps climbing.
    """
    _require_mpl()
    if keys is None:
        keys = ["coding_rate", "kl_entropy", "twonn_id", "mi_with_labels"]
    layers = table["layer"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key in keys:
        if key not in table or any(v is None for v in table[key]):
            continue
        v = np.asarray(table[key], dtype=np.float64)
        if normalise and np.ptp(v) > 0:
            v = (v - v.min()) / np.ptp(v)
        ax.plot(layers, v, marker="o", label=key)
    ax.set_xlabel("encoder layer")
    ax.set_ylabel("normalised value" if normalise else "value")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return ax


def plot_mi_heatmap(mi_matrix: np.ndarray, ax=None,
                    xticklabels=None, yticklabels=None):
    """Heatmap of pairwise (e.g. layer-vs-layer) MI."""
    _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(mi_matrix, aspect="auto", cmap="magma")
    ax.figure.colorbar(im, ax=ax, label="MI (nats)")
    if xticklabels is not None:
        ax.set_xticks(range(len(xticklabels)))
        ax.set_xticklabels(xticklabels, rotation=90, fontsize=6)
    if yticklabels is not None:
        ax.set_yticks(range(len(yticklabels)))
        ax.set_yticklabels(yticklabels, fontsize=6)
    return ax
