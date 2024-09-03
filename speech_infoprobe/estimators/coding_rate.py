r"""Coding rate (MCR2-style log-det rate distortion).

.. math::

    R(Z, \epsilon) = \tfrac12 \log\det\!\Big(I + \frac{d}{N\epsilon^2} Z^\top Z\Big).

The MCR2 objective of Yu et al. (2020) maximises the difference between the rate
of the whole set and the mean rate of the class-conditional subsets.
"""

from __future__ import annotations

import numpy as np


def _logdet_rate(z: np.ndarray, eps: float) -> float:
    n, d = z.shape
    alpha = d / (n * eps ** 2)
    mat = np.eye(d) + alpha * (z.T @ z)
    return 0.5 * np.log(np.linalg.det(mat))


def coding_rate(z: np.ndarray, eps: float = 0.5) -> float:
    r"""Coding rate :math:`R(Z, \epsilon)` in nats."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError("z must be a 2-D (N, d) matrix")
    return float(_logdet_rate(z, eps))


def coding_rate_difference(z: np.ndarray, labels: np.ndarray,
                           eps: float = 0.5) -> float:
    r"""MCR2 objective :math:`\Delta R = R(Z) - R^c(Z)`."""
    z = np.asarray(z, dtype=np.float64)
    labels = np.asarray(labels)
    n = z.shape[0]
    r_all = _logdet_rate(z, eps)

    r_class = 0.0
    for c in np.unique(labels):
        zc = z[labels == c]
        if zc.shape[0] < 2:
            continue
        r_class += (zc.shape[0] / n) * _logdet_rate(zc, eps)
    return float(r_all - r_class)


def normalised_coding_rate(z: np.ndarray, eps: float = 0.5,
                           center: bool = True) -> float:
    """Coding rate divided by the ambient dimension -- a per-dim rate."""
    z = np.asarray(z, dtype=np.float64)
    if center:
        z = z - z.mean(axis=0, keepdims=True)
    return coding_rate(z, eps) / z.shape[1]
