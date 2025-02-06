r"""Representational similarity between layers (linear & kernel CKA).

Centered Kernel Alignment (Kornblith et al., 2019) is not an information
quantity, but it is a cheap, probe-free way to ask "have layers $\ell$ and
$\ell'$ converged to the same representation up to rotation / scaling". We use
it to annotate the layer-wise information curves: a plateau in $\Delta R$ that
coincides with CKA $\approx 1$ between adjacent layers usually means the encoder
has stopped reorganising.
"""

from __future__ import annotations

import numpy as np


def _center_gram(k: np.ndarray) -> np.ndarray:
    n = k.shape[0]
    h = np.eye(n) - np.ones((n, n)) / n
    return h @ k @ h


def _hsic(k: np.ndarray, l: np.ndarray) -> float:
    """Empirical HSIC with centered Gram matrices."""
    kc = _center_gram(k)
    lc = _center_gram(l)
    n = k.shape[0]
    return float(np.sum(kc * lc) / (n - 1) ** 2)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    r"""Linear CKA between two feature sets sharing the sample axis.

    .. math::

        \mathrm{CKA}(X, Y) =
            \frac{\lVert Y^\top X \rVert_F^2}
                 {\lVert X^\top X \rVert_F \, \lVert Y^\top Y \rVert_F}.

    Invariant to orthogonal transforms and isotropic scaling; in $[0, 1]$.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xty = x.T @ y
    num = np.sum(xty ** 2)
    den = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    if den == 0:
        return 0.0
    return float(num / den)


def rbf_kernel(x: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """Gaussian kernel Gram matrix; ``sigma`` defaults to the median heuristic."""
    x = np.asarray(x, dtype=np.float64)
    sq = np.sum(x ** 2, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2 * x @ x.T
    d2 = np.maximum(d2, 0.0)
    if sigma is None:
        med = np.median(d2[d2 > 0])
        sigma = np.sqrt(med / 2.0) if med > 0 else 1.0
    return np.exp(-d2 / (2 * sigma ** 2))


def kernel_cka(x: np.ndarray, y: np.ndarray,
               sigma: float | None = None) -> float:
    """RBF-kernel CKA -- catches nonlinear similarity linear CKA misses."""
    kx = rbf_kernel(x, sigma)
    ky = rbf_kernel(y, sigma)
    hsic_xy = _hsic(kx, ky)
    hsic_xx = _hsic(kx, kx)
    hsic_yy = _hsic(ky, ky)
    den = np.sqrt(hsic_xx * hsic_yy)
    if den == 0:
        return 0.0
    return float(hsic_xy / den)


def layer_cka_matrix(layer_features: dict, kernel: bool = False) -> np.ndarray:
    """Pairwise CKA across layers -> a (L, L) similarity matrix."""
    items = sorted(layer_features.items())
    layers = [x for _, x in items]
    n = len(layers)
    mat = np.eye(n)
    fn = kernel_cka if kernel else linear_cka
    for i in range(n):
        for j in range(i + 1, n):
            s = fn(layers[i], layers[j])
            mat[i, j] = mat[j, i] = s
    return mat
