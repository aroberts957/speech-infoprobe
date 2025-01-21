"""Mutual information estimators.

Three families are implemented here, with quite different trade-offs:

* :func:`ksg_mi` -- the Kraskov-Stoegbauer-Grassberger (KSG) k-nearest
  neighbour estimator. Non-parametric, low bias on smooth densities, but the
  variance blows up in high dimension. Good for d <= ~20.
* :func:`infonce_lower_bound` -- the InfoNCE / NCE bound. Cheap, differentiable,
  but capped at ``log(batch_size)``.
* :class:`MINE` -- the Mutual Information Neural Estimator (Belghazi et al.,
  2018). A Donsker-Varadhan bound optimised with a small critic network.

All estimators return *nats* unless ``base`` is given.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.special import digamma
from sklearn.neighbors import NearestNeighbors

import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return x


def ksg_mi(
    x: np.ndarray,
    y: np.ndarray,
    k: int = 3,
    base: Optional[float] = None,
    add_noise: bool = True,
    random_state: Optional[int] = None,
) -> float:
    r"""Estimate I(X; Y) with the KSG (algorithm 1) k-NN estimator.

    The estimate is

    .. math::

        \hat I(X;Y) = \psi(k) + \psi(N)
            - \langle \psi(n_x + 1) + \psi(n_y + 1) \rangle,

    where :math:`\psi` is the digamma function, :math:`N` the sample size and
    :math:`n_x, n_y` the per-point neighbour counts inside the Chebyshev ball
    of radius equal to the distance to the k-th joint neighbour.

    Parameters
    ----------
    x, y : array-like, shape (N, d_x) / (N, d_y)
    k : int
        Number of neighbours in the joint space.
    add_noise : bool
        Add tiny jitter to break ties / handle discrete-ish features. KSG is
        notoriously fragile when many points coincide.
    """
    x = _as_2d(x)
    y = _as_2d(y)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of samples")
    n = x.shape[0]
    if k >= n:
        raise ValueError("k must be smaller than the number of samples")

    rng = np.random.default_rng(random_state)
    if add_noise:
        # jitter scaled to feature magnitude; 1e-10 is the usual KSG choice.
        x = x + 1e-10 * np.std(x, axis=0, keepdims=True) * rng.standard_normal(x.shape)
        y = y + 1e-10 * np.std(y, axis=0, keepdims=True) * rng.standard_normal(y.shape)

    xy = np.hstack([x, y])

    # distance to k-th neighbour in joint space, Chebyshev (max) metric.
    nn_joint = NearestNeighbors(metric="chebyshev", n_neighbors=k + 1)
    nn_joint.fit(xy)
    radius, _ = nn_joint.kneighbors(xy)
    eps = radius[:, k]  # distance to the k-th neighbour (excluding self)

    nx = _count_within(x, eps)
    ny = _count_within(y, eps)

    mi = (
        digamma(k)
        + digamma(n)
        - np.mean(digamma(nx + 1.0) + digamma(ny + 1.0))
    )
    mi = max(mi, 0.0)  # MI is non-negative; clip estimator noise.
    if base is not None:
        mi /= math.log(base)
    return float(mi)


def _count_within(z: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Count neighbours strictly within ``eps`` (Chebyshev), excluding self."""
    nn = NearestNeighbors(metric="chebyshev")
    nn.fit(z)
    counts = np.empty(z.shape[0], dtype=np.float64)
    for i in range(z.shape[0]):
        # radius_neighbors includes the point itself, hence the -1.
        idx = nn.radius_neighbors(z[i : i + 1], radius=eps[i] - 1e-15,
                                  return_distance=False)[0]
        counts[i] = len(idx) - 1
    return counts


def infonce_lower_bound(scores: torch.Tensor) -> torch.Tensor:
    r"""InfoNCE lower bound on MI from a critic score matrix.

    ``scores[i, j]`` is the critic value :math:`f(x_i, y_j)`. The positive
    pairs are on the diagonal. The bound is

    .. math::

        I(X;Y) \ge \log K
            + \frac1K \sum_i \log \frac{e^{f(x_i,y_i)}}{\sum_j e^{f(x_i,y_j)}}.

    Note the :math:`\log K` ceiling: with a batch of ``K`` this can never
    report more than ``log K`` nats, so use a large batch for high-MI signals.
    """
    k = scores.shape[0]
    nll = F.cross_entropy(scores, torch.arange(k, device=scores.device))
    return math.log(k) - nll


class _Critic(nn.Module):
    """Separable-ish MLP critic; concatenates the two views then scores."""

    def __init__(self, x_dim: int, y_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + y_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, y], dim=-1)).squeeze(-1)


class MINE:
    """Mutual Information Neural Estimator (Donsker-Varadhan bound).

    Trains a critic ``T`` to maximise

    .. math::

        \\hat I = \\mathbb{E}_{p(x,y)}[T] - \\log \\mathbb{E}_{p(x)p(y)}[e^{T}].

    The second expectation is estimated by shuffling ``y`` within the batch.
    We use the biased-but-lower-variance gradient with an EMA correction on the
    log-partition term, as in the original paper (eq. 12).
    """

    def __init__(self, x_dim: int, y_dim: int, hidden: int = 256,
                 lr: float = 1e-4, ema_decay: float = 0.99,
                 device: str = "cpu"):
        self.device = torch.device(device)
        self.critic = _Critic(x_dim, y_dim, hidden).to(self.device)
        self.opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.ema_decay = ema_decay
        self._ema: Optional[torch.Tensor] = None

    def _dv_objective(self, x: torch.Tensor, y: torch.Tensor):
        t_joint = self.critic(x, y)
        perm = torch.randperm(y.shape[0], device=self.device)
        t_marg = self.critic(x, y[perm])
        log_mean_exp = torch.logsumexp(t_marg, dim=0) - math.log(t_marg.shape[0])
        mi = t_joint.mean() - log_mean_exp
        return mi, t_joint, t_marg

    def step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """One optimisation step; returns the current MI estimate (nats)."""
        x = x.to(self.device)
        y = y.to(self.device)
        t_joint = self.critic(x, y)
        perm = torch.randperm(y.shape[0], device=self.device)
        t_marg = self.critic(x, y[perm])

        exp_marg = torch.exp(t_marg)
        mean_exp = exp_marg.mean()
        if self._ema is None:
            self._ema = mean_exp.detach()
        else:
            self._ema = (self.ema_decay * self._ema
                         + (1 - self.ema_decay) * mean_exp.detach())

        # Unbiased-gradient surrogate: divide the partition gradient by the EMA.
        loss = -(t_joint.mean() - mean_exp / self._ema)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        with torch.no_grad():
            mi = (t_joint.mean()
                  - (torch.logsumexp(t_marg, 0) - math.log(t_marg.shape[0])))
        return float(mi.item())

    @torch.no_grad()
    def estimate(self, x: torch.Tensor, y: torch.Tensor) -> float:
        mi, _, _ = self._dv_objective(x.to(self.device), y.to(self.device))
        return float(mi.item())

    def fit(self, x: torch.Tensor, y: torch.Tensor, steps: int = 2000,
            batch_size: int = 256) -> float:
        n = x.shape[0]
        last = 0.0
        for _ in range(steps):
            idx = torch.randint(0, n, (batch_size,))
            last = self.step(x[idx], y[idx])
        return last
