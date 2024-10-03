"""SpeechInfoProbe: information-theoretic probing of SSL speech representations.

Estimators for information-theoretic quantities (mutual information, entropy,
coding rate, intrinsic dimension) over self-supervised speech features.
"""

from .estimators.mi import ksg_mi
from .estimators.entropy import kozachenko_leonenko_entropy, gaussian_entropy
from .estimators.coding_rate import coding_rate, coding_rate_difference
from .estimators.intrinsic_dim import twonn, mle_id, participation_ratio
from .utils.seed import seed_everything

__version__ = "0.3.0"

__all__ = [
    "ksg_mi",
    "kozachenko_leonenko_entropy",
    "gaussian_entropy",
    "coding_rate",
    "coding_rate_difference",
    "twonn",
    "mle_id",
    "participation_ratio",
    "seed_everything",
    "__version__",
]
