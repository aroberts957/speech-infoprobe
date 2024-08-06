"""SpeechInfoProbe: information-theoretic probing of SSL speech representations.

Estimators for information-theoretic quantities (mutual information, entropy,
coding rate, intrinsic dimension) over self-supervised speech features.
"""

from .estimators.mi import ksg_mi
from .estimators.entropy import kozachenko_leonenko_entropy, gaussian_entropy
from .utils.seed import seed_everything

__version__ = "0.1.0"

__all__ = [
    "ksg_mi",
    "kozachenko_leonenko_entropy",
    "gaussian_entropy",
    "seed_everything",
    "__version__",
]
