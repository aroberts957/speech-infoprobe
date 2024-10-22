"""Layer-wise feature extraction from wav2vec 2.0 / HuBERT encoders.

Thin wrapper over HuggingFace ``transformers`` that returns the hidden states
of every transformer layer (plus the CNN feature projection as "layer 0"). The
heavy dependency is imported lazily so the estimators stay usable without
``transformers`` / ``torchaudio`` installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


@dataclass
class LayerFeatures:
    """Container for per-layer features extracted from one or more utterances.

    Attributes
    ----------
    features : dict[int, np.ndarray]
        Layer index -> array of shape (n_frames, hidden_dim).
    sample_rate : int
    model_name : str
    lengths : list[int]
        Per-utterance frame counts, so utterances can be split back out.
    """

    features: Dict[int, np.ndarray]
    sample_rate: int
    model_name: str
    lengths: List[int] = field(default_factory=list)

    @property
    def num_layers(self) -> int:
        return len(self.features)

    def layer(self, idx: int) -> np.ndarray:
        return self.features[idx]


class SSLFeatureExtractor:
    """Extract hidden states from a pretrained SSL speech model.

    Examples
    --------
    >>> ext = SSLFeatureExtractor("facebook/wav2vec2-base-960h")  # doctest: +SKIP
    >>> feats = ext.extract(waveforms)  # doctest: +SKIP
    >>> feats.layer(6).shape  # doctest: +SKIP
    (T, 768)
    """

    def __init__(self, model_name: str = "facebook/wav2vec2-base-960h",
                 device: str = "cpu", target_sr: int = 16000):
        self.model_name = model_name
        self.device = torch.device(device)
        self.target_sr = target_sr
        self._model = None
        self._processor = None

    def _lazy_load(self):
        if self._model is not None:
            return
        try:
            from transformers import AutoModel, AutoFeatureExtractor
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "feature extraction needs `transformers`; "
                "install with `pip install speech-infoprobe[features]`"
            ) from exc
        self._processor = AutoFeatureExtractor.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(
            self.model_name, output_hidden_states=True
        ).to(self.device)
        self._model.eval()

    @torch.no_grad()
    def extract(
        self,
        waveforms: Sequence[np.ndarray],
        layers: Optional[Sequence[int]] = None,
        pool: Optional[str] = None,
    ) -> LayerFeatures:
        """Run the encoder and collect hidden states.

        Parameters
        ----------
        waveforms : sequence of 1-D float arrays at ``target_sr``.
        layers : optional subset of layer indices to keep.
        pool : ``None`` (keep frames), ``"mean"`` or ``"max"`` (utterance-level).
        """
        self._lazy_load()
        per_layer: Dict[int, List[np.ndarray]] = {}
        lengths: List[int] = []

        for wav in waveforms:
            inputs = self._processor(
                wav, sampling_rate=self.target_sr, return_tensors="pt"
            ).input_values.to(self.device)
            out = self._model(inputs)
            hidden = out.hidden_states  # tuple: (L+1) x (1, T, H)

            chosen = range(len(hidden)) if layers is None else layers
            for li in chosen:
                h = hidden[li].squeeze(0).cpu().numpy()
                if pool == "mean":
                    h = h.mean(axis=0, keepdims=True)
                elif pool == "max":
                    h = h.max(axis=0, keepdims=True)
                per_layer.setdefault(li, []).append(h)
            lengths.append(hidden[0].shape[1])

        features = {li: np.concatenate(chunks, axis=0)
                    for li, chunks in per_layer.items()}
        return LayerFeatures(
            features=features,
            sample_rate=self.target_sr,
            model_name=self.model_name,
            lengths=lengths,
        )


def subsample_frames(x: np.ndarray, n: int,
                     random_state: Optional[int] = None) -> np.ndarray:
    """Randomly keep ``n`` frames -- k-NN estimators choke past ~20k points."""
    rng = np.random.default_rng(random_state)
    if x.shape[0] <= n:
        return x
    idx = rng.choice(x.shape[0], size=n, replace=False)
    return x[idx]
