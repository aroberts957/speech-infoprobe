#!/usr/bin/env python
"""Run a layer-wise information profile over a directory of waveforms.

This is the script behind the README figure. It:

  1. extracts wav2vec2 / HuBERT hidden states for every layer,
  2. subsamples frames (k-NN estimators are O(N^2)-ish),
  3. computes coding rate, entropy, intrinsic dim and (optionally) MI with
     frame-level phone labels,
  4. dumps a JSON table and, if matplotlib is present, a PNG figure.

Labels, if given, are a .npy of integer phone ids aligned to the *first*
layer's frame rate (20 ms for wav2vec2-base).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import List

import numpy as np

from speech_infoprobe.analysis.layerwise import (
    layerwise_profile,
    reports_to_table,
)
from speech_infoprobe.features.extract import (
    SSLFeatureExtractor,
    subsample_frames,
)
from speech_infoprobe.utils.seed import seed_everything


def load_waveforms(wav_dir: str, sr: int) -> List[np.ndarray]:
    import soundfile as sf  # local import; not needed for the estimators

    waves = []
    for path in sorted(glob.glob(os.path.join(wav_dir, "*.wav"))):
        audio, file_sr = sf.read(path)
        if file_sr != sr:
            raise ValueError(f"{path}: expected {sr} Hz, got {file_sr}")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # downmix to mono
        waves.append(audio.astype(np.float32))
    return waves


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--model", default="facebook/wav2vec2-base-960h")
    ap.add_argument("--labels", default=None, help="optional .npy of phone ids")
    ap.add_argument("--max-frames", type=int, default=8000)
    ap.add_argument("--out", default="layerwise.json")
    ap.add_argument("--fig", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seed_everything(args.seed)

    extractor = SSLFeatureExtractor(args.model)
    waves = load_waveforms(args.wav_dir, extractor.target_sr)
    feats = extractor.extract(waves)

    labels = np.load(args.labels) if args.labels else None

    # subsample frames consistently across layers (same indices) so MI/ID are
    # comparable. We pick the indices from layer 0's length.
    n_total = next(iter(feats.features.values())).shape[0]
    rng = np.random.default_rng(args.seed)
    keep = (rng.choice(n_total, args.max_frames, replace=False)
            if n_total > args.max_frames else np.arange(n_total))

    sub = {li: x[keep] for li, x in feats.features.items()}
    sub_labels = labels[keep] if labels is not None else None

    def _progress(done, total):
        print(f"  layer {done}/{total}", flush=True)

    reports = layerwise_profile(sub, sub_labels, progress=_progress)
    table = reports_to_table(reports)

    with open(args.out, "w") as fh:
        json.dump(table, fh, indent=2)
    print(f"wrote {args.out}")

    if args.fig:
        from speech_infoprobe.analysis.plots import plot_information_profile

        ax = plot_information_profile(table)
        ax.figure.savefig(args.fig, dpi=150)
        print(f"wrote {args.fig}")


if __name__ == "__main__":
    main()
