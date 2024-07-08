# SpeechInfoProbe

Information-theoretic probing of self-supervised speech representations.

Work in progress. The goal is to measure — rather than train probes for — how
the information content of wav2vec 2.0 / HuBERT hidden states changes across
layers: mutual information, differential entropy, coding rate, intrinsic
dimension.

## Planned estimators

- [x] KSG k-NN mutual information
- [x] Kozachenko–Leonenko differential entropy
- [ ] MCR2 coding rate
- [ ] TwoNN / MLE intrinsic dimension
- [ ] MINE / InfoNCE
- [ ] layer-wise driver + plots

## Install

```bash
pip install -e .
```

MIT licensed.
