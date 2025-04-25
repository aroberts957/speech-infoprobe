# SpeechInfoProbe

*Information-theoretic probing of self-supervised speech representations.*

SpeechInfoProbe is a small, dependency-light toolkit for **measuring** what
self-supervised (SSL) speech encoders — wav2vec 2.0, HuBERT, WavLM — store in
their hidden states, using estimators of information-theoretic and geometric
quantities rather than trained probes. The question it tries to answer is the
one I kept running into during my MSc work:

> *As audio flows up a transformer encoder, how does the **information** in the
> representation — about the signal, about phones, about itself — actually
> change layer by layer?*

Trained linear/MLP probes answer "is feature X linearly decodable", which
conflates the encoder with the probe's capacity. The quantities here are
(mostly) **probe-free**: mutual information, differential entropy, coding rate,
and intrinsic dimensionality estimated directly from frame features.

---

## Why information theory

Let $X$ be a random acoustic frame and $Z = f_\ell(X)$ its representation at
layer $\ell$. Two facts motivate the toolkit:

1. **Data-processing inequality.** For a feed-forward encoder
   $X \to Z_1 \to Z_2 \to \dots$, we have $I(X; Z_1) \ge I(X; Z_2) \ge \dots$.
   Information about the input can only be *destroyed* going up. So a rising
   $I(Z_\ell; Y)$ for some label $Y$ (phones, speaker) means the encoder is
   *re-organising* existing information into a more accessible form, not
   creating it.

2. **Geometry ↔ information.** For a Gaussian, differential entropy, the MCR2
   coding rate and the log-volume of the representation are the same object up
   to constants. Tracking all three (plus intrinsic dimension) gives a
   redundant, cross-checkable picture of how the representation manifold
   inflates and folds across depth.

The package therefore ships several **estimators of the same few quantities**,
on purpose: where a non-parametric k-NN estimate and a Gaussian plug-in
disagree, that gap is itself a (non-Gaussianity) signal.

---

## Quantities & estimators

| Quantity | Symbol | Estimator(s) | Module | Notes |
|---|---|---|---|---|
| Mutual information | $I(X;Y)$ | KSG (k-NN), InfoNCE, MINE | `estimators/mi.py` | KSG for $d\lesssim 20$; MINE for high-$d$ |
| Differential entropy | $h(X)$ | Kozachenko–Leonenko, Gaussian | `estimators/entropy.py` | KL is the marginal analogue of KSG |
| Coding rate | $R(Z,\epsilon)$ | log-det (MCR2) | `estimators/coding_rate.py` | rate–distortion at squared error $\epsilon^2$ |
| Coding-rate gain | $\Delta R$ | MCR2 objective | `estimators/coding_rate.py` | class separability |
| Intrinsic dimension | $d_\mathrm{int}$ | TwoNN, MLE (Levina–Bickel) | `estimators/intrinsic_dim.py` | nonlinear manifold dim |
| Effective dimension | $D_\mathrm{pr}$ | participation ratio | `estimators/intrinsic_dim.py` | linear / spectral |

### Mutual information

**KSG (Kraskov–Stögbauer–Grassberger).** For sample size $N$ and $k$ neighbours
in the joint space under the Chebyshev metric,

$$
\hat I(X;Y) = \psi(k) + \psi(N) - \big\langle \psi(n_x+1) + \psi(n_y+1) \big\rangle,
$$

where $\psi$ is the digamma function and $n_x, n_y$ count the points falling
inside the marginal $\epsilon_i$-balls set by the $k$-th joint neighbour. Low
bias on smooth densities, variance grows with dimension.

**InfoNCE.** Given a critic $f(x,y)$ and a batch of $K$ paired samples,

$$
I(X;Y) \;\ge\; \log K + \frac1K \sum_{i=1}^{K}
\log \frac{e^{f(x_i,y_i)}}{\sum_{j} e^{f(x_i,y_j)}} .
$$

Cheap and differentiable, but **capped at $\log K$** — useless for MI beyond a
few nats unless the batch is large.

**MINE.** A Donsker–Varadhan bound optimised with a small critic $T_\theta$:

$$
\hat I = \mathbb{E}_{p(x,y)}[T_\theta] - \log \mathbb{E}_{p(x)p(y)}\!\big[e^{T_\theta}\big],
$$

with the marginal expectation estimated by in-batch shuffling and the
log-partition term EMA-corrected (Belghazi et al., 2018, eq. 12) to debias the
gradient.

### Differential entropy

Kozachenko–Leonenko, the marginal counterpart of KSG:

$$
\hat h(X) = \psi(N) - \psi(k) + \log c_d + \frac{d}{N}\sum_{i=1}^{N}\log\varepsilon_i,
$$

$\varepsilon_i$ = distance to the $k$-th (Euclidean) neighbour, $c_d$ = volume
of the unit $d$-ball. A Gaussian plug-in
$h = \tfrac12\log\big((2\pi e)^d \det\Sigma\big)$ is provided as an upper-bound
reference.

### Coding rate (MCR2)

$$
R(Z,\epsilon) = \tfrac12 \log\det\!\Big(I + \tfrac{d}{N\epsilon^2} Z^\top Z\Big),
\qquad
\Delta R = R(Z,\epsilon) - \sum_j \tfrac{N_j}{N} R(Z_j,\epsilon),
$$

the second term summing class-conditional rates (Yu et al., 2020). $R$ is the
average code length to encode $Z$ up to distortion $\epsilon^2$; $\Delta R$ is
large when classes occupy near-orthogonal, individually compact subspaces.

### Intrinsic dimension

**TwoNN** (Facco et al., 2017) uses only $\mu_i = r_2(i)/r_1(i)$, the ratio of
the two nearest-neighbour distances, which is $\mathrm{Pareto}(d)$:
$\log(1-F(\mu)) = -d\log\mu$, so $d$ is a slope. **MLE** is the Levina–Bickel
local estimator averaged over a range of $k$. **Participation ratio**
$D_\mathrm{pr} = (\sum_i\lambda_i)^2 / \sum_i\lambda_i^2$ is the linear, spectral
counterpart — comparing $d_\mathrm{int}$ with $D_\mathrm{pr}$ exposes manifold
curvature.

---

## Install

```bash
git clone https://github.com/aroberts957/speech-infoprobe.git
cd speech-infoprobe
pip install -e .                 # estimators only
pip install -e ".[features]"     # + transformers/torchaudio for extraction
pip install -e ".[dev]"          # + pytest/black/flake8
```

The estimators depend only on numpy / scipy / scikit-learn / torch. The
`transformers` + `torchaudio` stack is an **optional** extra, imported lazily,
so you can probe your own feature dumps without it.

---

## Quickstart

### As a library

```python
import numpy as np
from speech_infoprobe import ksg_mi, twonn, coding_rate, seed_everything

seed_everything(0)
Z = np.load("layer6_features.npy")      # (n_frames, 768)
phones = np.load("layer6_phones.npy")   # (n_frames,) integer phone ids

print("intrinsic dim :", twonn(Z))
print("coding rate   :", coding_rate(Z - Z.mean(0), eps=0.5))
print("MI w/ phones  :", ksg_mi(Z, phones[:, None], k=5), "nats")
```

### From the CLI

```bash
speech-infoprobe mi   --x viewA.npy --y viewB.npy --k 5 --base 2
speech-infoprobe id   --x feats.npy --method twonn
speech-infoprobe rate --x feats.npy --eps 0.5
```

### Layer-wise profile

```bash
python scripts/run_layerwise_mi.py \
    --wav-dir data/dev-clean-wav \
    --model facebook/wav2vec2-base-960h \
    --labels data/dev_phones.npy \
    --max-frames 8000 \
    --out layerwise.json --fig profile.png
```

This extracts every transformer layer, subsamples a common set of frames, runs
the full estimator panel and writes a tidy JSON table (plus a normalised
overlay figure if matplotlib is present).

---

## Method notes & caveats

- **Subsample.** All k-NN estimators are roughly $O(N^2)$ in the neighbour
  search; 5k–10k frames is the sweet spot. More frames mostly buys you variance
  reduction, not bias.
- **Discrete features.** KSG/KL assume continuous densities. For k-means units
  use the dedicated `features/units.py` (unigram + bigram entropy) instead of
  forcing continuous estimators onto integers.
- **High dimension.** Do not trust KSG above ~20 dims. Either project
  (PCA / random projection) first, or switch to MINE and treat the number as a
  *lower bound*.
- **Centering.** Coding rate is reported on whatever you pass in; centre the
  features yourself if you want the rate of the centred distribution (the CLI
  and the layer-wise driver do).

---

## Calibration

`scripts/synthetic_demo.py` checks KSG and MINE against the closed form for a
correlated bivariate Gaussian, $I = -\tfrac12\log(1-\rho^2)$:

```
  rho     true      KSG     MINE
 0.20    0.021    0.019    0.024
 0.50    0.144    0.139    0.151
 0.80    0.511    0.498    0.482
 0.90    0.830    0.806    0.771
```

(MINE under-reports at high MI with a small critic — expected; raise
`hidden`/`steps`.) The intrinsic-dimension estimators are likewise unit-tested
against random linear subspaces of known rank in `tests/`.

---

## Repository layout

```
speech_infoprobe/
  estimators/        mi.py · entropy.py · coding_rate.py · intrinsic_dim.py
  features/          extract.py (SSL hidden states) · units.py (k-means units)
  analysis/          layerwise.py · plots.py
  utils/             seed.py
  cli.py
scripts/             run_layerwise_mi.py · synthetic_demo.py
tests/               test_mi.py · test_entropy.py · test_coding_rate.py · test_intrinsic_dim.py
```

---

## What's new

- **0.4 (Apr 2025)** — bias fix in the KL entropy estimator for small $N$;
  participation ratio; bigram conditional entropy for unit streams; calibration
  table in the README.
- **0.3 (Feb 2025)** — MINE estimator with EMA-debiased gradient; InfoNCE bound;
  layer-wise driver writes tidy JSON.
- **0.2 (Nov 2024)** — coding rate + MCR2 $\Delta R$; TwoNN / MLE intrinsic
  dimension; first plots.
- **0.1 (Sep 2024)** — KSG MI and Kozachenko–Leonenko entropy; CLI scaffold.

---

## Citing

If this is useful in your work, a citation is appreciated:

```bibtex
@misc{kong2025speechinfoprobe,
  title  = {Information Geometry of Self-Supervised Speech Representations:
            A Probe-Free Layer-wise Analysis},
  author = {Kong, Tai},
  year   = {2025},
  note   = {preprint},
  howpublished = {\url{https://github.com/aroberts957/speech-infoprobe}}
}
```

### References

- Kraskov, Stögbauer, Grassberger. *Estimating mutual information.* PRE, 2004.
- Kozachenko, Leonenko. *Sample estimate of the entropy of a random vector.* 1987.
- Belghazi et al. *MINE: Mutual Information Neural Estimation.* ICML 2018.
- van den Oord et al. *Representation Learning with Contrastive Predictive Coding.* 2018.
- Yu et al. *Learning Diverse and Discriminative Representations via MCR2.* NeurIPS 2020.
- Facco et al. *Estimating the intrinsic dimension of datasets by a minimal neighborhood information.* Sci. Rep. 2017.
- Levina, Bickel. *Maximum likelihood estimation of intrinsic dimension.* NeurIPS 2004.

---

## License

MIT © 2024–2025 Tai Kong. See [LICENSE](LICENSE).
