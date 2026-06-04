# Diffusion Models Preferentially Memorize Prototypical Examples

> *or: Why Does My Diffusion Model Love Slop?*

**Marta Aparicio Rodriguez, Anastasia Borovykh, Grigorios A. Pavliotis, Daniel J. Korchinski**
Proceedings of ICML 2026, PMLR 306.

---

## Paper

| Resource | Link |
|---|---|
| arXiv preprint | [arXiv:2605.30642](https://arxiv.org/abs/2605.30642) |
| Official code | [martaaparod/memorization-in-diffusion-models](https://github.com/martaaparod/memorization-in-diffusion-models) |

---

## One-line summary

Diffusion models memorize **common/prototypical** examples before rare ones — even in fully deduplicated datasets — because shared sub-features accumulate consistent gradient signal. Stopping early to avoid memorization lands the model in a "slop"-generating regime where the most frequent training patterns are overproduced.

---

## Motivation

Open [motivation.html](motivation.html) in a browser for a visual walkthrough of why this paper exists: the problem, the competing hypotheses, the key contribution, and the practical stakes.

---

## Key findings

- **Common data memorized first.** Log-likelihood of a training sample negatively correlates with its time to memorization — typicality predicts early memorization.
- **Memorization proceeds in stages.** Common sub-features are absorbed before full samples are copied (partial memorization).
- **Deduplication is not sufficient.** Even when the training set contains only unique samples, prototypical examples are still preferentially memorized.
- **Fat-tailed datasets delay memorization.** More diverse datasets — where rare samples are proportionally more common — are structurally harder for models to memorize.
- **Early stopping produces "slop".** Halting in the partial-memorization regime biases the model toward overproducing the most frequent training features.
- **Class-level diversity matters more than leaf-level diversity.** Rarity introduced at more abstract levels of the data hierarchy has a stronger protective effect.

---

## Method

The paper uses the **Random Hierarchy Model (RHM)** — a synthetic, hierarchically compositional data generator — to control rarity exactly via a Zipf distribution. This sidesteps the ambiguity of measuring rarity in real data.

A new partial-memorization estimator **λ** (Definition 3.2) detects sub-feature copying before any full sample is reproduced:

```
λ = (N_c - N_g · f(v', m')) / (N_g · (1 - f(v', m')))
```

where `N_c` is observed copies, `N_g` is generated tuples, and `f(v', m')` is the fair-sampling baseline.

Synthetic findings are validated on **CelebA** (64×64 DDPMs), using an Ising model fitted via pseudolikelihood logistic regression to assign likelihoods to real images.

---

## Replicability notes

- **Compute:** Main experiments use N=20,000 synthetic strings; the 4096-width model (409M params) trains up to ~100,000 epochs. Many configurations swept (ℓ_z, α, model width).
- **Real-data pipeline:** CelebA experiments require FID (Inception-v3), a fine-tuned ConvNeXt-nano V2 multi-label classifier, and Ising model fitting.
- **No GPU hours reported** in the paper.
