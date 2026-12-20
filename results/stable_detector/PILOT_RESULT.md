# Rerun-stable detector: pilot result

Pilot apps only. Exploratory. Bar: `experiments/stable_detector/PILOT_BAR.md`.

**GO for `cosine`** (seeds 0-4, strength chosen on the calibration part): above-chance agreement +0.148 (higher in 5/5 seeds), accuracy -0.7 points,
features reappearing beyond chance 1.95x, output influence 1.15x. The main candidate `contrast` missed the bar (+0.076; 1.17x), `logit` too
(+0.024), `swap` lost too much accuracy.

**Controls** (added after seeing that result; new seeds 10-14, means):

| Detector | Accuracy | Top 10 reappears | Chance | Above chance | Above chance, calls the app made | Reported features beyond chance (all / calls made) |
|---|---|---|---|---|---|---|
| plain | 83.2 | 38.9 | 19.0 | 0.25 | 0.26 | 1.19 / 0.85 |
| cosine 0.1, real reruns | 82.8 | 54.9 | 28.9 | 0.37 | 0.36 | 2.17 / 1.21 |
| cosine 0.5, real reruns | 82.1 | 59.4 | 32.3 | 0.40 | 0.36 | 2.36 / 1.14 |
| best synthetic copy (jitter 1.0, strength 0.5 or 2) | 82.6 / 82.1 | 47.9 / 56.6 | 27.4 / 38.8 | 0.28 / 0.30 | 0.29 / 0.31 | 1.74, 1.62 / 0.85, 0.70 |
| other app, same label (0.5) | 81.2 | 64.0 | 57.4 | 0.15 | 0.13 | 0.55 / 0.24 |
| weight decay 0.01 | 81.6 | 42.0 | 20.0 | 0.28 | 0.28 | 1.35 / 0.91 |

So the gain needs real reruns of the same app. Weak points:
- Part of the gain is fewer, more generic reasons: chance rises from 19% to 29-32%, the effective number of features falls from 20 to 8-14.
- More of the top 10 are calls the app did NOT make (35% -> 48-54%). For calls it made, the gain is smaller: 1.3-1.4x.
- Every network is about 2.5-4 points less accurate than LightGBM on pilot apps. Whether the idea carries over to trees is untested.
- The loss is not new (cosine between attributions: Wang and Kong, NeurIPS 2022, with artificial perturbations). The possible novelty is
  the real rerun as the partner, and the evidence that artificial partners do worse.
- Two environments again: this may teach environment-invariance rather than run-to-run stability.

**Closest prior idea as a baseline** (seeds 10-14, added last). Kaya et al. (SaTML 2025) pull the *embeddings* of two traces of one sample together
(read from a summary of their Section VII-D; check the paper). Done here on the last hidden layer at strengths 0.1 / 0.5 / 2: above-chance agreement
0.26 / 0.27 / 0.28 against 0.25 for plain and 0.40 for cosine 0.5; beyond chance 1.22-1.29 features against 2.36; for calls made 0.90-0.94 against 1.14.
Matching explanations does much more than matching hidden layers.
