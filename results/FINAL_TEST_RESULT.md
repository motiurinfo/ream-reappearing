# Final test: guarantee, number of pairs, rerun-stable detector

Run once, 2026-12-20, on the last unopened KronoDroid apps dated 2008-2013 (6,223 apps, 6,149 packages). Rules:
`experiments/guarantee/DECISION_RULE.md`, `experiments/stable_detector/DECISION_RULE.md`. All locked files had the same hashes before and after.
Both programs finished normally (exit 0). Raw output: `results/guarantee/confirm*`, `results/stable_detector/confirm*`.

## Guarantee: CONFIRMED. 500 pairs enough: YES.

| | LightGBM | Neural network |
|---|---|---|
| E1 `average`: mean error | 8.4% | 8.8% |
| E2 `explained`: error among explained / splits above 10% | 8.5% / 3.2% | 7.8% / 3.0% |
| E3 `explained`: packages without features / vs logistic regression | 5.6% / 7.7x | 47.0% (limit 50%) / 5.0x |
| P1 500 pairs, `average`: mean error / vs logistic regression | 8.1% / 1.45x | 8.3% / 1.58x |
| P2 500 pairs against 2,000 | 82% | 84% |

- Under `average`, error among explained packages is 12.2% for the neural network: that guarantee does not cover this quantity.
- "500 pairs" is for `average` only. With `explained`, 500 pairs leave 88% / 73% of packages without features, 2,000 leave 36% / 35%.

## Rerun-stable detector: CONFIRMED (S1-S5)

| | Result | 95% interval | Needed |
|---|---|---|---|
| S1 accuracy vs LightGBM | -1.31 points (90.4 vs 91.7) | -1.58 to -1.03 | >= -3.0 |
| S1 accuracy vs no matching | -0.57 | -0.74 to -0.40 | >= -1.0 |
| S2 agreement vs no matching | +0.159 (0.234 -> 0.393), 10/10 | 0.154 to 0.165 | >= 0.10 |
| S3 agreement vs best alternative (hidden layers) | +0.133 | 0.128 to 0.139 | >= 0.05 |
| S4 features beyond chance vs no matching | 1.63x, error 8.3% | 1.60 to 1.66 | >= 1.25x |
| Separate: features vs hidden-layer matching | 1.39x, 10/10, may be claimed | 1.36 to 1.41 | interval > 1 |
| Features vs LightGBM (no threshold) | 2.45x (1.78 vs 0.73 per app) | 2.38 to 2.51 | |

**Must be reported with it**
- Development missed its accuracy target (-1.8, limit 1.0); the 3.0 limit was set afterwards. This result would still miss 1.0.
- Influence of the top 10 falls to 0.68, from 0.83 without matching (LightGBM 0.82).
- The small rehearsal (5,632 training apps) failed S1-S4: many paired apps seem to be needed.
- Chance agreement also rises (0.24 -> 0.29): explanations become somewhat more generic. The measures above subtract it.
- One phone/emulator pair of environments: the gain may be invariance to the environment. Intervals cover test apps, not training apps.
- 2008-2013 apps only; no test under drift.
