# Rerun-stable detector: development result

Pilot apps only, frozen version, seeds 30-39, run once. Targets: `experiments/stable_detector/DEV_BAR.md` (reference point amended after stage 2).

**4 of 5 targets met, so the version does NOT pass.** No confirmation rule was written.

| Target | Result | |
|---|---|---|
| D1 accuracy within 1.0 point of LightGBM | -1.8 points (83.4 vs 85.2), lower in 10/10 seeds | **missed** |
| D2 accuracy within 1.0 point of the same network unmatched | -0.7 | met |
| D3 above-chance agreement +0.10, 9/10 seeds | +0.118 (0.284 -> 0.403), 10/10 | met |
| D4 +0.05 over the better alternative | +0.091 over hidden-layer matching, 10/10 | met |
| D5 reappearing features beyond chance 1.25x | 1.29x (1.24 -> 1.59 per app) | met |

Against LightGBM with the same selection: agreement 0.403 vs 0.230, features beyond chance 1.59 vs 0.82 (1.95x), apps with none 7.7% vs 18.4%.

**Read with care**
- After selection the lead over hidden-layer matching is small: 1.59 vs 1.43 features (1.11x), higher in only 7 of 10 seeds.
- The top 10 has less influence on the output (0.75 vs 0.81 unmatched, 0.89 LightGBM).
- All seeds reuse the same pilot apps, also used for tuning. Two environments only, so this may be environment-invariance.
- Not tried after the freeze: anything. Stages and failures are in `dev/stage1-4`. The empty-trace reference failed and was replaced.
