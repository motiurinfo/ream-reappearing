# Gate 1b decision rule (written before any seed 47-51 run)

Hypothesis (suggested by exploratory Gate 1 output, seeds 42-46): modality gaps in
explanation stability largely disappear when perturbations are matched by how much they
change the detector's OUTPUT, rather than by number or share of features.

- LightGBM, new seeds 47-51, 150 common-correct apps per seed, 3 repetitions.
  New seeds mean new splits, models and perturbations, but the same source datasets.
- Operators: swap, remove, add, marginal. Count grid from 1 up to the feature count.
- Primary metric: chance-adjusted top-10 Jaccard. Primary pairs: K1-K2 (real, emu),
  M1-M2, M1-M3, M2-M3, D1-D2. (D3 is excluded: d < 2k.)
- Output change: mean |change in predicted probability of the true class|. Targets 0.03,
  0.05, 0.10. Stability is interpolated per seed, linearly in log output change.
- A CELL = pair x operator x target. It is testable only if both modalities' curves
  bracket the target in all 5 seeds (no extrapolation).
- EQUIVALENT cell: 90% t-interval over seeds of the gap lies within +/-0.05 (TOST).
  Non-significance alone does NOT count as "no gap".
- Comparison gap: mean |gap| for count-matched (k=1,2,3,5) and share-matched (5,10,20%)
  settings, restricted to settings whose pair-average output change is in [0.03, 0.10],
  so all three matchings are compared in the same regime.

A family HOLDS if it has >= 4 testable cells, >= 2/3 of them are equivalent, and its mean
|gap| under output matching is at most half of BOTH the count- and share-matched values.

- CONFIRMED: KronoDroid and at least one other family hold.
- PARTIAL: exactly one family holds.
- REJECTED: none holds, or fewer than 2 families are testable.

Secondary (cannot change the verdict): matching on |change in log-odds|.
