# Gate 1 decision rule (written before the full run)

Question: do modality rankings of explanation stability change with the perturbation?

- Model: LightGBM. Seeds 42-46. Same apps in every modality (common-correct). TreeSHAP.
- Primary metric: chance-adjusted top-10 Jaccard. Secondary: top-5.
- Degenerate modalities (d < 2k) are excluded: KronoDroid K3 always, CCCS D3 at k=10.
- Effect: signed matched-pairs rank-biserial (rb), computed per seed. The seed is the unit.
- Type-agnostic operators: `swap` (k on->off and k off->on), `remove`, `add`,
  `marginal` (k random features redrawn from their training marginal).
- Strength matching: by count (k=1,2,3,5), by share of active features (5,10,20%),
  and by mean change in predicted probability (interpolated, per seed).
- `legacy` = the perturbation used in the submitted paper (type-dependent).

A modality pair is DECIDED in a condition if |mean rb| >= 0.20, the 95% t-interval over
seeds excludes 0, and all 5 seeds share the sign. Otherwise it is a TIE.

Per pair:
- REVERSAL_MATCHED: decided in opposite directions by two type-agnostic conditions.
- REVERSAL_LEGACY: legacy decided, and some type-agnostic condition decided oppositely.
- VANISHES: legacy decided, some type-agnostic condition is a tie, no reversal.
- ROBUST: same decided direction everywhere.

Gate passes if at least 2 dataset families (KronoDroid real+emu count as ONE) contain a
pair with a reversal of either kind (count- and share-matched conditions, k=10).
VANISHES is reported but does not count. Output-matched and top-5 results, binarised
controls and reseeding are secondary and do not decide the gate.
