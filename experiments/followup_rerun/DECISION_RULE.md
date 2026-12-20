# Decision rule: second detector and correctness tests

Written 2026-12-19, after pilot runs (seeds 0-2, pilot apps) and before any confirmation-set run
of these two tests.

## What this can and cannot show

- It uses the **same confirmation apps** as `../confirm_rerun` (24,892 KronoDroid, 8,790 CCCS).
  Those apps were already used to test LightGBM, so this is not a test on fresh apps. No neural-network
  or correctness result has been computed on them. The sealed set stays closed.
- KronoDroid decides the verdicts. CCCS already failed the first confirmation, so it is reported only.
- 10 new seeds, 200-209. Splits, features, the definition of "reappears", predictor and conformal step are as
  in the first rule.

## Detectors

- **MLP (decides the verdict):** scikit-learn ReLU network, 64-32 units, on log1p and standardised inputs, with
  Integrated Gradients from the training mean (32 steps). Different model type and different explainer.
- **LightGBM + TreeSHAP:** correctness test only. Its selection results here are not a second confirmation.
- **Random forest (LightGBM `rf` mode) + TreeSHAP:** reported only, KronoDroid, seeds 200-204 (slow).

## Test 1: does the method carry over to the MLP? (KronoDroid)

Same C1-C4 thresholds as the first rule, with one stricter change: the logistic predictor now
counts as a simple comparator.

- C1: mean failing share <= 0.10, no seed > 0.13
- C2: >= 1.25x the best comparator's reappearing features, ahead in >= 9 of 10 seeds
- C3: >= 1.0 reappearing feature per app, and <= 10% of apps with none reported
- C4: pooled failing share among active features <= 0.12

Verdict:
- **CARRIES OVER:** all four pass.
- **CARRIES OVER WITH LOWER COVERAGE:** only the empty-app part of C3 fails, and it is <= 30%. The paper
  must state the empty share wherever it states this result.
- **DOES NOT CARRY OVER:** anything else.

The pilot had 21% empty apps for the MLP, so the first outcome is unlikely. The middle outcome was
added after seeing that; the original 10% limit is kept rather than loosened.

**Synthetic tests mislead, MLP:** same rule as H2 (mean error >= 0.20, every seed > 0.10; four noise types).
SUPPORTED / LIMITED / REJECTED. The pilot suggests LIMITED.

## Test 2: do the kept features drive the decision? (KronoDroid, LightGBM and MLP separately)

For each test app with at least one kept feature (n = number kept), replace a set of features with the values
of a random detector-training app from the same environment, 10 draws. Effect = |mean change in log-odds of the predicted class|.
Features are always chosen from the explained run (A). Effects are measured in run A and in the rerun (B).

| | Criterion (ratios of mean effects) | Threshold |
|---|---|---|
| F1 | kept vs n random features from outside the top 10, matched on active/inactive, in A and in B | mean >= 3x in both, every seed >= 2x |
| F2 | kept vs the n largest by attribution, **in the rerun** | mean >= 1.00x, no seed < 0.90x |
| F3 | kept vs the n largest by attribution, in the explained run (cost of being selective) | mean >= 0.50x |
| F4 | kept vs the n strongest dropped top-10 features, **in the rerun** (apps with n available) | mean >= 1.5x, every seed > 1x |

- **SUPPORTED** for a detector if all four hold. Overall: both detectors, one, or neither.
- The wording allowed is "features that drive the detector's decision", not "true malicious behaviour".
- Replacing a feature set can create unrealistic apps (for example, the syscall total is not recomputed).

## Conduct

Same as the first rule: frozen scripts, one run, only crash fixes, all logged.

## Log

- 2026-12-19 17:04: frozen before the confirmation-set run.
  - run_followup.py 5c7aa98f1ce0a86b0cf1d579f61dfe170ba58d2cb68bcae4310c359245acb3ec
  - analyse_followup.py 4e6496ec818d3ac5f54c75cda316e0f6ad8d63bd6de046f8cc02f39941125187
  - ../confirm_rerun/run_confirm.py ea07205e44ae62eccaad9826ec647e5b2c51cb27fc145d1f7b92133870154ff4 (imported, unchanged)
- 2026-12-19: deciding runs completed once, no errors, script hashes unchanged (results/followup_rerun/analysis.txt).
  - Test 1: **CARRIES OVER WITH LOWER COVERAGE** (MLP, 15.4% of apps with nothing reported).
  - Synthetic tests mislead, MLP: **SUPPORTED** (all four noise types).
  - Test 2: **ONE DETECTOR**. MLP supported; LightGBM not supported (F3 = 0.477, needed 0.50; F1, F2, F4 pass).
- 2026-12-19: report-only random forest (5 seeds) completed; see results/followup_rerun/analysis_with_rf.txt
