# Robustness check: do correlated features explain the instability?

Written 2026-12-19, before running. A robustness check on KronoDroid confirmation apps **already used** in earlier tests, not fresh evidence.

**Question.** Correlated features can trade places in an explanation. Guerra-Manzanares et al. (2022) dropped features with |r| >= 0.80.
Do claims 1-4 survive the same filter?

**Filters** (fitted on PILOT apps only, both runs pooled; go through features in file order and drop one if |r| >= 0.80 with a kept one)
- `pearson`: raw counts, as in that paper. **Decides the verdict.**
- `spearman`: ranks; stricter for skewed counts. Reported beside it.
- `random`: the same number of features as `pearson` removed at random, redrawn per seed. Control for having fewer features.
- `all`: no filter, for reference.

**Setup.** LightGBM and MLP, seeds 600-609, code of `followup_rerun/run_followup.py` unchanged. Each must hold for BOTH detectors (seed means):
- R1 top-10 reappearance in the real rerun <= 60%, and at least 20 points below mild jitter (jitter-0.3)
- R2 calibrating size-ranked explanations on jitter-0.3 gives > 20% error (target 10%)
- R3 the method's mean error <= 10%
- R4 the method reports >= 1.5x the reappearing features of logistic regression

**Verdict.** ROBUST: all four under `pearson`. PARTLY: R1 holds, another fails. NOT ROBUST: R1 fails, and claim 1 must be rewritten.

**Also reported, no threshold.** Reappearance above chance (another app's rerun, same predicted class). And, with no features removed,
"lenient" reappearance: a feature also counts if any feature with |Spearman| >= 0.80 is in the rerun's top 10 with the sign expected from their
correlation; with its own chance level.

**Script hashes before the run** (smoke-tested on pilot apps, seed 0):

    e617fc78e5c0b2e1465499006a5431d9d640327d0b65beda5e8c1147e010f82e *experiments/correlated/analyse.py
    1a95e1912587d61eaea31e0bb50383336507ae8fbe65b0c72458bf6227a0bb80 *experiments/correlated/run.py
    5c7aa98f1ce0a86b0cf1d579f61dfe170ba58d2cb68bcae4310c359245acb3ec *experiments/followup_rerun/run_followup.py
    ea07205e44ae62eccaad9826ec647e5b2c51cb27fc145d1f7b92133870154ff4 *experiments/confirm_rerun/run_confirm.py

**Outcome (seeds 600-609):** ROBUST. All four criteria also hold under `spearman` and `random`. Hashes unchanged after the run.
