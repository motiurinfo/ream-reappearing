# Stronger guarantee, and how many paired apps are needed

Written 2026-12-19, before opening the data. **Status: written and rehearsed on pilot apps. The confirmation has NOT been run.**

## Data

| Role | Apps |
|---|---|
| Train detector (60% of packages) and reappearance predictor (40%) | KronoDroid confirmation apps dated 2008-2013 (18,294; already used in earlier tests) |
| Calibrate and test | Unopened KronoDroid apps dated 2008-2013, minus the reserve. Split by package, half and half |
| Reserve, not touched | 2,000 packages in `reserved_for_repeat_runs.csv`, for the repeat-run study |

For the unopened apps, only identifiers, dates and labels have been read. Run A is the phone, run B the emulator. LightGBM and the neural network,
10 new seeds (700-709). 2014-2020 apps and CCCS are not used.

## What changes against the paper's method

1. **Limits fixed in advance:** 0, 0.005, ..., 1, instead of quantiles of the calibration scores.
2. **The unit is the package.** Losses are averaged within a package, and parts are random sets of packages, so calibration and test units are
   exchangeable by design.
3. **Two guarantees** at 10%:
   - `average`: conformal risk control. *Expected* package-average error <= 10%, silence counted as zero.
   - `explained` (new): learn-then-test with a betting test. With probability >= 90% over the calibration packages, error *among explained
     packages* (total error / total share explained) <= 10%. The order in which limits are tried comes from out-of-fold scores on the
     predictor's training apps. This one also assumes packages are independent draws from one population.

Both hold for new apps from the same population only. Neither holds under drift.

## Test 1: guarantee (detector trained on both runs; 200 random calibration/test splits per seed)

Each must hold for BOTH detectors, for the learned score:
- **E1** `average`: mean error <= 10%
- **E2** `explained`: mean error among explained <= 10%, and above 10% in at most 10% of splits
- **E3** `explained`: at most 50% of packages without features, and >= 1.5x the reappearing features of logistic regression with the same guarantee

CONFIRMED: E1-E3. VALID, LOW COVERAGE: E1 and E2 only. Otherwise NOT CONFIRMED.

The 200 splits reuse the same apps and test error is itself noisy, so the share in E2 describes the result. It is not a formal test of the theorem.

## Test 2: number of paired apps

The detector sees each training app in ONE environment only, so it needs no pairs. A detector trained on phone runs alone was rejected: on pilot apps
it is right only 48-49% of the time on the emulator. The budget (50, 100, 200, 500, 1,000, 2,000 pairs, one app per package, 10 draws per seed) comes
from the calibration half; half trains the predictor and half calibrates. `average` guarantee, both detectors:
- **P1** with 500 pairs: mean error <= 10% and >= 1.25x the reappearing features of logistic regression
- **P2** 500 pairs give >= 70% of the reappearing features obtained with 2,000

YES if both hold, otherwise NO. The whole curve is reported, also for `explained`, which pilot runs show needs far more pairs.

## Running it

    python experiments/guarantee/run.py sealed 700 10 results/guarantee/confirm
    python experiments/guarantee/analyse.py results/guarantee/confirm

One run. **These are the last unopened KronoDroid pairs.** If the rerun-stable detector is to be confirmed too, its rule must be written before this
command is run, so that both are tested in one opening.

## Rehearsal (pilot apps in the same roles, seeds 0-3): all criteria met

`explained`: error among explained 8.8% / 8.4%, above 10% in 8% / 3% of splits, no features for 5% / 33% of packages (LightGBM / neural network).
500 pairs give 84% / 83% of the features obtained with 2,000.

## Hashes before the run

    5ee6c536fc6fc811d56a29b0c5a2b12776ede287ba5e3df88e5505643b3ccaab *experiments/guarantee/core.py
    4ae21773458f79023d59e60c78196cff78e08e0050627169e38a72b647e49f5f *experiments/guarantee/run.py
    7d4eab97b68d7372ccc43418d5f352f8f30ea803eeab9cc8a7b736bcc3063ee8 *experiments/guarantee/analyse.py
    ce3915da3e1d6ba692fbee3f51bbb343b26e4d2048dc27727e5af38c30c15aa9 *experiments/guarantee/reserve.py
    8abaac86f3aa3412ebde4b8d3cdf83764465aeb94a44c2a18033826ad4e32f58 *experiments/guarantee/reserved_for_repeat_runs.csv
    5c7aa98f1ce0a86b0cf1d579f61dfe170ba58d2cb68bcae4310c359245acb3ec *experiments/followup_rerun/run_followup.py
    ea07205e44ae62eccaad9826ec647e5b2c51cb27fc145d1f7b92133870154ff4 *experiments/confirm_rerun/run_confirm.py
