# Decision rule: rerun-certified explanations (confirmation test)

Written 2026-12-19, before the method was run on any app outside the pilot subset.
Already seen on ALL apps: pair counts, labels, dates, package and family counts, and how similar
the two runs' raw features are. Not seen outside the pilot: any model, explanation or
replication result from this method. (Gates 1 and 1b sampled from the same source datasets for
other questions, so these are held-out apps, not new data sources.)

## Claims

- **H1 (method):** the method keeps the share of reported features that fail to reappear in a real
  rerun at or below 10%, and reports clearly more reappearing features than simpler scores
  calibrated the same way.
- **H2 (synthetic tests mislead):** on KronoDroid, calibrating on synthetic noise instead of real
  reruns gives an error far above the 10% target. No such claim is made for CCCS, where the
  pilot showed little effect.

H1 and H2 get separate verdicts. Neither can rescue the other.

## Data

| Set | KronoDroid (sha256 first character) | Apps | Use |
|---|---|---|---|
| Pilot | 0-3 | 16,299 | Used already; debugging only |
| **Confirmation** | 4-b, package not in pilot | 24,892 | This test |
| Sealed | c-f, package not in pilot or confirmation | 10,762 | Time-adaptive step only; do not open |

- Package names are compared after trimming whitespace. The script must reproduce these counts.
- CCCS confirmation: Hash starting 8-f, same category in both runs, Zero_Day and No_Category
  removed: 8,790 apps, 157 families. Almost all of these families also occur in the pilot, so
  this tests new apps, not new families relative to the pilot.
- Run A (explained) / run B (rerun): real / emulator for KronoDroid, before / after reboot for CCCS.
  Wording in the paper: "re-execution in another environment", not "identical repeat".

## Fixed method

Same settings as `experiments/pilot_rerun/stress.py`
(sha256 20c0ab48007e2dc630f0c906ee75705206826832924fd4e36a6ce40806408316).

- 10 new seeds: 100-109. Splits 40/20/20/20: detector / predictor / calibration / test.
- Splits keep groups together: package (KronoDroid), category + family (CCCS).
- LightGBM detector, TreeSHAP, top 10 features by |SHAP| from run A. Same 90 KronoDroid and
  105 CCCS features as the pilot.
- A feature **reappears** if it is in run B's top 10 with the same sign, for the class
  predicted in run A.
- **Primary score: `learned-nosyn`**, the predictor that uses no synthetic noise.
  It matched the full predictor on KronoDroid and is simpler.
- Conformal risk control, target alpha = 0.10, as coded in `calibrate`.

Simple scores, all calibrated on real reruns: `magnitude`, `synthetic`, `feat-rate`, `rate*mag`.
The comparator is whichever has the highest 10-seed mean of reappearing features per app on the
confirmation data. This favours the comparator.

## H1: a dataset PASSES only if all four hold

| | Criterion | Threshold |
|---|---|---|
| C1 | Error: mean over test apps of the failing share (no features reported = 0) | 10-seed mean <= 0.10 and no seed > 0.13 |
| C2 | Reappearing features reported per app, vs the comparator | mean >= 1.25x, and higher in >= 9 of 10 seeds |
| C3 | Not empty | mean >= 1.0 reappearing feature per app, and <= 10% of apps with none reported |
| C4 | Not carried by inactive features: pooled failing share among reported features with value > 0 | mean <= 0.12 |

- **CONFIRMED:** both datasets pass.
- **PARTIAL:** exactly one passes. The paper claims the method for that dataset only and
  reports the other as a failure.
- **REJECTED:** neither passes. Return to the narrower paper; do not tune and retest on these apps.

## H2: KronoDroid only

Calibrate the `magnitude` score on reruns simulated with each of four noise types:

1. `jitter-0.3`: each value times lognormal(0, 0.3), rounded (pilot setting)
2. `jitter-1.0`: the same with sigma 1.0
3. `remove-20`: 20% of active features, at least one, set to 0
4. `marginal-20`: 20% of all features replaced by values from random detector-training apps (run A)

Measure the C1 error against the real rerun. A noise type **misleads** if its 10-seed mean error
is >= 0.20 (twice the target) and every seed is above 0.10.

- **SUPPORTED:** all four mislead.
- **LIMITED:** some do. The claim names only those types.
- **REJECTED:** none does.

Only `jitter-0.3` was piloted. The other three are included because Gate 1 showed that
conclusions can depend on the noise type.

## Reported, but cannot change a verdict

- alpha = 0.20; the full `learned` predictor; both values and per-seed results for every criterion
- Random app-level splits, which match the conformal exchangeability assumption more closely
- A logistic-regression predictor on feat-rate, |SHAP| and rank
- Results for correctly classified apps only, and with CCCS `Riskware/smsreg` removed (18% of its apps)
- KronoDroid without `nr_syscalls` (a total of the other counts)
- Swapped direction (explain run B, check in run A)

## Limits fixed in advance

- **Newer apps are not tested here.** The pilot error was 0.14 when training on 2008-2013 and
  testing on 2014-2020, so no claim of validity over time may be made from this test.
- The guarantee is an average over apps, not a promise for each app. With group splits it is
  checked empirically, since exchangeability may not hold exactly.
- Seeds reuse the same apps and are not independent samples, so no p-values are computed from them.
- Reappearing does not mean correct or causal. Faithfulness needs its own test.
- LightGBM and TreeSHAP only.

## Conduct

- Test the script on pilot apps first, then record its sha256 below. Run once on the confirmation set.
- After that, only crashes or a demonstrable departure from this document may be fixed. Log each
  fix below and keep the earlier output.
- No change to thresholds, seeds, features, scores or sets after the first confirmation result.

## Log

- 2026-12-19 15:52: scripts validated on pilot apps (same seeds reproduce the pilot's numbers) and frozen
  before the confirmation run.
  - run_confirm.py ea07205e44ae62eccaad9826ec647e5b2c51cb27fc145d1f7b92133870154ff4
  - analyse_confirm.py 035794b9d737cfd2dd67aaae767c2eecfd26dab5297055aaed94c3a2f9f03d6e
- Implementation detail fixed here: `marginal-20` draws each replaced feature from an independently
  chosen detector-training app.
- 2026-12-19: confirmation run completed once, no errors, script hashes unchanged.
  **H1 PARTIAL** (KronoDroid passes; CCCS fails C2: 1.35x but ahead in only 7 of 10 seeds).
  **H2 SUPPORTED** (all four noise types). Output: results/confirm_rerun/analysis.txt
