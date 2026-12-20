# Decision rule: sealed test of time-adaptive calibration

Written 2026-12-19, before any model, explanation or replication result on the sealed apps.
Already seen for them: raw-feature similarity of the two runs (all apps together), and labels, dates and
package counts. **This test can be run once.** It is the last use of untouched KronoDroid pairs from 2014-2020.

## Claims

- **T1:** rerunning a random 20% of new apps and recalibrating on the latest 100 reruns keeps the average error on
  2014-2020 apps at or below 10%, where a fixed calibration from 2008-2013 does not.
- **T2:** under that same calibration, the learned predictor still reports clearly more reappearing features
  than simple scores.

No claim of a formal guarantee under drift, of control within every period, or of better explanations than a
fixed limit chosen in hindsight (the pilot showed they are about equal).

## Data

| Role | Apps | Number |
|---|---|---|
| Detector / predictor / starting calibration (50/25/25 random split) | KronoDroid confirmation set, 2008-2013 | 18,294 |
| Stream, in date order | KronoDroid sealed set, 2014-2020 | 2,343 (2,020 malware, 323 benign; 2,255 packages) |

- Set definitions as in `../confirm_rerun/DECISION_RULE.md`. No package is shared between the two roles.
- Date = `HighestModDate` of the real-device record; ties keep file order. Dates can be wrong or faked, and the
  order approximates arrival only.
- The 8,253 sealed apps from 2008-2013 stay closed. CCCS and CICMalDroid are not used.
- **Known difference:** malware is 25% of the training period and 86% of the stream (70% in the pilot stream).
  Drift here therefore mixes new apps with a changed malware share.

## Fixed method

- 10 seeds, 300-309. A seed sets the training split, the models and the random reruns. The stream is the same.
- Detectors: LightGBM + TreeSHAP and MLP + Integrated Gradients decide the verdicts. Random forest, seeds 300-304, is reported only.
- Features, "reappears", predictor settings and the conformal step are as in the earlier rules (`learned-nosyn`, alpha = 0.10).
- Each new app is rerun with probability 0.20, independently. Its result is used from the next app on.
- The window holds 100 apps. It starts with 100 random starting-calibration apps; each rerun replaces the oldest entry.
- The detector and predictor are not updated. No malware label from the stream is used except to report accuracy.
- **All results are computed on the apps that were not rerun.**
- Simple scores, given the same reruns and window: `magnitude`, `feat-rate`, `rate*mag`, `logistic`. The comparator is
  the one with the highest 10-seed mean of reappearing features per app.
- `fixed` = the same predictor with the starting calibration (all starting-calibration apps), never updated.

## T1, per detector

| | Criterion | Threshold | Pilot: LightGBM / MLP |
|---|---|---|---|
| A1 | Adaptive error | 10-seed mean <= 0.10, no seed > 0.13 | 0.087 / 0.094 |
| A2 | There is a problem, and it is reduced | fixed mean > 0.10; adaptive lower in >= 9 of 10 seeds | 0.139 / 0.144 |
| A3 | Error over time: worst of 5 equal, consecutive parts of the stream | 10-seed mean <= 0.15 | 0.115 / 0.126 |
| A4 | Still useful | >= 1.0 reappearing feature per app and <= 20% of apps with none reported | 1.7, 10% / 1.3, 33% |

- **PASS:** A1-A4 all hold.
- **PASS WITH LOWER COVERAGE:** only the empty-app part of A4 fails, and it is <= 40%. The share must be
  stated with the result. The pilot makes this the likely outcome for the MLP.
- **NOT NEEDED:** fixed mean <= 0.10. The test then says nothing about adaptation, and this is reported as such.
- **FAIL:** anything else.

Overall T1: **CONFIRMED** if both detectors pass (either kind), **PARTIAL** if exactly one does, otherwise **REJECTED**.

## T2, per detector

Reappearing features per app, learned vs comparator: mean >= 1.25x, and higher in >= 9 of 10 seeds.
Pilot: 1.7x / 2.0x. Overall: both detectors, one, or neither. T2 cannot rescue T1.

## Active features

The earlier rules limited the failing share among active features to 0.12. The pilot values here are 0.12-0.14, so it
is not part of T1. It gets its own statement instead: the paper may say that error is controlled for active
features on newer apps **only** for a detector whose 10-seed mean is <= 0.12. Otherwise it must give the number and
say that this is not controlled.

## Reported, but cannot change a verdict

- Error, coverage and number of apps per year; detector accuracy on the stream; error for malware and benign apps separately
- 95% interval for the adaptive and fixed error, resampling stream packages (seed-averaged loss per app)
- 10% reruns; windows of 50 and 200; calibration on new reruns only
- The correctness ratios from `../followup_rerun` on the stream

## Limits fixed in advance

- All seeds share one stream, so agreement across seeds is not independent evidence. The package
  interval shows the uncertainty from the apps themselves.
- Rerun results are assumed to be available at once. A real deployment would have a delay.
- One dataset and one device/emulator pair. "Rerun" means re-execution in the other environment.

## If it fails

Report the failure and state that the method is validated only for apps from the same period as its
calibration. Do not tune and retest on these apps.

## Conduct

- Check the scripts on pilot apps with the same roles (train on 2008-2013, stream 2014-2020), then record their
  sha256 below before opening the sealed set.
- The script must reproduce the counts above and stop if they differ.
- One run. Afterwards only crashes or a demonstrable departure from this document may be fixed; log each fix and
  keep the earlier output.

## Log

- 2026-12-19 18:29: scripts checked on pilot apps and frozen before opening the sealed set.
  - sealed_time/run_sealed.py 43149413db9cf36398eca1478fe191eb7a9ec7071731132874ceaf884355a382
  - sealed_time/analyse_sealed.py 7d516bd4a957a0031d16c232becd3f9dda3345d65afc45481957e6aad0f994ba
  - dev_v2/dev.py b812bfefe0eabdf258992ceb5f4e36da284a23dfbafe81e4da9b8a6bf66d7c4c
  - followup_rerun/run_followup.py 5c7aa98f1ce0a86b0cf1d579f61dfe170ba58d2cb68bcae4310c359245acb3ec
  - confirm_rerun/run_confirm.py ea07205e44ae62eccaad9826ec647e5b2c51cb27fc145d1f7b92133870154ff4
- 2026-12-19: sealed test run once, no errors (results/sealed_time/analysis.txt).
  - **T1 CONFIRMED**: both detectors PASS WITH LOWER COVERAGE (empty: LightGBM 35.8%, MLP 37.6%).
  - **T2: BOTH DETECTORS**.
  - Active-feature error: LightGBM 0.126 (not controlled, must be stated), MLP 0.118 (may be claimed).
  - Post hoc check, outside the rule: error among apps that did receive an explanation (posthoc.py). Verdicts unchanged.
- 2026-12-19: report-only random forest (5 seeds) completed; see results/sealed_time/analysis_with_rf.txt
