# Rule firing: do rules written from an explanation still match in the other environment?

Written 2026-12-20, before the analysis was run. The confirmation apps were already used in
earlier tests, so this is an added analysis, not a sealed test. Its criteria are fixed here
so that the result cannot be chosen afterwards.

## Question

An analyst who reads an explanation may turn it into a rule. Does a rule written from the
phone run still match the same app when it runs on the emulator? And does using only the
features our filter reports change this, compared with the full top-10 list and with a
list of the same length chosen by attribution size?

## Data and setup

- KronoDroid confirmation apps (24,892), the same 40/20/20/20 package split as the method
  test (train / predictor / calibration / test).
- Detectors: LightGBM (TreeSHAP) and the neural network (Integrated Gradients), trained on
  both runs, as in the method test.
- Filter: the average-error filter with target 10%, as in Figure 1.
- 10 new seeds: 900-909.

## The rule

For each test app that is malware and is called malware in run A (phone):

- The **rule features** are the shown features whose attribution supports the malware
  verdict (positive attribution).
- For a rule feature with phone count `v`, the condition is:
  - `v = 0`: the feature is still absent (count 0);
  - `v > 0`: the count is between `v/2` and `2v`.
- The rule **fires** on a trace if every condition holds.

Three rules per app:

| Rule | Features |
|---|---|
| Full | all supporting features in the top 10 |
| Filter | supporting features among those the filter reports (apps with at least one) |
| Same length | the `m` supporting features with the largest attribution, where `m` is the length of the filter rule for that app |

## Outcomes (mean over apps, per seed)

- **Hit rate**: share of rules that fire on the same app's emulator run.
- **False alarms**: share of benign test apps whose emulator run the rule fires on.
- Coverage: share of detected malware apps that receive a filter rule; mean rule length.

Full rules are reported both on all detected malware apps and on the apps with a filter rule.

## Criteria (each for both detectors)

- **R1** Filter rules have a higher hit rate than same-length rules in at least 9 of 10 seeds.
- **R2** Filter rules have a higher hit rate than full rules on the same apps in at least 9 of 10 seeds.
- **R3** The mean false-alarm rate of filter rules is at most 1.5 times that of same-length rules.

All outcomes are reported whether or not the criteria are met.

## Run

    python experiments/rule_firing/run.py 900 10 results/rule_firing
    python experiments/rule_firing/analyse.py results/rule_firing
