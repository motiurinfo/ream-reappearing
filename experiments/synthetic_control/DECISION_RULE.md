# Decision rule: synthetic-only control

Written 2026-12-19 after a pilot (pilot apps, seeds 0-4) and before the confirmation-set run.

**Question:** can the method do without real reruns, by training and calibrating its predictor on synthetic noise?

- Data: KronoDroid confirmation apps (24,892). **Already used in earlier tests**, so these are not fresh apps, but this
  comparison has not been run on them. Sealed apps are not used.
- 10 new seeds, 400-409. Splits, features, predictor and conformal step as in the earlier rules; alpha = 0.10.
- LightGBM + TreeSHAP and MLP + Integrated Gradients decide. Random forest, seeds 400-404, is reported only.
- Synthetic sources: the four noise types used before, plus a mixture (each app appears once under each noise type).
  Real and single-noise training use the same apps and one simulated or real rerun per app.
- Errors are always measured on real reruns.

For each detector and each of the five synthetic sources:

| | Criterion | Threshold |
|---|---|---|
| S1 | Trained and calibrated on that source: error | mean >= 0.20 and every seed > 0.10 (same as H2) |
| S2 | Trained on that source but calibrated on real reruns: real training reports more reappearing features | >= 1.25x, and more in >= 9 of 10 seeds |

S1 asks whether synthetic noise can replace real reruns entirely. S2 asks whether it at least ranks features well.

- A detector is **SUPPORTED** (real reruns are needed) if S1 and S2 hold for all five sources, **PARTLY** if for some,
  **REJECTED** if for none. Overall: SUPPORTED if both detectors are, REJECTED if both are, otherwise PARTLY.
- Reported only: training on real reruns and calibrating on noise. The pilot suggests this can be either too loose or
  too strict, so the paper must not say that synthetic calibration always gives large errors.
- Limit: this covers these noise types at these strengths. Noise fitted to real rerun differences could do better, but
  fitting it would itself need real reruns.
- Conduct as before: frozen scripts, one run, only crash fixes, all logged.

## Log

- 2026-12-19 18:38: frozen before the confirmation-set run.
  - run_control.py dbe77eea8cb8bd550e495ad9aa4c2b9ec465094036bf03d10ea6dc09b58f5abc
  - analyse_control.py 311c3bcfa961d3153f6f3ab5c5db094ea24e3fab9bfe32068420db0468ddaf5e
- 2026-12-19: run once, no errors. **SUPPORTED** for both detectors, all five sources (results/synthetic_control/analysis.txt).
- 2026-12-19: report-only random forest (5 seeds) completed; see results/synthetic_control/analysis_with_rf.txt
