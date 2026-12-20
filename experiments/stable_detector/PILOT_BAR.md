# Rerun-stable detector: pilot trial and go/no-go bar

Written 2026-12-19, before any run. KronoDroid **pilot apps only**, seeds 0-4. Exploratory: no claim rests on it.

**Idea.** Train the detector so that the explanations of an app's two runs agree with each other more than with those of other apps.

**Detectors tried** (all trained on both runs of the training apps; neural network 64-32, Integrated Gradients)
- `plain`: usual loss.
- `logit`: also penalises different outputs for the two runs.
- `cosine`: also penalises different attributions for the two runs.
- `contrast`: attributions of the two runs must be closer than those of other apps with the same label. **Main candidate**, because it
  targets agreement *above chance*; `cosine` can be satisfied by giving every app the same explanation.
- `swap`: each feature is taken at random from either run (augmentation only).

Penalty strength is chosen per seed on the calibration part: largest above-chance reappearance with mean accuracy over both runs at most 1.0
point below `plain`. Results come from the test part.

**GO** needs all of these for one variant against `plain` (means over 5 seeds):
- G1 above-chance reappearance of the top 10 higher by >= 0.10, and higher in all 5 seeds
- G2 mean accuracy over both runs at most 1.0 point lower
- G3 after selection (same predictor and 10% limit), reappearing features beyond chance per app >= 1.25x
- G4 replacing the top 10 changes the output, relative to replacing all features, by at least 0.8x as much as for `plain`

Anything else is NO-GO, and the idea is reported as tried and dropped.

**Added after seeing seeds 0-4** (so these are follow-up checks, run on new seeds 10-14): controls for `cosine`. `cos-other` pulls towards the
rerun of another app with the same label, `cos-jit` towards a synthetically jittered copy, `l2` is ordinary weight decay. If a control does as well,
real paired reruns are not what helps. Also reported for calls the app actually made, because `cosine` relies more on calls that were not made.
