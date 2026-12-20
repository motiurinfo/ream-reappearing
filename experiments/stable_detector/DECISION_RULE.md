# Rerun-stable detector: final test

Written 2026-12-20, before opening the data. Tested together with `experiments/guarantee/DECISION_RULE.md`, in one opening.

## Claim

Training a detector so that its explanations agree between two real runs of the same app makes the reported reasons reappear more often and leaves more
useful reasons per app, **at a stated cost in accuracy**. The claim is a trade-off, not a better detector.

**Why accuracy is judged differently from development.** In development the version missed its accuracy target (1.8 points below LightGBM, limit
1.0). The limit here is 3.0, set after seeing that result. The paper must say so, report the development miss, and state the cost next to
every gain. The other thresholds are those of development.

## Data

Same roles as the guarantee test. Training packages (confirmation apps 2008-2013, 18,294): 60% detector, 40% reappearance predictor. Unopened apps
2008-2013 minus the reserve (6,223): split by package, half calibrates the limit, half is the test part. Seeds 800-809.

## Fixed version (no tuning on these data)

The frozen version of `DEV_BAR.md`: five averaged 256-128 networks, dropout 0.3, presence indicators, half LightGBM soft labels, attributions of calls
made, `centred` rerun matching at strength 0.3. Compared with, all on the same measures:
- `none`: the same network without matching
- `embed` 10: matching hidden layers of the two runs (closest published idea, Kaya et al.)
- `noise` 0.3: matching against a noisy copy instead of the real rerun
- LightGBM with TreeSHAP

## Criteria (test part; means over 10 seeds; accuracy = mean over both runs)

- **S1** accuracy at most 3.0 points below LightGBM, and at most 1.0 point below `none`
- **S2** above-chance agreement of the top 10 at least 0.10 higher than `none`, higher in at least 9 of 10 seeds
- **S3** above-chance agreement at least 0.05 higher than the better of `embed` and `noise`
- **S4** after selection at the 10% limit, at least 1.25x the reappearing features beyond chance of `none`, and mean error <= 10%
- **S5** 95% package-bootstrap intervals (2,000 draws) exclude no gain for S2 (difference > 0), S3 (> 0) and S4 (ratio > 1)

CONFIRMED: S1-S5. PARTLY: S1, S2 and S5's S2 interval hold but another fails; only the parts that hold may be claimed. Otherwise NOT CONFIRMED.
The result is reported in the paper whichever it is.

**Separate, does not change the verdict.** "More useful features after selection than hidden-layer matching" may be claimed only if the interval of that
ratio lies above 1. In development it was 1.11x, higher in only 7 of 10 seeds.

Reported without a threshold: influence of the top 10 (lower in development, so it is part of the cost), chance level, share of apps without features,
and everything against LightGBM.

**Limits.** The bootstrap covers the choice of test apps for fixed trained detectors, not the choice of training apps. Run B is an emulator, so
the gain may be invariance to the environment rather than to chance variation between runs.

## Running it

    python experiments/stable_detector/confirm.py sealed 800 10 results/stable_detector/confirm
    python experiments/stable_detector/analyse_confirm.py results/stable_detector/confirm

One run each, whatever the guarantee test shows. No change to either rule or any script after the first command has started. A crash may be
restarted only with identical code, and is reported.
A partial output from a crash is moved aside and kept, not deleted.

## Rehearsals (seeds 40-43; thresholds and version were not changed afterwards)

| | Near full size: used confirmation apps 2008-2013, 12,194 training | Small: pilot apps 2008-2013, 5,632 training |
|---|---|---|
| S1 accuracy vs LightGBM / `none` | -1.59 / -0.56, met | -3.91 / -0.82, **missed** |
| S2 agreement vs `none` | +0.136, 4/4, met | +0.079, 4/4, **missed** |
| S3 agreement vs best alternative | +0.111, met | +0.048, **missed** |
| S4 features beyond chance | 1.39x, error 8.3%, met | 1.20x, error 8.5%, **missed** |
| S5 intervals | met | met |
| Separate: features vs hidden-layer matching | 1.16x, 4/4 | 0.97x, 1/4 |
| Influence of top 10: matched / `none` / LightGBM | 0.69 / 0.88 / 0.83 | 0.74 / 0.84 / 0.88 |

The final test has 18,294 training apps, so the near-full-size column is the better forecast. Both must be reported: the method appears to need many
paired apps, and its explanations are less influential on the output. The two settings differ in apps as well as in size, so size is the likely
reason, not a proven one.

## Status: LOCKED 2026-12-20. NOT RUN.

Hashes are in `experiments/stable_detector/confirm_hashes.txt` (this file included).
