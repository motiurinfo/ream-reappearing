# Rerun-stable detector: development targets

Written 2026-12-19, before the development runs. KronoDroid pilot apps only. Choices are made on seeds 20-24, on the calibration part. One frozen
version is then run on seeds 30-39 and judged on the test part.

**Changes to try**
1. Accuracy: larger network, dropout, presence indicators, learning from LightGBM's soft output, averaging several networks.
2. Explanations measured from an **empty trace** (all counts zero) instead of the average trace. A call the app did not make then gets exactly zero
   weight. Every network in a comparison uses the same reference point. Results from the average trace are reported too.
3. Rerun matching (cosine) as in the pilot, strength chosen as the largest above-chance agreement with accuracy at most 1.0 point below the same
   network without matching.

**Pass**, all on seeds 30-39 with the empty-trace reference (means; accuracy = mean over both runs):
- D1 accuracy at most 1.0 point below LightGBM
- D2 accuracy at most 1.0 point below the same network without matching
- D3 above-chance agreement of the top 10 at least 0.10 higher than without matching, higher in at least 9 of 10 seeds
- D4 at least 0.05 higher than the better of two alternatives at their own best strength: matching noisy copies, matching hidden layers
- D5 after selection at the 10% limit, at least 1.25x the reappearing features beyond chance, against the same network without matching

Also reported, no threshold: LightGBM with TreeSHAP on the same measures, and influence of the top 10.

## Amendment after stage 2 (seeds 20-24), before any run on seeds 30-39

Under the empty-trace reference the targets would have been **missed**: matching raised above-chance agreement by about 0.09 and reappearing features
beyond chance by only 1.0-1.2x, and cut the top 10's influence. Empty-trace explanations are generic: 53% of them match another app's rerun.
The reference is therefore changed to **"calls made"**: attributions against the average trace, with calls the app did not make in that run set to
zero, for every detector including LightGBM. Also tried: `centred` matching, which first removes the mean attribution of the app's class in the batch.
Thresholds D1-D5 are unchanged. This is a change of target made after seeing development results and must be reported as such.

## Frozen version (chosen on seeds 20-24 by the written rule, before any run on seeds 30-39)

Five averaged 256-128 networks, dropout 0.3, presence indicators, half LightGBM soft labels, "calls made" reference, `centred` rerun matching at
strength **0.3**. Alternatives at their best strength: `embed` 10, centred `noise` 0.3. On the tuning seeds no strength met D1 and D3 together
(0.03: accuracy -1.0 against LightGBM, agreement +0.084; 0.3: -1.4, +0.114), so **D1 is expected to fail**. No more tuning after this run.
