# REAM: Reappearing Explanations for Android Malware

REAM tests whether the features that explain a malware verdict reappear when the same app
is executed in another environment, and offers two ways to make them reappear more often. This repository
holds the code, results and paper source for:

> S. S. M. M. Rahman and T. Islam, *"Will This Explanation Survive a Change of Environment?
> Calibrating and Training Android Malware Explanations on Paired Device and Emulator Runs."*
> Manuscript, 2026.

Detectors of Android malware can name the features behind a verdict, and analysts act on
them. The paper measures how often those features are still named when the app runs on an
emulator instead of a phone, and uses apps executed in both environments to make
explanations more dependable.

## Main results

Each KronoDroid app was run once on a real phone and once on an emulator (62,765 pairs). A
feature *reappears* if it is in the top 10 of both runs with the same sign. The phone run is
explained; the emulator run is the rerun.

| | LightGBM | Neural network |
|---|---|---|
| Apps whose verdict changes in the emulator run | 12% | 15% |
| Top-10 features that reappear in the emulator run | 45% | 36% |
| The same, estimated with mild synthetic noise | 81% | 84% |

- **Filtering the explanation.** A filter calibrated on real paired runs reports only
  features that are likely to reappear, or none. On held-out apps of the same period, the
  average share that fails to reappear stays below the 10% target. About 500 apps executed
  in both environments are enough for this. New apps need only one run.
- **Rules from the explanation.** Rules built from the reported features match the same app
  on the emulator for 59% (LightGBM) and 80% (neural network) of apps, against 28% and 38%
  for rules of the same length and 9% and 14% for rules from the full top 10. They also fire
  on more benign apps (4.8% and 20.8%, against 2.3% and 8.4%), so they are a starting point,
  not a finished rule.
- **Training the detector.** A network trained so that its explanations agree across the
  two runs raises agreement above chance from 0.23 to 0.39 on apps not used before. It
  costs 1.3 points of accuracy against LightGBM, and its top features influence the output
  less.

**Limits**
- The two runs differ in device and processor, so repeats in one environment may vary less.
- For newer apps (2014-2020) the average error stays low mainly because over a third of
  them receive no explanation.
- On the second dataset (CCCS) the filter was not consistently better than simple scores.
- A feature that reappears is not thereby correct or causal.

## Structure

```
experiments/            # one folder per test; DECISION_RULE.md holds its criteria
  confirm_rerun/        #   filter, LightGBM; also the shared data loading and splits
  followup_rerun/       #   neural network and random forest; influence of the features
  synthetic_control/    #   real paired runs against synthetic noise
  correlated/           #   check with correlated features removed
  breakdown/            #   descriptive: chance level, features, environments
  sealed_time/          #   newer apps, 2014-2020
  guarantee/            #   error among explained apps; number of pairs needed
  stable_detector/      #   detector trained for repeatable explanations
  rule_firing/          #   do rules built from the explanation match again?
  pilot_rerun/ dev_v2/  #   development on pilot apps only
  gate1/                #   earlier tests that led to this study (Appendix A)
results/                # saved output of every test; FINAL_TEST_RESULT.md
paper/                  # LaTeX text of the paper; builds its tables and figures, checks its numbers
data/                   # datasets go here (not included)
```

## Setup

```bash
pip install -r requirements.txt
```

Used with Python 3.13, NumPy 2.2, pandas 2.3, SciPy 1.16, scikit-learn 1.7, LightGBM 4.6 and
PyTorch 2.9 on a CPU. PyTorch is needed only for `stable_detector/`.

The datasets are third-party and not included. Obtain them from their providers and put
these files together in `data/`:

- **KronoDroid:** `kronodroid-2021-real-v1.parquet` and `kronodroid-2021-emu-v1.parquet`
- **CCCS-CIC-AndMal-2020 (dynamic):** the `*_before_reboot_Cat.csv` and
  `*_after_reboot_Cat.csv` files, needed only for `cccs` runs

Then set `KRONO_DIR` to that folder, or to wherever you keep the files. The experiments need
it; without it they look in `../maldroid_cccs_kronodroid`.

```bash
export KRONO_DIR=data                   # PowerShell: $env:KRONO_DIR = "data"
```

`gate1/` also uses CICMalDroid-2020: put its three feature files
(`feature_vectors_*.csv`) in `data/`.

## Check the saved results

No dataset is needed. Run everything from the repository root.

```bash
python paper/check_numbers.py        # figures quoted in the paper against results/
python paper/build.py                # rebuilds the tables and figures in paper/

python experiments/confirm_rerun/analyse_confirm.py results/confirm_rerun
python experiments/followup_rerun/analyse_followup.py results/followup_rerun
python experiments/synthetic_control/analyse_control.py results/synthetic_control
python experiments/correlated/analyse.py results/correlated
python experiments/sealed_time/analyse_sealed.py results/sealed_time
python experiments/guarantee/analyse.py results/guarantee/confirm
python experiments/stable_detector/analyse_confirm.py results/stable_detector/confirm
python experiments/rule_firing/analyse.py results/rule_firing
```

`paper/main.tex` uses Elsevier's `cas-sc` class, which is not included here. To compile it,
open it on Overleaf or add the class files from the Elsevier template on CTAN (`els-cas-templates`).

## Run the experiments again

The last argument is the output folder. Use a new one, because an existing file of the same
name is overwritten. The two numbers are the first seed and how many seeds to run.

```bash
# Quick trial on pilot apps, one seed
python experiments/confirm_rerun/run_confirm.py pilot krono main 0 1 out/trial

# The tests in the paper
python experiments/confirm_rerun/run_confirm.py confirm krono main,random,swapped,no-total 100 10 out/confirm
python experiments/confirm_rerun/run_confirm.py confirm cccs main,random,swapped,no-smsreg 100 10 out/confirm
python experiments/followup_rerun/run_followup.py confirm krono lgbm,mlp 200 10 out/followup
python experiments/followup_rerun/run_followup.py confirm cccs lgbm,mlp 200 10 out/followup
python experiments/sealed_time/run_sealed.py sealed lgbm,mlp 300 10 out/sealed
python experiments/synthetic_control/run_control.py confirm lgbm,mlp 400 10 out/control
python experiments/correlated/run.py 600 10 confirm out/correlated
python experiments/guarantee/run.py sealed 700 10 out/guarantee
python experiments/stable_detector/confirm.py sealed 800 10 out/detector
python experiments/rule_firing/run.py 900 10 out/rule_firing
python experiments/rule_firing/breakdown.py 900 10 out/rule_firing/breakdown.txt   # descriptive, no criteria
```

The random forest was run with five seeds: `rf 200 5`, `rf 300 5` and `rf 400 5` in the
follow-up, newer-apps and synthetic-noise tests.

## How the tests were run

- The criteria of each test were written before it was run on held-out apps. They were not
  registered publicly. Missed criteria are reported in the paper.
- Apps were divided by file hash into pilot, confirmation and sealed sets. The sealed sets
  were used once. Running them again reproduces our results but is not a new test.
- 2,030 apps are still unused and reserved for a study with repeated runs in one environment. They are listed
  in `experiments/guarantee/reserved_for_repeat_runs.csv`. Please do not use them for
  development.
- The files listed in `experiments/stable_detector/confirm_hashes.txt` were fixed before the
  final test. Please do not edit them. To check them, run
  `sha256sum -c experiments/stable_detector/confirm_hashes.txt`.
- In `results/breakdown/rows.parquet`, the system-call counts `va` and `vb` are replaced by
  codes, so that no dataset values are redistributed: 0 means not called, and equal codes mean
  equal counts. All reported figures are unaffected. `experiments/breakdown/collect.py`
  recreates the file with the original counts.

## License
Code is released under the MIT License (see `LICENSE`). The datasets
(CICMalDroid-2020, CCCS-CIC-AndMal-2020, KronoDroid) are third-party; obtain them from
their original providers under their own terms. No original dataset files are included here.

## Citation

If you use this material, please cite the paper (see `CITATION.cff`) and the source datasets.
