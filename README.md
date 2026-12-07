# KeySense: Keystroke-Temporal Transformer (KT-Former)

A research prototype that learns from **how** people type (key-hold times, gaps between keys,
pauses before corrections), never **what** they type. It is the implementation of our report and
paper *"KeySense: early detection of depressive tendencies from keystroke dynamics"*.

> **Important.** The depression dataset (TypeOfMood) is only available on request from its authors
> and we do not have it yet. Everything here is therefore tested on the public **KeyRecs** dataset
> with a **proxy label (gender)**. These results say nothing about depression. This is not a
> diagnostic tool.

## Problem statement

Earlier work (Fadul et al., 2024) turned each typing session into summary statistics (mean, variance, ...)
and classified them with Gradient Boosting. Summaries throw away the *order* and *timing* of keystrokes,
e.g. the pause right before someone corrects a mistake. KeySense asks: **does a Transformer that reads
the keystroke sequence, with real elapsed time and with chunks pooled per session and per person,
do better than summary statistics on people it has never seen?**

## Architecture

```
keystrokes of one participant
  │   each keystroke = key category (letter/space/backspace/punct/other)
  │                  + log hold time, log flight time, log press-to-press gap, pause flag
  │                  + elapsed time tau (seconds since chunk start)
  ▼
chunks of 128 keystrokes
  ▼
Kinematic embedding      h = LayerNorm(W·x + E[key category])
  ▼
Transformer encoder      2 layers, 4 heads, d = 64, with continuous-time RoPE
  │                      (attention depends on the real time gap between two keystrokes)
  ▼
Attentive pooling        one vector per chunk
  ▼
Session pooling          chunks  → one vector per session      ┐ hierarchical model only
  ▼                                                             │ (SessionHierarchicalAggregator)
Participant pooling      sessions → one vector per participant  ┘
  ▼
Classification head      one probability per participant
```

**Six models are compared** on identical participant folds:

| | Model | Role | How a participant gets a prediction |
|---|---|---|---|
| A | Chunk Transformer, index RoPE | baseline | each chunk predicted, chunk probabilities averaged |
| B | Chunk KT-Former, time RoPE | baseline (original v1 model) | same as A, position = elapsed seconds |
| C | **Hierarchical KT-Former, time RoPE** | **proposed** | chunks → sessions → participant, one prediction |
| D | Hierarchical, no positional encoding | ablation | like C without any position information |
| E | Hierarchical, time RoPE, no key tokens | ablation | like C without key categories |
| F | Gradient Boosting on 31 summary statistics | baseline (Fadul-style) | chunk probabilities averaged |

## Dataset

**KeyRecs** (Dias et al., 2023, [doi:10.5281/zenodo.7886743](https://doi.org/10.5281/zenodo.7886743)),
`data/raw/free-text.csv` + `data/raw/demographics.csv`:

- 562,583 keystrokes, 99 participants, 2 free-text sessions each (198 sessions)
- per keystroke: hold time, press-to-press interval, release-to-press flight time
- demographics: age, gender, handedness, nationality
- proxy label: gender, Female = 1 (39 people), Male = 0 (60 people)

### Dataset limitations (read before using the results)

- **No depression labels.** Gender is only a stand-in to exercise a participant-level classifier.
- **No session timestamps or time of day.** The paper's 24-hour / hour-of-day aggregation cannot be
  tested; `HierarchicalAggregator` (hour-of-day) is in the code but not used. We do not invent timestamps.
- **Only 2 sessions per person.** Session-level attention has very little to choose between.
- **Computer keyboards, not smartphones** (keys include Shift, CapsLock, Control).
- **Data quirks** (reported in `audit.json`, never silently fixed):
  198 missing intervals (last key of every session), 13 rows broken by an unescaped `"` key
  (the CSV merges them with the next row), 97,919 negative flight times from overlapping keys
  (kept; treated as 0 after log transform), 600 pauses over 30 s (capped at 30 s for elapsed time).
  Chunks containing a missing value are skipped (14 of 4,299, leaving 4,285).
- **99 people** → wide confidence intervals (about ±0.11 AUC).

## Installation

Needs Python 3.9+ (tested on a Mac mini M4 with Python 3.9.6, PyTorch 2.8 on CPU).

```bash
git clone https://github.com/rithvik-rana/Keysense-KT-former.git
cd Keysense-KT-former
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the tests

```bash
python -m pytest -q
```

17 tests: key categories, feature extraction, the `"`-row quirk, RoPE behaviour, encoder masking,
aggregator shapes and masking, participant/session grouping, label consistency, training-only
normalisation, no train/test participant overlap, training + inference, and an end-to-end run on a
small synthetic dataset. They take about 5 seconds.

## Run the experiment

```bash
python src/run_all.py --smoke      # 1 seed, 2 epochs, ~3 min  -> results_hierarchical/smoke/
python src/run_all.py              # 3 seeds, 10 epochs, ~45 min -> results_hierarchical/full/
```

An existing results folder is never overwritten; pass `--out some/new/folder` to run again.

## Demonstration (for presenting)

```bash
python src/demo.py                 # ~1 min, opens the chart at the end
```

1. loads the dataset, 2. prints dataset statistics, 3. trains the proposed model (C) on 79 people,
4. prints its prediction for each of the 20 unseen people, 5. prints the saved model comparison,
6. shows the AUC chart. `--model B` demos another model, `--no-show` skips the chart window.

## Results

Full run: 3 seeds × 5 participant-grouped folds × 10 epochs, 43.5 min on a Mac mini M4 (CPU).
Every model predicted all 99 participants once per seed. Files: `results_hierarchical/full/`.

| Model | Role | AUC (mean ± sd over seeds) | AUC 95% CI | Macro-F1 | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| A. Chunk Transformer, index RoPE | baseline | 0.674 ± 0.016 | 0.56–0.79 | 0.625 | 0.590 | 0.667 |
| B. Chunk KT-Former, time RoPE | baseline | 0.668 ± 0.011 | 0.56–0.78 | 0.623 | 0.598 | 0.656 |
| **C. Hierarchical KT-Former, time RoPE** | **proposed** | **0.624 ± 0.028** | 0.52–0.73 | 0.597 | 0.581 | 0.622 |
| D. Hierarchical, no positional encoding | ablation | 0.638 ± 0.023 | 0.53–0.75 | 0.603 | 0.581 | 0.633 |
| E. Hierarchical, time RoPE, no key tokens | ablation | 0.536 ± 0.026 | 0.42–0.66 | 0.532 | 0.504 | 0.567 |
| F. Gradient Boosting, summary statistics | baseline | 0.626 ± 0.036 | 0.51–0.74 | 0.590 | 0.393 | 0.789 |

![Model comparison](results_hierarchical/full/model_comparison_auc.png)

**Interpretation (honest reading):**

1. **Hierarchical aggregation did not improve results on this task.** The proposed model C (AUC 0.624)
   scored below the chunk-level models A and B (0.674, 0.668) and about the same as Gradient Boosting (0.626).
   A likely reason: the hierarchical model gets only 79 training examples per fold (one per person, about
   200 updates), while the chunk models get about 3,400 (one per chunk). With only 2 sessions per person,
   session-level attention also has little to choose between.
2. **Continuous-time RoPE gave no measurable gain.** Time RoPE vs index RoPE (B vs A) and time RoPE vs no
   position (C vs D) differ by 0.006–0.014 AUC, well inside the noise.
3. **Key categories matter most.** Removing them (E) dropped AUC from 0.624 to 0.536, close to chance.
4. **All confidence intervals overlap.** With 99 people none of these differences is statistically
   significant; they are trends.
5. **Reproducible.** Models A, B and F reproduce the v1 full run in `results/` exactly (same seeds, same folds).

**Pre-backspace slowdown** (`results_hierarchical/full/pre_backspace_slowdown.png`): all 99 participants
paused before pressing Backspace, a median of 2.73× their own normal gap (Wilcoxon p = 8.3 × 10⁻¹⁸).
The mistyped key itself came 6% slower than normal in 69% of participants (p = 3.4 × 10⁻⁴).

## Project structure

```
src/
  kinematics.py   load CSV, hold/flight/gap times, key categories, 128-keystroke chunks, summary features
  audit.py        data checks → audit.json
  kt_former.py    KTFormer encoder, continuous-time RoPE, SessionHierarchicalAggregator,
                  HierarchicalKTFormer (proposed), HierarchicalAggregator (unused, needs timestamps)
  train.py        train_chunk_model (A, B) and train_hierarchical_model (C, D, E)
  baselines.py    Gradient Boosting pipeline (F)
  evaluate.py     AUC, F1, accuracy, sensitivity, specificity, bootstrap CI
  analysis.py     pre-backspace slowdown analysis
  run_all.py      the whole experiment; MODELS lists the six models
  demo.py         command-line demonstration
tests/            17 pytest tests (conftest.py builds a synthetic KeyRecs-format dataset)
data/raw/         KeyRecs free-text.csv, demographics.csv
results/                            v1: chunk-level full run (3 seeds) - kept unchanged
results_quick_session_aggregation/  intermediate quick run - see its NOTE.md
results_hierarchical/smoke/         v2 smoke run (1 seed, 2 epochs)
results_hierarchical/full/          v2 full run (3 seeds, 10 epochs)
docs/IMPLEMENTATION.md              technical summary + list of changed files
```

## Limitations and future work

- Run the same code on **TypeOfMood** once access is granted (only the loader and label change).
- With real session timestamps, evaluate the hour-of-day aggregator (paper Stage 4).
- Negative flight times (overlapping keys) are clipped to 0 by the log transform; a signed feature could keep them.
- No hyperparameter tuning was done (fixed settings, to avoid tuning on test people); a nested
  tuning loop could change the ranking.
- With 99 participants, differences below ~0.1 AUC are not statistically reliable.
