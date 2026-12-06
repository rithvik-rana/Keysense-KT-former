# KeySense: KT-Former on smartphone/keyboard typing rhythm

Working implementation of the **Keystroke-Temporal Transformer (KT-Former)** described in our
report and paper, tested on the public **KeyRecs** keystroke dataset.

> The depression dataset (TypeOfMood) is only available on request from its authors, so here
> the full pipeline is validated on a **proxy task**: predicting a person-level label (gender)
> for people the model has never seen. When TypeOfMood arrives, only the label changes.
> This is a research prototype, not a diagnostic tool.

## What it does

1. **Audit** the raw data (missing values, negative times, long pauses) → `results/audit.json`
2. **Pre-backspace slowdown analysis**: does typing slow down just before a correction?
   → `results/pre_backspace_slowdown.png`
3. Cut each typing session into chunks of 128 keystrokes. Each keystroke becomes a token with
   key category (letter / space / backspace / punctuation / other), hold time, flight time,
   press-to-press interval, a pause flag, and **elapsed time in seconds**.
4. Compare 5 models with **5-fold subject-grouped cross-validation** (no person is ever in both
   train and test), 3 random seeds:

| Model | What it sees |
|---|---|
| GB baseline | 31 summary statistics per chunk (Fadul et al. 2024 style) |
| Transformer, index RoPE | keystroke sequence, position = token number |
| **KT-Former, time RoPE (ours)** | keystroke sequence, position = **real elapsed time** |
| Ablation: no position | keystroke sequence, no order information |
| Ablation: no key tokens | like KT-Former but without key categories |

   → `results/results.md`, `results/metrics.csv`, `results/model_comparison_auc.png`

## Project layout

```
src/audit.py        data integrity checks
src/kinematics.py   hold/flight time, key categories, chunks, summary features
src/baselines.py    leakage-safe Gradient Boosting pipeline (MI feature selection)
src/kt_former.py    KT-Former: kinematic embedding, continuous-time RoPE, attentive pooling,
                    hierarchical session aggregator
src/train.py        training loop (AdamW, cosine LR, weighted BCE + label smoothing)
src/evaluate.py     subject-level AUC / F1 / sensitivity / specificity + bootstrap CI
src/analysis.py     pre-backspace slowdown analysis
src/run_all.py      runs everything
tests/              unit tests (RoPE time-shift invariance, masking, shapes)
data/raw/           KeyRecs free-text.csv + demographics.csv
results/            outputs from our run
```

## Run it on a new laptop

Install **Python 3.10+** (python.org; on Windows tick "Add Python to PATH") and **Git**
(git-scm.com). Then:

```bash
git clone https://github.com/rithvik-rana/Keysense-KT-former.git
cd Keysense-KT-former
python -m venv .venv
```

Activate the environment: on **Windows** `.venv\Scripts\activate`, on **Mac/Linux** `source .venv/bin/activate`.

```bash
pip install -r requirements.txt
python -m pytest -q
python src/run_all.py --quick
```

`--quick` (1 seed, 3 epochs) takes about 4 minutes on a laptop CPU and is good for a live demo.
`python src/run_all.py` is the full run (3 seeds, 10 epochs, about 35–40 minutes).
The results already in `results/` come from the full run.

## Data

KeyRecs: T. Dias, J. Vitorino, E. Maia, O. Sousa, I. Praça, "KeyRecs: Keystroke Dynamics Dataset",
Zenodo, 2023, doi:10.5281/zenodo.7886743. 99 participants, 2 free-text sessions each, ~562k keystrokes.
Only timing and coarse key categories are used, never the typed text.
