# KeySense results (KeyRecs proxy experiment)

Data: 562,583 keystrokes, 99 participants, 4,285 chunks of 128 keystrokes.
Proxy label: gender (39 female / 60 male). 5-fold subject-grouped CV, 1 seed(s), 3 epochs. No participant appears in both training and test data.

## Model comparison (subject level, mean ± sd over seeds)

| Model | AUC | 95% CI | Macro-F1 | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| GB baseline (summary stats) | 0.593 ± 0.000 | 0.47–0.71 | 0.574 | 0.616 | 0.385 | 0.767 |
| Transformer, index RoPE | 0.572 ± 0.000 | 0.45–0.69 | 0.513 | 0.515 | 0.564 | 0.483 |
| KT-Former, time RoPE (ours) | 0.571 ± 0.000 | 0.45–0.69 | 0.513 | 0.515 | 0.564 | 0.483 |
| Ablation: no position | 0.576 ± 0.000 | 0.46–0.70 | 0.522 | 0.525 | 0.564 | 0.500 |
| Ablation: time RoPE, no key tokens | 0.527 ± 0.000 | 0.41–0.64 | 0.479 | 0.505 | 0.359 | 0.600 |

## Pre-backspace slowdown (gap ÷ person's own median gap)

| Gap position | Median ratio | IQR | % of people slower than normal | Wilcoxon p |
|---|---|---|---|---|
| -6 | 1.00 | 0.96–1.04 | 42% | 7.3e-01 |
| -5 | 0.99 | 0.95–1.05 | 45% | 3.1e-01 |
| -4 | 0.98 | 0.94–1.02 | 33% | 2.5e-03 |
| -3 | 1.00 | 0.94–1.05 | 46% | 3.4e-01 |
| -2 | 1.06 | 0.99–1.12 | 69% | 3.4e-04 |
| -1 | 2.73 | 2.42–3.06 | 100% | 8.3e-18 |
