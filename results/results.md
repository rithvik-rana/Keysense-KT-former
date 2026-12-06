# KeySense results (KeyRecs proxy experiment)

Data: 562,583 keystrokes, 99 participants, 4,285 chunks of 128 keystrokes.
Proxy label: gender (39 female / 60 male). 5-fold subject-grouped CV, 3 seed(s), 10 epochs. No participant appears in both training and test data.

## Model comparison (subject level, mean ± sd over seeds)

| Model | AUC | 95% CI | Macro-F1 | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| GB baseline (summary stats) | 0.626 ± 0.036 | 0.51–0.74 | 0.590 | 0.633 | 0.393 | 0.789 |
| Transformer, index RoPE | 0.674 ± 0.016 | 0.56–0.79 | 0.625 | 0.636 | 0.590 | 0.667 |
| KT-Former, time RoPE (ours) | 0.668 ± 0.011 | 0.56–0.78 | 0.623 | 0.633 | 0.598 | 0.656 |
| Ablation: no position | 0.665 ± 0.012 | 0.56–0.79 | 0.615 | 0.626 | 0.581 | 0.656 |
| Ablation: time RoPE, no key tokens | 0.628 ± 0.031 | 0.52–0.75 | 0.624 | 0.650 | 0.496 | 0.750 |

## Pre-backspace slowdown (gap ÷ person's own median gap)

| Gap position | Median ratio | IQR | % of people slower than normal | Wilcoxon p |
|---|---|---|---|---|
| -6 | 1.00 | 0.96–1.04 | 42% | 7.3e-01 |
| -5 | 0.99 | 0.95–1.05 | 45% | 3.1e-01 |
| -4 | 0.98 | 0.94–1.02 | 33% | 2.5e-03 |
| -3 | 1.00 | 0.94–1.05 | 46% | 3.4e-01 |
| -2 | 1.06 | 0.99–1.12 | 69% | 3.4e-04 |
| -1 | 2.73 | 2.42–3.06 | 100% | 8.3e-18 |
