# KeySense results: KeyRecs proxy experiment (v2, hierarchical)

Data: 562,583 keystrokes, 99 participants, 4,285 chunks of 128 keystrokes.
Proxy label: gender (39 female / 60 male). This is NOT a depression label.
5-fold participant-grouped stratified CV, 1 seed(s), 2 epochs. No participant appears in both training and test data.

## Model comparison (participant level, mean ± sd over seeds)

| Model | Role | AUC | AUC 95% CI | Macro-F1 | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|
| A. Chunk Transformer, index RoPE | baseline | 0.664 ± 0.000 | 0.56–0.77 | 0.582 | 0.586 | 0.615 | 0.567 |
| B. Chunk KT-Former, time RoPE | baseline | 0.662 ± 0.000 | 0.56–0.77 | 0.593 | 0.596 | 0.641 | 0.567 |
| C. Hierarchical KT-Former, time RoPE | proposed | 0.571 ± 0.000 | 0.46–0.68 | 0.405 | 0.616 | 0.026 | 1.000 |
| D. Hierarchical, no positional encoding | ablation | 0.574 ± 0.000 | 0.46–0.69 | 0.377 | 0.606 | 0.000 | 1.000 |
| E. Hierarchical, time RoPE, no key tokens | ablation | 0.531 ± 0.000 | 0.41–0.64 | 0.494 | 0.495 | 0.564 | 0.450 |
| F. Gradient Boosting, summary statistics | baseline | 0.593 ± 0.000 | 0.47–0.71 | 0.574 | 0.616 | 0.385 | 0.767 |

## Pre-backspace slowdown (gap ÷ person's own median gap)

| Gap position | Median ratio | IQR | % of people slower than normal | Wilcoxon p |
|---|---|---|---|---|
| -6 | 1.00 | 0.96–1.04 | 42% | 7.3e-01 |
| -5 | 0.99 | 0.95–1.05 | 45% | 3.1e-01 |
| -4 | 0.98 | 0.94–1.02 | 33% | 2.5e-03 |
| -3 | 1.00 | 0.94–1.05 | 46% | 3.4e-01 |
| -2 | 1.06 | 0.99–1.12 | 69% | 3.4e-04 |
| -1 | 2.73 | 2.42–3.06 | 100% | 8.3e-18 |
