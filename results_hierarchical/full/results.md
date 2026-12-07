# KeySense results: KeyRecs proxy experiment (v2, hierarchical)

Data: 562,583 keystrokes, 99 participants, 4,285 chunks of 128 keystrokes.
Proxy label: gender (39 female / 60 male). This is NOT a depression label.
5-fold participant-grouped stratified CV, 3 seed(s), 10 epochs. No participant appears in both training and test data.

## Model comparison (participant level, mean ± sd over seeds)

| Model | Role | AUC | AUC 95% CI | Macro-F1 | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|
| A. Chunk Transformer, index RoPE | baseline | 0.674 ± 0.016 | 0.56–0.79 | 0.625 | 0.636 | 0.590 | 0.667 |
| B. Chunk KT-Former, time RoPE | baseline | 0.668 ± 0.011 | 0.56–0.78 | 0.623 | 0.633 | 0.598 | 0.656 |
| C. Hierarchical KT-Former, time RoPE | proposed | 0.624 ± 0.028 | 0.52–0.73 | 0.597 | 0.606 | 0.581 | 0.622 |
| D. Hierarchical, no positional encoding | ablation | 0.638 ± 0.023 | 0.53–0.75 | 0.603 | 0.613 | 0.581 | 0.633 |
| E. Hierarchical, time RoPE, no key tokens | ablation | 0.536 ± 0.026 | 0.42–0.66 | 0.532 | 0.542 | 0.504 | 0.567 |
| F. Gradient Boosting, summary statistics | baseline | 0.626 ± 0.036 | 0.51–0.74 | 0.590 | 0.633 | 0.393 | 0.789 |

## Pre-backspace slowdown (gap ÷ person's own median gap)

| Gap position | Median ratio | IQR | % of people slower than normal | Wilcoxon p |
|---|---|---|---|---|
| -6 | 1.00 | 0.96–1.04 | 42% | 7.3e-01 |
| -5 | 0.99 | 0.95–1.05 | 45% | 3.1e-01 |
| -4 | 0.98 | 0.94–1.02 | 33% | 2.5e-03 |
| -3 | 1.00 | 0.94–1.05 | 46% | 3.4e-01 |
| -2 | 1.06 | 0.99–1.12 | 69% | 3.4e-04 |
| -1 | 2.73 | 2.42–3.06 | 100% | 8.3e-18 |
