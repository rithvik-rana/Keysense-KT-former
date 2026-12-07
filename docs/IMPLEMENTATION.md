# KeySense: technical implementation summary (v2)

## 1. What the code does, in order

1. **Load** (`kinematics.load_events`): reads `free-text.csv` as text, converts seconds → ms, maps every
   key to one of 5 categories (ALPHA, SPACE, BACKSPACE, PUNCT, OTHER). No typed text is kept.
2. **Audit** (`audit.audit`): counts missing values, malformed rows, negative times, long pauses → `audit.json`.
3. **Pre-backspace analysis** (`analysis.pre_backspace_profile`): for each correction, divides the 6 gaps
   before it by the person's own median gap; Wilcoxon test per position.
4. **Chunks** (`kinematics.build_chunks`): each session is cut into 128-keystroke chunks. Each keystroke
   becomes `[log(1+HT), log(1+FT), log(1+IKI), pause flag]`, its key category, and elapsed time `tau`.
   Each chunk keeps its participant ID and session ID.
5. **Folds** (`run_all.make_folds`): stratified 5-fold split over **participants** (not chunks), one split per
   seed, shared by all six models.
6. **Train + predict** (`train.py`): z-scoring uses training-fold statistics only. Two modes:
   - `train_chunk_model` (A, B): every chunk is an example labelled with its participant's label;
     test chunk probabilities are averaged per participant.
   - `train_hierarchical_model` (C, D, E): every participant is one example. `build_index` packs each
     participant's chunks into a padded `(participants, sessions, chunks)` index; `HierarchicalKTFormer`
     encodes the chunks, `SessionHierarchicalAggregator` pools chunks → session and sessions → participant,
     and the head gives one logit per participant.
   - F: `baselines.run_gb_fold` (31 summary statistics, fold-internal scaling + mutual-information selection).
   All return `{participant: probability}`.
7. **Evaluate** (`run_all.summarise`, `evaluate.py`): per seed, participant-level AUC, macro-F1, accuracy,
   sensitivity, specificity (threshold 0.5); mean ± sd over seeds; 95% CI by stratified participant
   bootstrap (1,000 resamples) on the seed-averaged probabilities.

## 2. Leakage and correctness safeguards

| Risk | Safeguard | Where it is checked |
|---|---|---|
| Same person in train and test | folds are made over participants; `assert` in every fold | `run_all.run_experiment`, `test_folds_have_no_participant_overlap_and_cover_everyone` |
| Test data in normalisation | mean/sd from training chunks only | `test_normalise_uses_training_statistics_only` |
| Test labels used in training | training functions never receive test labels | `test_test_labels_are_never_given_to_training` |
| One person with two labels | `participant_labels` raises an error | `test_grouping_index_and_labels` |
| Sessions mixed up | chunks keep `session`; grouping sorted by session | `test_build_chunks_features_sessions_and_tau`, `test_grouping_index_and_labels` |
| Padding changing results | masks in encoder and both pools | `test_ktformer_forward_backward_and_padding_mask`, `test_session_aggregator_shapes_and_masking` |
| Predictions misaligned with labels | predictions stored by participant ID; `assert` set of predicted = set of test participants; labels looked up by ID | `run_all.run_experiment`, `test_end_to_end_smoke` |
| Missing values hidden as 0 | kept as NaN, chunk skipped, counted in audit | `test_load_events_units_and_missing_last_key`, `test_unescaped_quote_row_is_flagged` |
| Old results overwritten | `run_experiment` refuses a non-empty output folder | `test_end_to_end_smoke` |

## 3. Fixed settings (chosen in advance, no tuning on test participants)

d = 64, 4 heads, 2 layers, FFN 128, dropout 0.2, AdamW lr 3e-4, weight decay 1e-2, cosine schedule,
gradient clipping 1.0, 10 epochs, label smoothing 0.05, positive-class weight = #negatives / #positives.
Batch size: 64 chunks (chunk mode) or 4 participants (hierarchical mode). Time RoPE uses
position = elapsed seconds × 10 (one step per 100 ms). Seeds 0, 1, 2.

## 4. Audit of the code found before v2

Issues found in the uncommitted work on `feature/session-aggregation` and in v1:

1. `train.py` had been rewritten so that **every** neural model trained hierarchically. The chunk-level
   models no longer existed, so the table rows "Transformer, index RoPE" and "KT-Former, time RoPE (ours)"
   were mislabelled, and there was no fair comparison. → Both modes restored side by side.
2. The quick run of that version **overwrote the committed v1 full-run results** in `results/` (1 seed,
   3 epochs). A copy was in `results_quick_session_aggregation/`. → `results/` restored from git; the
   quick folder kept with a `NOTE.md` (its `run_log.txt` is actually the v1 log, not that run's).
3. Hierarchical batching was written with nested Python lists and a dictionary of tensors (~200 lines).
   → Replaced by one padded index tensor (`build_index`) and `HierarchicalKTFormer.forward` (~15 lines).
4. The session mask was passed separately and could disagree with the chunk mask. → Derived from the
   chunk mask inside the aggregator.
5. 13 rows in `free-text.csv` are merged with the next row because the `"` key is not escaped in the file;
   pandas also warned about mixed column types. → File read as text; rows flagged `malformed_row` and
   counted in the audit; affected chunks skipped (as before, but now visible).
6. The hour-of-day `HierarchicalAggregator` suggests 24-hour modelling that the data cannot support.
   → Kept for future work, clearly marked unused; README states the limitation.
7. Only 5 shallow tests. → 17 tests covering data, models, leakage and an end-to-end run.
8. `run_all.py` overwrote its output folder every run. → Output folders are now never overwritten.

## 5. Files changed and why

| File | Change | Why |
|---|---|---|
| `src/kt_former.py` | rewrote `SessionHierarchicalAggregator` (mask from chunks, returns weights); added `HierarchicalKTFormer`; documented unused `HierarchicalAggregator`. `KTFormer` unchanged | proposed model C as one clear module; keep A/B identical to v1 |
| `src/train.py` | two modes: `train_chunk_model` (v1 logic) and `train_hierarchical_model`; helpers `group_chunks`, `build_index`, `participant_labels`, `average_per_participant` | fair comparison; simpler hierarchical batching; label consistency check |
| `src/kinematics.py` | read CSV as text, flag malformed rows; `build_chunks` keeps session IDs | transparent data handling; needed for session pooling |
| `src/audit.py` | adds last-key missing count, malformed-row count, sessions per participant | dataset limitations visible in `audit.json` |
| `src/run_all.py` | six named models A-F with roles; participant-level predictions; `predictions_per_fold.csv`, `config.json`, `pre_backspace_tests.json`, log file; `--smoke`; never overwrites; leakage asserts | requirements 3, 4, 6 |
| `src/demo.py` | new | teacher demonstration |
| `tests/conftest.py`, `tests/test_data.py`, `tests/test_models.py`, `tests/test_pipeline.py` | new (replace `tests/test_kt_former.py`) | requirement 5 |
| `pytest.ini` | new | hide third-party deprecation warnings in test output |
| `README.md` | rewritten | requirement 7 |
| `docs/IMPLEMENTATION.md` | new | this summary |
| `results_quick_session_aggregation/NOTE.md` | new | explains that folder |
| `results_hierarchical/smoke/`, `results_hierarchical/full/` | new result folders | v2 results; `results/` (v1) untouched |

Unchanged: `src/evaluate.py`, `src/baselines.py`, `src/analysis.py`, `requirements.txt`, `data/raw/*`, `results/*`.
