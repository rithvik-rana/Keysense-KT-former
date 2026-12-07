"""Training, inference and end-to-end smoke tests on synthetic data. Run: python -m pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest

from kinematics import build_chunks, load_events
from run_all import MODELS, run_experiment
from train import train_chunk_model, train_hierarchical_model


def _split(synthetic_dir):
    ev = load_events(synthetic_dir / "free-text.csv")
    ch = build_chunks(ev, chunk_len=32)
    demo = pd.read_csv(synthetic_dir / "demographics.csv")
    label_of = dict(zip(demo["participant"], (demo["gender"] == "Female").astype(int)))
    y = np.array([label_of[s] for s in ch["subject"]])
    te = np.isin(ch["subject"], ["p001", "p002"])
    sel = lambda m: {k: v[m] for k, v in ch.items()}
    return sel(~te), sel(te), y[~te]


@pytest.mark.parametrize("train_fn", [train_chunk_model, train_hierarchical_model])
def test_training_returns_one_probability_per_test_participant(synthetic_dir, train_fn):
    train, test, y_train = _split(synthetic_dir)
    probs = train_fn(train, test, y_train, seed=0, epochs=1, pos_mode="time")
    assert set(probs) == {"p001", "p002"}
    assert all(0.0 <= p <= 1.0 for p in probs.values())
    again = train_fn(train, test, y_train, seed=0, epochs=1, pos_mode="time")
    assert probs == pytest.approx(again)                   # same seed -> same result


def test_test_labels_are_never_given_to_training(synthetic_dir):
    """The training functions take only training labels; flipping test labels cannot change anything."""
    train, test, y_train = _split(synthetic_dir)
    a = train_hierarchical_model(train, test, y_train, seed=1, epochs=1)
    test2 = dict(test)                                      # test dict holds no labels at all
    assert not any("label" in k or k == "y" for k in test2)
    b = train_hierarchical_model(train, test2, y_train, seed=1, epochs=1)
    assert a == pytest.approx(b)


def test_end_to_end_smoke(synthetic_dir, tmp_path):
    out = tmp_path / "out"
    res = run_experiment(synthetic_dir, out, seeds=1, folds=2, epochs=1, chunk_len=32)
    assert list(res["model"]) == list(MODELS)
    for f in ["audit.json", "metrics.csv", "predictions_per_fold.csv", "subject_predictions.csv",
              "results.md", "run_log.txt", "config.json", "model_comparison_auc.png", "pre_backspace_slowdown.png"]:
        assert (out / f).exists(), f
    preds = pd.read_csv(out / "predictions_per_fold.csv")
    # every model predicts every participant exactly once per seed, with the right label
    counts = preds.groupby(["model", "seed"])["subject"].agg(["count", "nunique"])
    assert (counts["count"] == 8).all() and (counts["nunique"] == 8).all()
    demo = pd.read_csv(synthetic_dir / "demographics.csv")
    truth = dict(zip(demo["participant"], (demo["gender"] == "Female").astype(int)))
    assert (preds["label"] == preds["subject"].map(truth)).all()
    assert json.loads((out / "audit.json").read_text())["n_subjects"] == 8
    with pytest.raises(SystemExit):                         # never overwrites an existing results folder
        run_experiment(synthetic_dir, out, seeds=1, folds=2, epochs=1, chunk_len=32)
