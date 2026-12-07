"""Tests for data loading, features, grouping, labels and leakage. Run: python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from kinematics import (ALPHA, BACKSPACE, OTHER, PAUSE_MS, PUNCT, SPACE, build_chunks, key_category,
                        load_events, summary_features)
from run_all import make_folds
from train import build_index, group_chunks, normalise, participant_labels


def test_key_categories():
    assert key_category("a") == ALPHA and key_category("7") == ALPHA
    assert key_category("Space") == SPACE and key_category("Backspace") == BACKSPACE
    assert key_category(",") == PUNCT and key_category('"') == PUNCT
    assert key_category("Shift") == OTHER and key_category("CapsLock") == OTHER


def test_load_events_units_and_missing_last_key(synthetic_dir):
    ev = load_events(synthetic_dir / "free-text.csv")
    raw = pd.read_csv(synthetic_dir / "free-text.csv", keep_default_na=False, dtype=str)
    assert len(ev) == len(raw) == 8 * 2 * 160
    assert ev["ht_ms"].iloc[0] == pytest.approx(float(raw["DU.key1.key1"].iloc[0]) * 1000)  # seconds -> ms
    last = ev.groupby(["subject_id", "session"]).tail(1)
    assert last["iki_ms"].isna().all() and last["ft_ms"].isna().all()   # kept as NaN, never filled with 0
    assert ev["ht_ms"].notna().all()
    assert not ev["malformed_row"].any()


def test_unescaped_quote_row_is_flagged(tmp_path):
    p = tmp_path / "free-text.csv"
    p.write_text("participant,session,key1,key2,DU.key1.key1,DD.key1.key2,DU.key1.key2,UD.key1.key2,UU.key1.key2 ,\n"
                 # copied pattern of free-text.csv lines 23483-23484: a raw " key, no escaping
                 "p001,1,a,\",0.1,0.2,0.3,0.1,0.2,\n"
                 "p001,1,\",b,0.1,0.2,0.3,0.1,0.2\n"
                 "p001,1,b,c,0.1,0.2,0.3,0.1,0.2,\n")
    ev = load_events(p)
    assert ev["malformed_row"].sum() == 1
    assert ev.loc[ev["malformed_row"], "ht_ms"].isna().all()


def test_build_chunks_features_sessions_and_tau(synthetic_dir):
    ev = load_events(synthetic_dir / "free-text.csv")
    ch = build_chunks(ev, chunk_len=32)
    # 160 keys per session -> 5 chunks, but the last one holds the NaN last key -> 4 kept per session
    assert len(ch["subject"]) == 8 * 2 * 4
    assert set(ch["session"]) == {1, 2}
    assert ch["x"].shape == (64, 32, 4) and ch["cat"].shape == (64, 32) and ch["tau"].shape == (64, 32)
    first = ev[(ev.subject_id == "p001") & (ev.session == 1)].sort_values("event_idx").iloc[:32]
    np.testing.assert_allclose(ch["x"][0, :, 0], np.log1p(first["ht_ms"].to_numpy()), rtol=1e-5)
    np.testing.assert_allclose(ch["x"][0, :, 1], np.log1p(np.clip(first["ft_ms"].to_numpy(), 0, None)), rtol=1e-5)
    np.testing.assert_array_equal(ch["x"][0, :, 3], (first["ft_ms"].to_numpy() > PAUSE_MS).astype(float))
    assert ch["tau"][0, 0] == 0 and np.all(np.diff(ch["tau"][0]) >= 0)   # elapsed time starts at 0, never decreases
    np.testing.assert_allclose(ch["tau"][0, 1], first["iki_ms"].iloc[0] / 1000, rtol=1e-5)
    assert summary_features(ch).shape == (64, 31)


def test_normalise_uses_training_statistics_only():
    rng = np.random.default_rng(0)
    tr, te = rng.normal(size=(10, 5, 4)).astype(np.float32), rng.normal(size=(6, 5, 4)).astype(np.float32)
    a_tr, _ = normalise(tr, te)
    b_tr, _ = normalise(tr, te * 100 + 50)                 # changing the test data ...
    np.testing.assert_array_equal(a_tr, b_tr)              # ... must not change the training data
    np.testing.assert_allclose(a_tr[..., :3].reshape(-1, 3).mean(0), 0, atol=1e-5)
    np.testing.assert_array_equal(a_tr[..., 3], tr[..., 3])  # the 0/1 pause flag is left alone


def test_grouping_index_and_labels():
    split = {"subject": np.array(["p2", "p1", "p1", "p2", "p1"]), "session": np.array([1, 2, 1, 1, 2])}
    groups = group_chunks(split)
    assert groups == {"p1": [[2], [1, 4]], "p2": [[0, 3]]}
    index = build_index(groups, ["p1", "p2"])
    assert index.shape == (2, 2, 2)
    assert index[0].tolist() == [[2, -1], [1, 4]]
    assert index[1].tolist() == [[0, 3], [-1, -1]]          # p2 has one session -> second session padded
    assert participant_labels(["p1", "p2"], np.array([0, 1, 1, 0, 1]), groups).tolist() == [1, 0]
    with pytest.raises(ValueError):
        participant_labels(["p1"], np.array([0, 1, 0, 0, 1]), groups)


def test_folds_have_no_participant_overlap_and_cover_everyone():
    subjects = np.array([f"p{i:03d}" for i in range(99)])
    labels = np.array([1] * 39 + [0] * 60)
    for seed in range(3):
        folds = make_folds(subjects, labels, 5, seed)
        seen = []
        for tr, te in folds:
            assert not set(tr) & set(te)
            assert set(tr) | set(te) == set(subjects)
            frac = labels[np.isin(subjects, te)].mean()
            assert 0.3 < frac < 0.5                         # stratified: about 39/99 female in every fold
            seen += list(te)
        assert sorted(seen) == sorted(subjects)            # every participant is tested exactly once
