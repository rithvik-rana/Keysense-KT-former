"""kinematics.py - turn raw keystroke logs into model inputs.

KeyRecs free-text format (one row = one keystroke "key1" followed by "key2"), all times in seconds:
    DU.key1.key1  -> hold time of key1          (HT)
    DD.key1.key2  -> press-to-press interval    (IKI)
    UD.key1.key2  -> release-to-press interval  (FT, flight time; can be negative when keys overlap)

Two outputs are produced from the same fixed-length windows ("chunks") of keystrokes:
  * event tensors for the Transformers (key category + 4 timing channels + elapsed time tau)
  * one row of summary statistics per chunk for the tabular baseline
No typed text is used: each key is reduced to one of 5 coarse categories.
"""
import numpy as np
import pandas as pd
from scipy import stats

PAD, ALPHA, SPACE, BACKSPACE, PUNCT, OTHER = range(6)
CATEGORY_NAMES = ["PAD", "ALPHA", "SPACE", "BACKSPACE", "PUNCT", "OTHER"]
N_CATEGORIES = 6

PAUSE_MS = 2000.0        # flight time above this is a "hesitation pause" (paper Eq. 4)
SLEEP_GAP_MS = 30000.0   # gaps above this are treated as the user leaving the keyboard


def key_category(key: str) -> int:
    if key == "Space":
        return SPACE
    if key == "Backspace":
        return BACKSPACE
    if len(key) == 1:
        return ALPHA if key.isalnum() else PUNCT
    return OTHER  # Shift, CapsLock, Control, arrows, ...


def load_events(path) -> pd.DataFrame:
    """Load free-text.csv into a tidy event table (times in milliseconds).

    Known data issues, kept visible rather than hidden:
      * the last keystroke of every session has no next key, so its IKI/FT are empty (NaN);
      * when the typed key was a double quote ("), the file does not escape it, so the CSV reader
        merges that row with the next one. Those rows are flagged `malformed_row` and their hold
        time is NaN; chunks containing any NaN are skipped in build_chunks.
    """
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    df = df[[c for c in df.columns if c and not c.startswith("Unnamed")]]
    out = pd.DataFrame({
        "subject_id": df["participant"],
        "session": df["session"].astype(int),
        "key_cat": df["key1"].map(key_category).astype(np.int64),
        "next_cat": df["key2"].map(key_category).astype(np.int64),
        "ht_ms": pd.to_numeric(df["DU.key1.key1"], errors="coerce") * 1000,
        "iki_ms": pd.to_numeric(df["DD.key1.key2"], errors="coerce") * 1000,
        "ft_ms": pd.to_numeric(df["UD.key1.key2"], errors="coerce") * 1000,
        "malformed_row": df["key2"].str.contains("\n", regex=False),
    })
    out["event_idx"] = out.groupby(["subject_id", "session"]).cumcount()
    return out


def log_ms(v):
    """u = log(1 + max(0, ms)); missing stays missing (NaN), never silently zero."""
    return np.log1p(np.clip(v, 0, None))



def build_chunks(events: pd.DataFrame, chunk_len: int = 128):
    """Cut every session into non-overlapping windows of chunk_len keystrokes.

    Each chunk retains its participant and session ID so that chunks
    can later be aggregated into session-level representations.
    """
    cats, feats, taus = [], [], []
    subjects, sessions = [], []

    for (subj, sess), g in events.groupby(
        ["subject_id", "session"], sort=False
    ):
        g = g.sort_values("event_idx")
        n = len(g) // chunk_len

        for c in range(n):
            w = g.iloc[c * chunk_len:(c + 1) * chunk_len]

            # Skip chunks containing missing timing measurements.
            if w[["ht_ms", "iki_ms", "ft_ms"]].isna().any().any():
                continue

            ht = w["ht_ms"].to_numpy()
            ft = w["ft_ms"].to_numpy()
            iki = w["iki_ms"].to_numpy()

            gap = np.clip(iki, 0, SLEEP_GAP_MS)

            tau = np.concatenate(
                [[0.0], np.cumsum(gap[:-1])]
            ) / 1000.0

            x = np.stack([
                log_ms(ht),
                log_ms(ft),
                log_ms(iki),
                (ft > PAUSE_MS).astype(float)
            ], axis=1)

            cats.append(w["key_cat"].to_numpy())
            feats.append(x)
            taus.append(tau)

            subjects.append(subj)
            sessions.append(int(sess))

    return {
        "cat": np.asarray(cats, dtype=np.int64),
        "x": np.asarray(feats, dtype=np.float32),
        "tau": np.asarray(taus, dtype=np.float32),
        "subject": np.asarray(subjects),
        "session": np.asarray(sessions, dtype=np.int64),
    }



def _describe(v, prefix):
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    return {
        f"{prefix}_mean": v.mean(), f"{prefix}_median": q50, f"{prefix}_std": v.std(),
        f"{prefix}_q25": q25, f"{prefix}_q75": q75, f"{prefix}_iqr": q75 - q25,
        f"{prefix}_skew": stats.skew(v), f"{prefix}_kurt": stats.kurtosis(v),
        f"{prefix}_absdiff": np.abs(np.diff(v)).mean(),
    }


def summary_features(chunks) -> pd.DataFrame:
    """Fadul-style tabular features: distribution statistics per chunk (order is thrown away)."""
    rows = []
    for cat, x, tau in zip(chunks["cat"], chunks["x"], chunks["tau"]):
        r = {}
        r.update(_describe(x[:, 0], "ht"))
        r.update(_describe(x[:, 1], "ft"))
        r.update(_describe(x[:, 2], "iki"))
        r["backspace_ratio"] = (cat == BACKSPACE).mean()
        r["space_ratio"] = (cat == SPACE).mean()
        r["pause_ratio"] = x[:, 3].mean()
        r["duration_s"] = tau[-1]
        rows.append(r)
    return pd.DataFrame(rows)
