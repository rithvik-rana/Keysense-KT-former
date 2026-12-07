"""audit.py - data integrity checks before any modelling (report FR-01).

Problems are counted and reported, never silently "fixed" by replacing with zero.
"""
import json

import numpy as np

from kinematics import CATEGORY_NAMES, PAUSE_MS, SLEEP_GAP_MS

REQUIRED = ["subject_id", "session", "key_cat", "ht_ms", "iki_ms", "ft_ms"]


def audit(events, demographics, out_path=None) -> dict:
    missing_cols = [c for c in REQUIRED if c not in events.columns]
    if missing_cols:
        raise ValueError(f"missing columns: {missing_cols}")

    report = {
        "n_events": int(len(events)),
        "n_subjects": int(events["subject_id"].nunique()),
        "n_sessions": int(events.groupby(["subject_id", "session"]).ngroups),
        "subjects_without_demographics": sorted(set(events["subject_id"]) - set(demographics["participant"])),
        "missing_values": {c: int(events[c].isna().sum()) for c in ["ht_ms", "iki_ms", "ft_ms"]},
        "missing_iki_last_keystroke_of_session": int(
            events.groupby(["subject_id", "session"])["iki_ms"].apply(lambda s: s.iloc[-1:].isna().sum()).sum()),
        "malformed_rows_unescaped_quote_key": int(events.get("malformed_row", False).sum()),
        "sessions_per_subject": {str(k): int(v) for k, v in
                                 events.groupby("subject_id")["session"].nunique().value_counts().items()},
        "negative_hold_time": int((events["ht_ms"] < 0).sum()),
        "negative_flight_time_key_overlap": int((events["ft_ms"] < 0).sum()),
        "negative_iki": int((events["iki_ms"] < 0).sum()),
        "pauses_over_2s": int((events["ft_ms"] > PAUSE_MS).sum()),
        "gaps_over_30s_capped": int((events["iki_ms"] > SLEEP_GAP_MS).sum()),
        "events_per_subject": {
            "min": int(events.groupby("subject_id").size().min()),
            "median": int(events.groupby("subject_id").size().median()),
            "max": int(events.groupby("subject_id").size().max()),
        },
        "key_category_counts": {
            CATEGORY_NAMES[k]: int(v) for k, v in events["key_cat"].value_counts().sort_index().items()
        },
        "hold_time_ms_median": float(np.nanmedian(events["ht_ms"])),
        "flight_time_ms_median": float(np.nanmedian(events["ft_ms"])),
    }
    if out_path:
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
    return report
