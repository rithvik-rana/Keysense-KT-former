"""analysis.py - does typing slow down right before a correction (Backspace)?

For every correction (first Backspace of a run) we look at the press-to-press gaps (IKI) of
the 6 keystrokes leading up to it. Offset -1 is the gap ending at the Backspace press
(noticing the error); offset -2 is the gap ending at the erroneous key itself.
Each gap is divided by that participant's own median gap, so 1.0 = their normal speed.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from kinematics import BACKSPACE, SLEEP_GAP_MS

OFFSETS = [-6, -5, -4, -3, -2, -1]


def pre_backspace_profile(events: pd.DataFrame):
    rows = []
    for subj, g in events.groupby("subject_id", sort=False):
        ratios = {o: [] for o in OFFSETS}
        normal = []
        for _, s in g.groupby("session", sort=False):
            s = s.sort_values("event_idx")
            cat = s["key_cat"].to_numpy()
            iki = np.clip(s["iki_ms"].to_numpy(), 0, SLEEP_GAP_MS)
            # gap ending at event j is iki[j-1]
            is_bs = cat == BACKSPACE
            first_bs = [j for j in range(7, len(cat)) if is_bs[j] and not is_bs[j - 1]]
            near = np.zeros(len(cat), bool)
            for j in first_bs:
                near[max(0, j - 7):j + 1] = True
                window = cat[j - 7:j]
                if (window == BACKSPACE).any():       # skip if another correction is inside the window
                    continue
                for o in OFFSETS:
                    ratios[o].append(iki[j + o])
            normal.extend(iki[:-1][~near[1:] & ~is_bs[1:] & ~is_bs[:-1]])
        base = np.median(normal)
        row = {"subject_id": subj, "n_corrections": len(ratios[-1]), "baseline_ms": base}
        for o in OFFSETS:
            row[f"off{o}"] = np.median(ratios[o]) / base if ratios[o] else np.nan
        rows.append(row)
    df = pd.DataFrame(rows).dropna()

    tests = {}
    for o in OFFSETS:
        r = df[f"off{o}"].to_numpy()
        r = r[r > 0]                                     # a 0 ms median gap cannot be log-transformed
        stat = wilcoxon(np.log(r))                       # H0: median ratio == 1
        tests[o] = {"median_ratio": float(np.median(r)), "q25": float(np.percentile(r, 25)),
                    "q75": float(np.percentile(r, 75)), "share_slower": float((r > 1).mean()),
                    "wilcoxon_p": float(stat.pvalue)}
    return df, tests
