"""Shared test helpers: a tiny synthetic dataset written in exactly the KeyRecs file format."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

HEADER = ("participant,session,key1,key2,DU.key1.key1,DD.key1.key2,DU.key1.key2,"
          "UD.key1.key2,UU.key1.key2 ,\n")
KEYS = list("etaoinshrdlu") + ["Space"] * 4 + ["Backspace", "Shift", ","]


def _csv_key(k):
    return '","' if k == "," else k


def write_synthetic_keyrecs(folder, n_subjects=8, keys_per_session=160, seed=0):
    """Write free-text.csv + demographics.csv. Half the participants are 'Female' and hold keys longer."""
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lines, demo = [HEADER], ["participant,handedness,age,gender,nationality\n"]
    for i in range(n_subjects):
        pid = f"p{i + 1:03d}"
        female = i % 2 == 0
        demo.append(f"{pid},Right-Handed,{20 + i},{'Female' if female else 'Male'},Testland\n")
        for sess in (1, 2):
            keys = rng.choice(KEYS, size=keys_per_session)
            ht = rng.uniform(0.07, 0.12, size=keys_per_session) + (0.03 if female else 0.0)
            dd = rng.uniform(0.1, 0.4, size=keys_per_session)
            for j in range(keys_per_session):
                k1 = _csv_key(keys[j])
                if j == keys_per_session - 1:                   # last key of a session: no next key
                    lines.append(f"{pid},{sess},{k1},,{ht[j]:.3f},,,,,\n")
                    continue
                k2 = _csv_key(keys[j + 1])
                du12, ud, uu = dd[j] + ht[j + 1], dd[j] - ht[j], dd[j] + ht[j + 1] - ht[j]
                lines.append(f"{pid},{sess},{k1},{k2},{ht[j]:.3f},{dd[j]:.3f},{du12:.3f},{ud:.3f},{uu:.3f},\n")
    (folder / "free-text.csv").write_text("".join(lines))
    (folder / "demographics.csv").write_text("".join(demo))
    return folder


@pytest.fixture
def synthetic_dir(tmp_path):
    return write_synthetic_keyrecs(tmp_path / "data")
