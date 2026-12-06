"""evaluate.py - subject-level metrics and bootstrap confidence intervals (report FR-06)."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def subject_level(subjects, y_chunk, p_chunk) -> pd.DataFrame:
    """Average chunk probabilities per subject -> one prediction per person."""
    df = pd.DataFrame({"subject": subjects, "y": y_chunk, "p": p_chunk})
    return df.groupby("subject").agg(y=("y", "first"), p=("p", "mean")).reset_index()


def metrics(y, p, threshold=0.5) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    tp = ((pred == 1) & (y == 1)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    return {
        "auc": roc_auc_score(y, p),
        "macro_f1": f1_score(y, pred, average="macro"),
        "accuracy": accuracy_score(y, pred),
        "sensitivity": tp / max((y == 1).sum(), 1),
        "specificity": tn / max((y == 0).sum(), 1),
    }


def bootstrap_auc_ci(y, p, n_boot=1000, seed=0):
    """Stratified subject bootstrap 95% CI for AUC."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))
