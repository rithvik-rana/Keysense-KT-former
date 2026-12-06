"""run_all.py - the whole KeySense pipeline in one command.

    python src/run_all.py            # full run (3 seeds x 5 folds)
    python src/run_all.py --quick    # fast smoke test (1 seed, 3 epochs)

Steps: audit -> pre-backspace analysis -> chunks -> subject-grouped CV with
  GB baseline, Transformer (index RoPE), KT-Former (time RoPE) and two ablations
-> results/results.md, results/*.csv, results/*.png
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from analysis import OFFSETS, pre_backspace_profile
from audit import audit
from baselines import run_gb_fold
from evaluate import bootstrap_auc_ci, metrics, subject_level
from kinematics import build_chunks, load_events, summary_features
from train import train_and_predict

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "results"

MODELS = {
    "GB baseline (summary stats)":        {"kind": "gb"},
    "Transformer, index RoPE":            {"kind": "nn", "pos_mode": "index"},
    "KT-Former, time RoPE (ours)":        {"kind": "nn", "pos_mode": "time"},
    "Ablation: no position":              {"kind": "nn", "pos_mode": "none"},
    "Ablation: time RoPE, no key tokens": {"kind": "nn", "pos_mode": "time", "use_key_tokens": False},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.epochs = 1, 3
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    # 1. data + audit
    print("[1/4] loading and auditing data ...")
    events = load_events(RAW / "free-text.csv")
    demo = pd.read_csv(RAW / "demographics.csv")
    rep = audit(events, demo, OUT / "audit.json")
    print(f"      {rep['n_events']:,} keystrokes, {rep['n_subjects']} people, {rep['n_sessions']} sessions")

    # 2. pre-backspace slowdown
    print("[2/4] pre-backspace slowdown analysis ...")
    per_subj, tests = pre_backspace_profile(events)
    per_subj.to_csv(OUT / "pre_backspace_per_subject.csv", index=False)
    plot_pre_backspace(tests, len(per_subj))

    # 3. chunks + labels (proxy task: gender, Female = 1)
    print("[3/4] building keystroke chunks ...")
    chunks = build_chunks(events, chunk_len=128)
    label_of = dict(zip(demo["participant"], (demo["gender"] == "Female").astype(int)))
    y = np.array([label_of[s] for s in chunks["subject"]])
    feats = summary_features(chunks).to_numpy()
    subjects = np.array(sorted(set(chunks["subject"])))
    y_subj = np.array([label_of[s] for s in subjects])
    print(f"      {len(y):,} chunks of 128 keystrokes; {y_subj.sum()} female / {len(y_subj) - y_subj.sum()} male")

    # 4. subject-grouped cross-validation
    print(f"[4/4] {args.folds}-fold subject-grouped CV x {args.seeds} seeds ...")
    probs = {m: np.zeros((args.seeds, len(y))) for m in MODELS}
    for seed in range(args.seeds):
        skf = StratifiedKFold(args.folds, shuffle=True, random_state=seed)
        for fold, (tr_s, te_s) in enumerate(skf.split(subjects, y_subj)):
            tr = np.isin(chunks["subject"], subjects[tr_s]); te = ~tr
            assert not set(chunks["subject"][tr]) & set(chunks["subject"][te])   # no person in both
            for name, cfg in MODELS.items():
                t0 = time.time()
                if cfg["kind"] == "gb":
                    p = run_gb_fold(feats[tr], y[tr], feats[te], seed=seed)
                else:
                    kw = {k: v for k, v in cfg.items() if k != "kind"}
                    sub = lambda m: {k: v[m] for k, v in chunks.items()}
                    p = train_and_predict(sub(tr), sub(te), y[tr], seed=seed, epochs=args.epochs, **kw)
                probs[name][seed, te] = p
                print(f"      seed {seed} fold {fold} {name:<36s} {time.time() - t0:5.1f}s")

    # results
    rows, pred_rows = [], []
    for name in MODELS:
        per_seed = [metrics(*subject_level(chunks["subject"], y, probs[name][s])[["y", "p"]].T.values)
                    for s in range(args.seeds)]
        avg = subject_level(chunks["subject"], y, probs[name].mean(0))
        lo, hi = bootstrap_auc_ci(avg["y"], avg["p"])
        row = {"model": name}
        for k in per_seed[0]:
            vals = [m[k] for m in per_seed]
            row[k] = np.mean(vals); row[k + "_sd"] = np.std(vals)
        row["auc_ci_low"], row["auc_ci_high"] = lo, hi
        rows.append(row)
        pred_rows.append(avg.assign(model=name))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "metrics.csv", index=False)
    pd.concat(pred_rows).to_csv(OUT / "subject_predictions.csv", index=False)
    plot_auc(res)
    write_markdown(res, tests, rep, args, len(y), y_subj)
    print("\n" + (OUT / "results.md").read_text())


def plot_pre_backspace(tests, n):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    med = [tests[o]["median_ratio"] for o in OFFSETS]
    lo = [tests[o]["q25"] for o in OFFSETS]; hi = [tests[o]["q75"] for o in OFFSETS]
    ax.fill_between(OFFSETS, lo, hi, color="#2a6fdb", alpha=0.15, label="middle 50% of people")
    ax.plot(OFFSETS, med, "o-", color="#2a6fdb", label="median across people")
    ax.axhline(1.0, color="grey", ls="--", lw=1, label="own normal typing speed")
    ax.set_xticks(OFFSETS)
    ax.set_xticklabels([f"{o}" for o in OFFSETS[:-1]] + ["-1\n(gap to\nBackspace)"])
    ax.set_xlabel("keystroke gap position before a correction")
    ax.set_ylabel("gap / person's median gap")
    ax.set_title(f"Typing rhythm before a Backspace (n = {n} people)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "pre_backspace_slowdown.png", dpi=200); plt.close(fig)


def plot_auc(res):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    names = res["model"][::-1]; auc = res["auc"][::-1]
    err = np.array([auc - res["auc_ci_low"][::-1], res["auc_ci_high"][::-1] - auc])
    colors = ["#2a6fdb" if "ours" in n else "#9aa5b1" for n in names]
    ax.barh(names, auc, xerr=err, color=colors, capsize=3)
    ax.axvline(0.5, color="grey", ls="--", lw=1)
    ax.set_xlim(0.3, 1.0); ax.set_xlabel("subject-level ROC-AUC (95% bootstrap CI)")
    ax.set_title("Proxy task on KeyRecs: unseen-person classification")
    fig.tight_layout(); fig.savefig(OUT / "model_comparison_auc.png", dpi=200); plt.close(fig)


def write_markdown(res, tests, rep, args, n_chunks, y_subj):
    L = ["# KeySense results (KeyRecs proxy experiment)", "",
         f"Data: {rep['n_events']:,} keystrokes, {rep['n_subjects']} participants, {n_chunks:,} chunks of 128 keystrokes.",
         f"Proxy label: gender ({int(y_subj.sum())} female / {int(len(y_subj) - y_subj.sum())} male). "
         f"{args.folds}-fold subject-grouped CV, {args.seeds} seed(s), {args.epochs} epochs. "
         "No participant appears in both training and test data.", "",
         "## Model comparison (subject level, mean ± sd over seeds)", "",
         "| Model | AUC | 95% CI | Macro-F1 | Accuracy | Sensitivity | Specificity |",
         "|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        L.append(f"| {r['model']} | {r['auc']:.3f} ± {r['auc_sd']:.3f} | {r['auc_ci_low']:.2f}–{r['auc_ci_high']:.2f} "
                 f"| {r['macro_f1']:.3f} | {r['accuracy']:.3f} | {r['sensitivity']:.3f} | {r['specificity']:.3f} |")
    L += ["", "## Pre-backspace slowdown (gap ÷ person's own median gap)", "",
          "| Gap position | Median ratio | IQR | % of people slower than normal | Wilcoxon p |", "|---|---|---|---|---|"]
    for o in OFFSETS:
        t = tests[o]
        L.append(f"| {o} | {t['median_ratio']:.2f} | {t['q25']:.2f}–{t['q75']:.2f} | {100 * t['share_slower']:.0f}% | {t['wilcoxon_p']:.1e} |")
    (OUT / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
