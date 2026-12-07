"""run_all.py - the whole KeySense experiment in one command.

    python src/run_all.py --smoke     # quick check: 1 seed, 2 epochs   -> results_hierarchical/smoke/
    python src/run_all.py             # full run:    3 seeds, 10 epochs -> results_hierarchical/full/

Steps: data audit -> pre-backspace analysis -> 128-keystroke chunks -> participant-grouped
stratified 5-fold cross-validation of six models (A-F) -> tables, predictions, charts, log.
An existing output folder is never overwritten (use --out to pick a new one).
"""
import argparse
import json
import sys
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
from evaluate import bootstrap_auc_ci, metrics
from kinematics import build_chunks, load_events, summary_features
from train import average_per_participant, train_chunk_model, train_hierarchical_model

ROOT = Path(__file__).resolve().parents[1]

# The six models compared. "kind" picks the training mode; everything else is passed to the model.
MODELS = {
    "A. Chunk Transformer, index RoPE":         {"role": "baseline", "kind": "chunk", "pos_mode": "index"},
    "B. Chunk KT-Former, time RoPE":            {"role": "baseline", "kind": "chunk", "pos_mode": "time"},
    "C. Hierarchical KT-Former, time RoPE":     {"role": "proposed", "kind": "hier", "pos_mode": "time"},
    "D. Hierarchical, no positional encoding":  {"role": "ablation", "kind": "hier", "pos_mode": "none"},
    "E. Hierarchical, time RoPE, no key tokens": {"role": "ablation", "kind": "hier", "pos_mode": "time",
                                                  "use_key_tokens": False},
    "F. Gradient Boosting, summary statistics": {"role": "baseline", "kind": "gb"},
}


class Log:
    """print() to the screen and to run_log.txt at the same time."""

    def __init__(self, path):
        self.file = open(path, "w")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


def make_folds(subjects, labels, n_folds, seed):
    """Stratified folds over PARTICIPANTS: returns [(train_subjects, test_subjects), ...]."""
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    return [(subjects[tr], subjects[te]) for tr, te in skf.split(subjects, labels)]


def select(chunks, mask):
    return {k: v[mask] for k, v in chunks.items()}


def run_model(cfg, chunks, feats, y, tr, te, seed, epochs):
    """Train one model on the training participants, return {test participant: probability}."""
    kwargs = {k: v for k, v in cfg.items() if k not in ("role", "kind")}
    if cfg["kind"] == "gb":
        return average_per_participant(chunks["subject"][te], run_gb_fold(feats[tr], y[tr], feats[te], seed=seed))
    train_fn = train_chunk_model if cfg["kind"] == "chunk" else train_hierarchical_model
    return train_fn(select(chunks, tr), select(chunks, te), y[tr], seed=seed, epochs=epochs, **kwargs)


def run_experiment(data_dir, out_dir, seeds=3, folds=5, epochs=10, chunk_len=128, models=None, overwrite=False):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise SystemExit(f"{out_dir} already has results; choose another --out (nothing was overwritten).")
    out_dir.mkdir(parents=True, exist_ok=True)
    models = models or MODELS
    log = Log(out_dir / "run_log.txt")
    config = {"seeds": seeds, "folds": folds, "epochs": epochs, "chunk_len": chunk_len,
              "label": "gender (Female=1, Male=0) - proxy task, not depression",
              "models": {n: {k: v for k, v in c.items()} for n, c in models.items()},
              "torch": torch.__version__, "python": sys.version.split()[0]}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    t_start = time.time()

    # 1. data + audit
    log("[1/4] loading and auditing data ...")
    events = load_events(Path(data_dir) / "free-text.csv")
    demo = pd.read_csv(Path(data_dir) / "demographics.csv")
    rep = audit(events, demo, out_dir / "audit.json")
    log(f"      {rep['n_events']:,} keystrokes, {rep['n_subjects']} people, {rep['n_sessions']} sessions; "
        f"{rep['malformed_rows_unescaped_quote_key']} malformed rows flagged")

    # 2. pre-backspace slowdown
    log("[2/4] pre-backspace slowdown analysis ...")
    per_subj, tests = pre_backspace_profile(events)
    per_subj.to_csv(out_dir / "pre_backspace_per_subject.csv", index=False)
    (out_dir / "pre_backspace_tests.json").write_text(json.dumps({str(k): v for k, v in tests.items()}, indent=2))
    plot_pre_backspace(tests, len(per_subj), out_dir)

    # 3. chunks + labels
    log("[3/4] building keystroke chunks ...")
    chunks = build_chunks(events, chunk_len=chunk_len)
    possible = int(events.groupby(["subject_id", "session"]).size().floordiv(chunk_len).sum())
    label_of = dict(zip(demo["participant"], (demo["gender"] == "Female").astype(int)))
    y = np.array([label_of[s] for s in chunks["subject"]])
    feats = summary_features(chunks).to_numpy()
    subjects = np.array(sorted(set(chunks["subject"])))
    y_subj = np.array([label_of[s] for s in subjects])
    log(f"      {len(y):,} chunks of {chunk_len} keystrokes ({possible - len(y)} skipped for missing values); "
        f"{y_subj.sum()} female / {len(y_subj) - y_subj.sum()} male participants")

    # 4. cross-validation
    log(f"[4/4] {folds}-fold participant-grouped CV x {seeds} seed(s), {epochs} epochs ...")
    rows = []
    for seed in range(seeds):
        for fold, (tr_s, te_s) in enumerate(make_folds(subjects, y_subj, folds, seed)):
            assert not set(tr_s) & set(te_s), "a participant is in both train and test"
            tr = np.isin(chunks["subject"], tr_s)
            te = np.isin(chunks["subject"], te_s)
            for name, cfg in models.items():
                t0 = time.time()
                probs = run_model(cfg, chunks, feats, y, tr, te, seed, epochs)
                assert set(probs) == set(te_s), "predictions do not match the test participants"
                rows += [{"model": name, "role": cfg["role"], "seed": seed, "fold": fold, "subject": s,
                          "label": label_of[s], "prob": p} for s, p in probs.items()]
                log(f"      seed {seed} fold {fold} {name:<44s} {time.time() - t0:6.1f}s")

    preds = pd.DataFrame(rows)
    preds.to_csv(out_dir / "predictions_per_fold.csv", index=False)
    res, avg = summarise(preds, models)
    res.to_csv(out_dir / "metrics.csv", index=False)
    avg.to_csv(out_dir / "subject_predictions.csv", index=False)
    plot_auc(res, out_dir)
    write_markdown(res, tests, rep, config, len(y), y_subj, out_dir)
    log(f"\nfinished in {(time.time() - t_start) / 60:.1f} min\n")
    log((out_dir / "results.md").read_text())
    return res


def summarise(preds, models):
    """Metrics per seed (mean ± sd) + bootstrap CI on the seed-averaged participant probabilities."""
    rows, avgs = [], []
    for name in models:
        p = preds[preds["model"] == name]
        per_seed = [metrics(g["label"], g["prob"]) for _, g in p.groupby("seed")]
        avg = p.groupby("subject").agg(label=("label", "first"), prob=("prob", "mean")).reset_index()
        lo, hi = bootstrap_auc_ci(avg["label"], avg["prob"])
        row = {"model": name, "role": models[name]["role"]}
        for k in per_seed[0]:
            vals = [m[k] for m in per_seed]
            row[k], row[k + "_sd"] = float(np.mean(vals)), float(np.std(vals))
        row["auc_ci_low"], row["auc_ci_high"] = lo, hi
        rows.append(row)
        avgs.append(avg.assign(model=name))
    return pd.DataFrame(rows), pd.concat(avgs)


def plot_pre_backspace(tests, n, out_dir):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    med = [tests[o]["median_ratio"] for o in OFFSETS]
    lo = [tests[o]["q25"] for o in OFFSETS]
    hi = [tests[o]["q75"] for o in OFFSETS]
    ax.fill_between(OFFSETS, lo, hi, color="#2a6fdb", alpha=0.15, label="middle 50% of people")
    ax.plot(OFFSETS, med, "o-", color="#2a6fdb", label="median across people")
    ax.axhline(1.0, color="grey", ls="--", lw=1, label="own normal typing speed")
    ax.set_xticks(OFFSETS)
    ax.set_xticklabels([f"{o}" for o in OFFSETS[:-1]] + ["-1\n(gap to\nBackspace)"])
    ax.set_xlabel("keystroke gap position before a correction")
    ax.set_ylabel("gap / person's median gap")
    ax.set_title(f"Typing rhythm before a Backspace (n = {n} people)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "pre_backspace_slowdown.png", dpi=200)
    plt.close(fig)


def plot_auc(res, out_dir):
    colours = {"proposed": "#2a6fdb", "baseline": "#9aa5b1", "ablation": "#cfd5db"}
    r = res.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    err = np.array([r["auc"] - r["auc_ci_low"], r["auc_ci_high"] - r["auc"]])
    ax.barh(r["model"], r["auc"], xerr=err, color=[colours[x] for x in r["role"]], capsize=3)
    ax.axvline(0.5, color="grey", ls="--", lw=1)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("participant-level ROC-AUC (95% bootstrap CI)")
    ax.set_title("Gender proxy task: unseen participants")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours.values()]
    ax.legend(handles, colours.keys(), fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison_auc.png", dpi=200)
    plt.close(fig)


def write_markdown(res, tests, rep, config, n_chunks, y_subj, out_dir):
    L = ["# KeySense results: KeyRecs proxy experiment (v2, hierarchical)", "",
         f"Data: {rep['n_events']:,} keystrokes, {rep['n_subjects']} participants, "
         f"{n_chunks:,} chunks of {config['chunk_len']} keystrokes.",
         f"Proxy label: gender ({int(y_subj.sum())} female / {int(len(y_subj) - y_subj.sum())} male). "
         "This is NOT a depression label.",
         f"{config['folds']}-fold participant-grouped stratified CV, {config['seeds']} seed(s), "
         f"{config['epochs']} epochs. No participant appears in both training and test data.", "",
         "## Model comparison (participant level, mean ± sd over seeds)", "",
         "| Model | Role | AUC | AUC 95% CI | Macro-F1 | Accuracy | Sensitivity | Specificity |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        L.append(f"| {r['model']} | {r['role']} | {r['auc']:.3f} ± {r['auc_sd']:.3f} | "
                 f"{r['auc_ci_low']:.2f}–{r['auc_ci_high']:.2f} | {r['macro_f1']:.3f} | {r['accuracy']:.3f} | "
                 f"{r['sensitivity']:.3f} | {r['specificity']:.3f} |")
    L += ["", "## Pre-backspace slowdown (gap ÷ person's own median gap)", "",
          "| Gap position | Median ratio | IQR | % of people slower than normal | Wilcoxon p |",
          "|---|---|---|---|---|"]
    for o in OFFSETS:
        t = tests[o]
        L.append(f"| {o} | {t['median_ratio']:.2f} | {t['q25']:.2f}–{t['q75']:.2f} | "
                 f"{100 * t['share_slower']:.0f}% | {t['wilcoxon_p']:.1e} |")
    (out_dir / "results.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Run the KeySense experiment.")
    ap.add_argument("--smoke", action="store_true", help="quick check: 1 seed, 2 epochs")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--data", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=None, help="output folder (default: results_hierarchical/full or /smoke)")
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.epochs = 1, 2
    out = args.out or ROOT / "results_hierarchical" / ("smoke" if args.smoke else "full")
    run_experiment(args.data, out, args.seeds, args.folds, args.epochs)


if __name__ == "__main__":
    main()
