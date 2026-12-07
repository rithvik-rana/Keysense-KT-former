"""demo.py - a short command-line demonstration of KeySense (about 1 minute).

    python src/demo.py                 # trains the proposed model (C) on one fold and shows everything
    python src/demo.py --model B       # demo another model (A-F)
    python src/demo.py --no-show       # do not open the chart window

Steps: 1 load dataset -> 2 dataset statistics -> 3 train a model on 80% of participants
-> 4 predictions for the 20% it has never seen -> 5 saved model comparison -> 6 chart.
"""
import argparse
import time

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kinematics import CATEGORY_NAMES, build_chunks, load_events, summary_features
from run_all import MODELS, ROOT, make_folds, run_model


def step(n, title):
    print(f"\n{'=' * 70}\n STEP {n}: {title}\n{'=' * 70}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="C", choices=list("ABCDEF"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    name = next(n for n in MODELS if n.startswith(args.model + "."))
    cfg = MODELS[name]

    step(1, "Load the KeyRecs keystroke dataset")
    t0 = time.time()
    events = load_events(ROOT / "data" / "raw" / "free-text.csv")
    demo = pd.read_csv(ROOT / "data" / "raw" / "demographics.csv")
    print(f"loaded {len(events):,} keystrokes in {time.time() - t0:.1f}s")

    step(2, "Dataset statistics")
    print(f"participants        : {events['subject_id'].nunique()}")
    print(f"sessions            : {events.groupby(['subject_id', 'session']).ngroups} (2 per participant)")
    print(f"keystrokes / person : median {int(events.groupby('subject_id').size().median()):,}")
    print(f"median hold time    : {events['ht_ms'].median():.0f} ms")
    print(f"median flight time  : {events['ft_ms'].median():.0f} ms")
    counts = events["key_cat"].value_counts()
    print("key categories      : " + ", ".join(f"{CATEGORY_NAMES[k]} {v:,}" for k, v in counts.items()))
    print(f"proxy label (gender): {(demo['gender'] == 'Female').sum()} female, {(demo['gender'] == 'Male').sum()} male")
    print("NOTE: gender is a stand-in label to test the pipeline. This is NOT depression detection.")

    step(3, f"Train model {name} ({cfg['role']})")
    chunks = build_chunks(events, chunk_len=128)
    label_of = dict(zip(demo["participant"], (demo["gender"] == "Female").astype(int)))
    y = np.array([label_of[s] for s in chunks["subject"]])
    subjects = np.array(sorted(set(chunks["subject"])))
    y_subj = np.array([label_of[s] for s in subjects])
    tr_s, te_s = make_folds(subjects, y_subj, 5, seed=0)[0]
    tr, te = np.isin(chunks["subject"], tr_s), np.isin(chunks["subject"], te_s)
    print(f"{len(chunks['subject']):,} chunks of 128 keystrokes")
    print(f"training on {len(tr_s)} participants, testing on {len(te_s)} participants it has never seen")
    print(f"overlap between train and test participants: {len(set(tr_s) & set(te_s))}")
    feats = summary_features(chunks).to_numpy() if cfg["kind"] == "gb" else None
    t0 = time.time()
    probs = run_model(cfg, chunks, feats, y, tr, te, seed=0, epochs=args.epochs)
    print(f"trained in {time.time() - t0:.1f}s")

    step(4, "Participant-level predictions (test participants only)")
    print(f"{'participant':<12}{'true':<8}{'P(female)':>10}  {'predicted':<10}{'correct'}")
    correct = 0
    for s in sorted(probs):
        true = "female" if label_of[s] else "male"
        pred = "female" if probs[s] >= 0.5 else "male"
        correct += true == pred
        print(f"{s:<12}{true:<8}{probs[s]:>10.2f}  {pred:<10}{'yes' if true == pred else 'no'}")
    print(f"\n{correct} of {len(probs)} correct on this one fold "
          f"(one fold of 20 people is noisy; see step 5 for the full cross-validated result)")

    step(5, "Model comparison from the saved experiment")
    for folder in ("full", "smoke"):
        results = ROOT / "results_hierarchical" / folder / "results.md"
        if results.exists():
            print(f"(from {results.relative_to(ROOT)})\n")
            text = results.read_text()
            print(text.split("## Pre-backspace")[0])
            break
    else:
        print("no saved results yet - run: python src/run_all.py")
        return

    step(6, "Performance chart")
    png = results.parent / "model_comparison_auc.png"
    print(f"chart: {png.relative_to(ROOT)}")
    if not args.no_show:
        plt.figure(figsize=(9, 4.6))
        plt.imshow(mpimg.imread(png))
        plt.axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
