"""train.py - training and prediction for one cross-validation fold.

Two training modes, kept separate so they can be compared fairly:

  train_chunk_model         (models A, B)  each 128-keystroke chunk is one training example with its
                                           participant's label; at test time the chunk probabilities
                                           of a participant are averaged.
  train_hierarchical_model  (models C, D, E) each PARTICIPANT is one training example: all their
                                           chunks are encoded, pooled per session, pooled per person,
                                           and the model predicts once per person.

Both return {participant_id: probability} for the test participants.
Only training-fold data is used for normalisation and for fitting; test labels are never passed in.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F

from kt_former import HierarchicalKTFormer, KTFormer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalise(train_x, test_x):
    """z-score the 3 log-timing channels with TRAIN-ONLY statistics (no leakage). Channel 4 is a 0/1 flag."""
    mu = train_x[..., :3].reshape(-1, 3).mean(axis=0)
    sd = train_x[..., :3].reshape(-1, 3).std(axis=0) + 1e-6
    out = []
    for x in (train_x, test_x):
        x = x.copy()
        x[..., :3] = (x[..., :3] - mu) / sd
        out.append(x)
    return out


def _tensors(split, x_norm):
    return (torch.tensor(split["cat"], dtype=torch.long),
            torch.tensor(x_norm, dtype=torch.float32),
            torch.tensor(split["tau"], dtype=torch.float32))


def _pos_weight(labels):
    """Weight for the positive class = (#negatives / #positives), so both classes count equally."""
    labels = np.asarray(labels)
    return torch.tensor((labels == 0).sum() / max((labels == 1).sum(), 1), dtype=torch.float32)


def _loss(logits, y, pos_weight):
    y_smooth = y * 0.9 + 0.05                               # label smoothing, eps = 0.05
    return F.binary_cross_entropy_with_logits(logits, y_smooth, pos_weight=pos_weight)


# ---------------------------------------------------------------- chunk-level (A, B)

def train_chunk_model(train, test, y_train_chunks, seed=0, epochs=10, batch_size=64, lr=3e-4, **model_kwargs):
    set_seed(seed)
    x_tr, x_te = normalise(train["x"], test["x"])
    cat_tr, x_tr, tau_tr = _tensors(train, x_tr)
    cat_te, x_te, tau_te = _tensors(test, x_te)
    y_tr = torch.tensor(y_train_chunks, dtype=torch.float32)

    model = KTFormer(**model_kwargs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(y_tr) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    pos_weight = _pos_weight(y_train_chunks)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y_tr))
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            loss = _loss(model(cat_tr[idx], x_tr[idx], tau_tr[idx]), y_tr[idx], pos_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    model.eval()
    with torch.no_grad():
        probs = torch.cat([torch.sigmoid(model(cat_te[i:i + 256], x_te[i:i + 256], tau_te[i:i + 256]))
                           for i in range(0, len(cat_te), 256)]).numpy()
    return average_per_participant(test["subject"], probs)


def average_per_participant(subjects, chunk_probs):
    """Chunk probabilities -> {participant: mean probability}."""
    out = {}
    for s in np.unique(subjects):
        out[s] = float(np.mean(chunk_probs[subjects == s]))
    return out


# ---------------------------------------------------------------- hierarchical (C, D, E)

def group_chunks(split):
    """{participant: [[chunk numbers of session 1], [chunk numbers of session 2], ...]} (sessions sorted)."""
    groups = {}
    for i, (subj, sess) in enumerate(zip(split["subject"], split["session"])):
        groups.setdefault(subj, {}).setdefault(int(sess), []).append(i)
    return {subj: [chunks for _, chunks in sorted(sessions.items())] for subj, sessions in groups.items()}


def build_index(groups, subjects):
    """Pack the chunk numbers of several participants into one padded (B, S, C) tensor; -1 = padding."""
    n_sess = max(len(groups[s]) for s in subjects)
    n_chunk = max(len(chunks) for s in subjects for chunks in groups[s])
    index = torch.full((len(subjects), n_sess, n_chunk), -1, dtype=torch.long)
    for b, s in enumerate(subjects):
        for k, chunks in enumerate(groups[s]):
            index[b, k, :len(chunks)] = torch.tensor(chunks)
    return index


def participant_labels(subjects, chunk_labels, groups):
    """One label per participant, checking that all of a participant's chunks agree."""
    out = []
    for s in subjects:
        idx = [i for chunks in groups[s] for i in chunks]
        labels = np.unique(np.asarray(chunk_labels)[idx])
        if len(labels) != 1:
            raise ValueError(f"participant {s} has inconsistent labels {labels}")
        out.append(int(labels[0]))
    return np.asarray(out)


def train_hierarchical_model(train, test, y_train_chunks, seed=0, epochs=10, batch_size=4, lr=3e-4,
                             **model_kwargs):
    set_seed(seed)
    x_tr, x_te = normalise(train["x"], test["x"])
    cat_tr, x_tr, tau_tr = _tensors(train, x_tr)
    cat_te, x_te, tau_te = _tensors(test, x_te)

    tr_groups, te_groups = group_chunks(train), group_chunks(test)
    tr_subjects, te_subjects = sorted(tr_groups), sorted(te_groups)
    y_subj = participant_labels(tr_subjects, y_train_chunks, tr_groups)
    y_tr = torch.tensor(y_subj, dtype=torch.float32)

    model = HierarchicalKTFormer(**model_kwargs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(tr_subjects) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    pos_weight = _pos_weight(y_subj)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(tr_subjects)).tolist()
        for i in range(0, len(perm), batch_size):
            batch = perm[i:i + batch_size]
            index = build_index(tr_groups, [tr_subjects[j] for j in batch])
            loss = _loss(model(cat_tr, x_tr, tau_tr, index), y_tr[batch], pos_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    model.eval()
    out = {}
    with torch.no_grad():
        for i in range(0, len(te_subjects), batch_size):
            batch = te_subjects[i:i + batch_size]
            probs = torch.sigmoid(model(cat_te, x_te, tau_te, build_index(te_groups, batch)))
            out.update({s: float(p) for s, p in zip(batch, probs)})
    return out
