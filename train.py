"""train.py - training loop for KT-Former variants (one outer fold at a time)."""
import random

import numpy as np
import torch
import torch.nn.functional as F

from kt_former import KTFormer


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def _normalise(train_x, test_x):
    """z-score the 3 log-timing channels with TRAIN-ONLY statistics (no leakage)."""
    mu = train_x[..., :3].reshape(-1, 3).mean(0)
    sd = train_x[..., :3].reshape(-1, 3).std(0) + 1e-6
    out = []
    for x in (train_x, test_x):
        x = x.copy()
        x[..., :3] = (x[..., :3] - mu) / sd
        out.append(x)
    return out


def train_and_predict(train, test, y_train, seed=0, epochs=15, batch_size=64, lr=3e-4, **model_kwargs):
    set_seed(seed)
    xtr, xte = _normalise(train["x"], test["x"])
    tr = [torch.tensor(a) for a in (train["cat"], xtr, train["tau"], y_train.astype(np.float32))]
    te = [torch.tensor(a) for a in (test["cat"], xte, test["tau"])]

    model = KTFormer(**model_kwargs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(y_train) / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    pos_weight = torch.tensor((y_train == 0).sum() / max((y_train == 1).sum(), 1), dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y_train))
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            cat, x, tau, y = (t[idx] for t in tr)
            y_smooth = y * 0.9 + 0.05                       # label smoothing eps = 0.05
            loss = F.binary_cross_entropy_with_logits(model(cat, x, tau), y_smooth, pos_weight=pos_weight)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()

    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(te[0]), 256):
            probs.append(torch.sigmoid(model(*(t[i:i + 256] for t in te))))
    return torch.cat(probs).numpy()
