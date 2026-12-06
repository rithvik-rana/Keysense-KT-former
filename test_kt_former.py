"""Unit tests: run with  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kinematics import ALPHA, BACKSPACE, OTHER, PAD, PUNCT, SPACE, key_category  # noqa: E402
from kt_former import HierarchicalAggregator, KTFormer, RotaryEmbedding  # noqa: E402


def test_key_categories():
    assert key_category("a") == ALPHA and key_category("7") == ALPHA
    assert key_category("Space") == SPACE and key_category("Backspace") == BACKSPACE
    assert key_category(",") == PUNCT and key_category("Shift") == OTHER


def test_rope_depends_only_on_time_difference():
    """<R(t_i)q, R(t_j)k> must not change if every timestamp is shifted by the same amount."""
    torch.manual_seed(0)
    rope = RotaryEmbedding(16)
    q, k = torch.randn(1, 1, 5, 16), torch.randn(1, 1, 5, 16)
    t = torch.tensor([[0.0, 0.12, 0.31, 2.8, 3.0]])
    s1 = rope(q, t) @ rope(k, t).transpose(-1, -2)
    s2 = rope(q, t + 7.5) @ rope(k, t + 7.5).transpose(-1, -2)
    assert torch.allclose(s1, s2, atol=1e-4)


def test_forward_backward_variable_length_and_mask():
    torch.manual_seed(0)
    model = KTFormer(pos_mode="time").eval()
    B, T = 3, 20
    cat = torch.randint(1, 6, (B, T)); x = torch.randn(B, T, 4)
    tau = torch.cumsum(torch.rand(B, T), 1)
    cat[0, 12:] = PAD                                   # first sequence is shorter
    out = model(cat, x, tau)
    assert out.shape == (B,) and torch.isfinite(out).all()
    # padded positions must not change the output
    x2 = x.clone(); x2[0, 12:] = 99.0
    assert torch.allclose(model(cat, x2, tau)[0], out[0], atol=1e-5)
    model.train(); model(cat, x, tau).sum().backward()


def test_hierarchical_aggregator_shapes():
    agg = HierarchicalAggregator(d=64)
    z = torch.randn(2, 4, 64); hour = torch.tensor([[9.0, 13, 18, 23], [8, 10, 0, 0]])
    mask = torch.tensor([[True] * 4, [True, True, False, False]])
    assert agg(z, hour, mask).shape == (2, 64)
