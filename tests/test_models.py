"""Tests for the neural building blocks. Run: python -m pytest -q"""
import torch

from kinematics import PAD
from kt_former import (HierarchicalAggregator, HierarchicalKTFormer, KTFormer, RotaryEmbedding,
                       SessionHierarchicalAggregator)


def test_rope_depends_only_on_time_difference():
    """<R(t_i)q, R(t_j)k> must not change if every timestamp is shifted by the same amount."""
    torch.manual_seed(0)
    rope = RotaryEmbedding(16)
    q, k = torch.randn(1, 1, 5, 16), torch.randn(1, 1, 5, 16)
    t = torch.tensor([[0.0, 0.12, 0.31, 2.8, 3.0]])
    s1 = rope(q, t) @ rope(k, t).transpose(-1, -2)
    s2 = rope(q, t + 7.5) @ rope(k, t + 7.5).transpose(-1, -2)
    assert torch.allclose(s1, s2, atol=1e-4)


def test_rope_changes_with_time_gaps():
    """Same tokens, different pauses -> different attention scores (time RoPE actually uses tau)."""
    torch.manual_seed(0)
    rope = RotaryEmbedding(16)
    q, k = torch.randn(1, 1, 3, 16), torch.randn(1, 1, 3, 16)
    fast, slow = torch.tensor([[0.0, 1.0, 2.0]]), torch.tensor([[0.0, 1.0, 30.0]])
    assert not torch.allclose(rope(q, fast) @ rope(k, fast).transpose(-1, -2),
                              rope(q, slow) @ rope(k, slow).transpose(-1, -2))


def test_ktformer_forward_backward_and_padding_mask():
    torch.manual_seed(0)
    for pos_mode in ("time", "index", "none"):
        model = KTFormer(pos_mode=pos_mode).eval()
        B, T = 3, 20
        cat = torch.randint(1, 6, (B, T))
        x = torch.randn(B, T, 4)
        tau = torch.cumsum(torch.rand(B, T), 1)
        cat[0, 12:] = PAD                                   # first sequence is shorter
        out = model(cat, x, tau)
        assert out.shape == (B,) and torch.isfinite(out).all()
        x2 = x.clone()
        x2[0, 12:] = 99.0                                   # values at padded positions must not matter
        assert torch.allclose(model(cat, x2, tau)[0], out[0], atol=1e-5)
        model.train()
        model(cat, x, tau).sum().backward()


def test_session_aggregator_shapes_and_masking():
    torch.manual_seed(0)
    agg = SessionHierarchicalAggregator(d=64).eval()
    z = torch.randn(2, 3, 4, 64)                            # 2 participants, 3 sessions, 4 chunks
    mask = torch.ones(2, 3, 4, dtype=torch.bool)
    mask[0, 1, 2:] = False                                  # participant 0, session 1 has 2 chunks
    mask[1, 2] = False                                      # participant 1 has only 2 sessions
    p, chunk_w, sess_w = agg(z, mask)
    assert p.shape == (2, 64) and chunk_w.shape == (2, 3, 4) and sess_w.shape == (2, 3)
    assert torch.allclose(sess_w.sum(-1), torch.ones(2))
    assert sess_w[1, 2] < 1e-6                              # padded session gets no weight
    assert chunk_w[0, 1, 2:].max() < 1e-6                   # padded chunks get no weight
    z2 = z.clone()
    z2[0, 1, 2:] = 50.0
    z2[1, 2] = -50.0                                        # change only padded positions
    assert torch.allclose(agg(z2, mask)[0], p, atol=1e-5)


def test_hierarchical_ktformer_one_logit_per_participant():
    torch.manual_seed(0)
    model = HierarchicalKTFormer(pos_mode="time")
    N, T = 7, 16
    cat, x, tau = torch.randint(1, 6, (N, T)), torch.randn(N, T, 4), torch.cumsum(torch.rand(N, T), 1)
    index = torch.tensor([[[0, 1, -1], [2, -1, -1]],        # participant 1: sessions of 2 and 1 chunks
                          [[3, 4, 5], [6, -1, -1]]])        # participant 2: sessions of 3 and 1 chunks
    out = model(cat, x, tau, index)
    assert out.shape == (2,) and torch.isfinite(out).all()
    out.sum().backward()
    assert model.aggregator.session_pool.W.weight.grad is not None


def test_unused_hour_of_day_aggregator_still_runs():
    agg = HierarchicalAggregator(d=64)
    z = torch.randn(2, 4, 64)
    hour = torch.tensor([[9.0, 13, 18, 23], [8, 10, 0, 0]])
    mask = torch.tensor([[True] * 4, [True, True, False, False]])
    assert agg(z, hour, mask).shape == (2, 64)
