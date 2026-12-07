"""kt_former.py - Keystroke-Temporal Transformer (KT-Former).

Building blocks (paper Sec. 4.2):
  KinematicEmbedding      h_i = LayerNorm(W x_i + b + E[c_i])
  RotaryEmbedding         rotates queries/keys by an angle proportional to a position.
                          pos_mode="time"  -> position = elapsed seconds tau_i   (continuous-time RoPE)
                          pos_mode="index" -> position = token number i         (standard RoPE)
                          pos_mode="none"  -> no position at all                (ablation)
  KTFormer                chunk encoder: embedding -> L pre-norm Transformer blocks -> attentive pool
                          -> one vector per chunk (+ a classification head for chunk-level training)

Two ways of turning chunks into a participant prediction:
  * chunk-level (original):  KTFormer predicts every chunk; chunk probabilities are averaged per person.
  * hierarchical (proposed): HierarchicalKTFormer encodes every chunk, pools chunks -> session vectors,
                             pools sessions -> one participant vector, and predicts once per person.

HierarchicalAggregator (hour-of-day attention, paper Stage 4) is kept for future work but is NOT used:
KeyRecs has no session timestamps, so there is no hour-of-day to give it.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from kinematics import N_CATEGORIES, PAD


class KinematicEmbedding(nn.Module):
    def __init__(self, n_feats=4, d=64, use_key_tokens=True):
        super().__init__()
        self.proj = nn.Linear(n_feats, d)
        self.key_emb = nn.Embedding(N_CATEGORIES, d, padding_idx=PAD) if use_key_tokens else None
        self.norm = nn.LayerNorm(d)

    def forward(self, x, cat):
        h = self.proj(x)
        if self.key_emb is not None:
            h = h + self.key_emb(cat)
        return self.norm(h)


class RotaryEmbedding(nn.Module):
    """RoPE with arbitrary real-valued positions: <R(p_i)q, R(p_j)k> depends only on p_j - p_i."""

    def __init__(self, head_dim, base=10000.0):
        super().__init__()
        inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, pos):
        # x: (B, H, T, dh), pos: (B, T)
        ang = pos[:, None, :, None] * self.inv_freq          # (B, 1, T, dh/2)
        cos, sin = ang.cos(), ang.sin()
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class RoPEAttention(nn.Module):
    def __init__(self, d=64, n_heads=4, dropout=0.2):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.rope = RotaryEmbedding(self.dh)
        self.dropout = dropout

    def forward(self, x, pos, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if pos is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)
        attn_mask = mask[:, None, None, :]                     # True = may attend
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d=64, n_heads=4, ffn=128, dropout=0.2):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = RoPEAttention(d, n_heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pos, mask):
        x = x + self.drop(self.attn(self.n1(x), pos, mask))
        return x + self.drop(self.ffn(self.n2(x)))


class AttentivePool(nn.Module):
    """Weighted average of the valid items: alpha = softmax(w^T tanh(W h)). Padded items get weight 0."""

    def __init__(self, d=64):
        super().__init__()
        self.W = nn.Linear(d, d)
        self.w = nn.Linear(d, 1, bias=False)

    def forward(self, h, mask):
        score = self.w(torch.tanh(self.W(h))).squeeze(-1).masked_fill(~mask, -1e9)
        alpha = score.softmax(-1)
        return (alpha.unsqueeze(-1) * h).sum(1), alpha


class KTFormer(nn.Module):
    """Chunk encoder (+ head). Used directly for chunk-level models A and B."""

    def __init__(self, d=64, n_heads=4, n_layers=2, ffn=128, dropout=0.2,
                 pos_mode="time", time_scale=10.0, use_key_tokens=True):
        super().__init__()
        assert pos_mode in {"time", "index", "none"}
        self.d = d
        self.pos_mode, self.time_scale = pos_mode, time_scale
        self.embed = KinematicEmbedding(4, d, use_key_tokens)
        self.blocks = nn.ModuleList([Block(d, n_heads, ffn, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.pool = AttentivePool(d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def positions(self, tau):
        if self.pos_mode == "time":
            return tau * self.time_scale          # time_scale=10 -> one RoPE "step" per 100 ms
        if self.pos_mode == "index":
            return torch.arange(tau.shape[1], device=tau.device, dtype=tau.dtype).expand_as(tau)
        return None

    def encode(self, cat, x, tau, mask=None):
        """(N, T) keystroke chunks -> (N, d) chunk vectors."""
        if mask is None:
            mask = cat != PAD
        h = self.embed(x, cat)
        pos = self.positions(tau)
        for blk in self.blocks:
            h = blk(h, pos, mask)
        z, alpha = self.pool(self.norm(h), mask)
        return z, alpha

    def forward(self, cat, x, tau, mask=None):
        z, _ = self.encode(cat, x, tau, mask)
        return self.head(z).squeeze(-1)


class SessionHierarchicalAggregator(nn.Module):
    """Two attentive pools: chunks -> one vector per session, sessions -> one vector per participant."""

    def __init__(self, d=64):
        super().__init__()
        self.chunk_pool = AttentivePool(d)
        self.session_pool = AttentivePool(d)

    def forward(self, z, chunk_mask):
        # z: (B, S, C, d) chunk vectors; chunk_mask: (B, S, C), True = real chunk
        # B = participants, S = sessions, C = chunks per session
        B, S, C, D = z.shape
        session_mask = chunk_mask.any(-1)                                   # (B, S): session has >= 1 chunk
        session_vecs, chunk_w = self.chunk_pool(z.reshape(B * S, C, D), chunk_mask.reshape(B * S, C))
        session_vecs = session_vecs.reshape(B, S, D)
        participant_vecs, session_w = self.session_pool(session_vecs, session_mask)
        return participant_vecs, chunk_w.reshape(B, S, C), session_w


class HierarchicalKTFormer(nn.Module):
    """Proposed model C (and ablations D, E): chunk encoder -> session pool -> participant pool -> head."""

    def __init__(self, **encoder_kwargs):
        super().__init__()
        self.encoder = KTFormer(**encoder_kwargs)
        self.aggregator = SessionHierarchicalAggregator(self.encoder.d)

    def forward(self, cat, x, tau, index):
        """
        cat, x, tau: all chunks of the dataset split, shapes (N, T), (N, T, 4), (N, T)
        index:       (B, S, C) long tensor of chunk numbers for B participants; -1 = padding
        returns:     (B,) one logit per participant
        """
        chunk_mask = index >= 0
        used = index[chunk_mask]                                            # the real chunk numbers
        z_used, _ = self.encoder.encode(cat[used], x[used], tau[used])
        z = z_used.new_zeros(*index.shape, z_used.shape[-1])                # (B, S, C, d)
        z[chunk_mask] = z_used
        participant_vecs, _, _ = self.aggregator(z, chunk_mask)
        return self.encoder.head(participant_vecs).squeeze(-1)


class HierarchicalAggregator(nn.Module):
    """NOT USED (needs real session timestamps). Attention over session vectors + hour-of-day encoding."""

    def __init__(self, d=64, n_heads=4, dropout=0.2):
        super().__init__()
        self.time_proj = nn.Linear(d + 2, d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, z, hour, mask):
        # z: (N, M, d) session embeddings, hour: (N, M) hour of day, mask: (N, M) True = real session
        ang = 2 * math.pi * hour / 24.0
        g = torch.stack([ang.sin(), ang.cos()], -1)
        s = self.time_proj(torch.cat([z, g], -1))
        y, _ = self.attn(s, s, s, key_padding_mask=~mask)
        y = self.norm(s + y)
        m = mask.unsqueeze(-1).float()
        return (y * m).sum(1) / m.sum(1).clamp(min=1)
