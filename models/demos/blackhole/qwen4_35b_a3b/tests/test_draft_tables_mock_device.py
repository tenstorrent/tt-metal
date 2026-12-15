# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (mock cluster, no device ops): the host tables and constants ``ttnn/draft/dflash2.py`` feeds the device: rope half-swap matrix, shift / expand
constants, ring hit / keep tables (a write = ``keep * ring + hit @ rows``), mask table shapes. The device program itself runs in ``draft_sim_check.py``."""

import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import _expand, _rot, _shift, build_tables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mirror import rope_apply

CFG = DraftConfig(
    hidden=512,
    layers=2,
    nh=4,
    nkv=1,
    hd=128,
    inter=768,
    window=128,
    theta=1.0e4,
    taps=(3, 5, 7, 9, 11),
    vocab=1024,
    rank=64,
)


def test_rot_matrix_is_rotate_half():
    x = torch.randn(32, 4, 128)
    d = 128
    want = torch.cat([-x[..., d // 2 :], x[..., : d // 2]], -1).reshape(32, -1)
    assert torch.equal(x.reshape(32, -1) @ _rot(128, 4), want)
    cos, sin = R.rope_rows(np.arange(32), 128, 1e4, torch.float32)
    got = x.reshape(32, -1) * cos.repeat(1, 4) + (x.reshape(32, -1) @ _rot(128, 4)) * sin.repeat(1, 4)
    assert torch.allclose(got, rope_apply(x, cos, sin).reshape(32, -1), atol=1e-6)


def test_shift_expand_constants():
    s = _shift(32, LANE_ROWS)
    x = torch.randn(32, 5)
    y = s @ x
    for t in range(32):
        assert torch.equal(y[t], x[t - 1] if t % 8 else torch.zeros(5))
    e = _expand(CFG)
    assert e.shape == (CFG.ngroups, CFG.hidden) and torch.equal(e.sum(0), torch.ones(CFG.hidden))


def test_hit_keep_is_an_exact_ring_write():
    p_ctx, p_blk = [16, 48, 96, 136], [20, 50, 100, 140]
    T = build_tables(CFG, 4, p_ctx, p_blk, 4, torch.float32)
    rs = CFG.ring_slots
    ring = torch.randn(4, 1, rs, 128)
    rows = torch.randn(1, 1, 32, 128)
    new = ring * T.ctx_keep + T.ctx_hit @ rows
    for r in range(32):  # verify layout: row = j * 4 + u
        u, j = r % 4, r // 4
        assert torch.equal(new[u, 0, (p_ctx[u] + j) % rs], rows[0, 0, r])
    written = {(u, (p_ctx[u] + j) % rs) for u in range(4) for j in range(8)}
    for u in range(4):
        for s in range(rs):
            if (u, s) not in written:
                assert torch.equal(new[u, 0, s], ring[u, 0, s])
    nb = ring * T.blk_keep + T.blk_hit @ rows  # block rows: lane-major
    for r in range(32):
        u, j = r // 8, r % 8
        assert torch.equal(nb[u, 0, (p_blk[u] + j) % rs], rows[0, 0, r])
    assert T.mask.shape == (4, 1, 32, rs) and T.ctx_cos.shape == (32, 128) and T.ctx_hit.shape == (4, 1, rs, 32)


def test_walk_model_equals_reference_walk_and_orders_floats():
    """The host model of the draft_walk kernel (ordered-integer fp32 key, first maximal index) == ``g0/eval_al.Draft.walk`` (torch argmax) on random, tie-heavy, +-0 and
    huge tables, one lane and 4 stacked lanes; and the key orders floats like float compare (the kernel has no FPU)."""
    import sys

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_walk import f32_key, reference_walk

    sys.path.insert(0, "/home/ttuser/ssinghal/qwen4_program/g0")
    import eval_al as E

    v = np.array([-np.inf, -3e38, -1.5, -1e-30, -0.0, 0.0, 1e-30, 1.5, 3e38, np.inf], dtype=np.float32)
    k = f32_key(v)
    assert (np.diff(k.astype(np.int64)) >= 0).all() and k[4] == k[5] and k[3] < k[4] < k[6]
    rng = np.random.default_rng(3)
    for kind in range(4):
        for _ in range(60):
            B, K = int(rng.choice([1, 4, 8 if kind else 4])), int(rng.choice([3, 5, 7]))
            if B * K > 32:
                B = 4
            if kind == 0:
                e = rng.standard_normal((B * K, 16, 16)).astype(np.float32)
            elif kind == 1:
                e = rng.choice(np.array([-1.5, 0.0, -0.0, 2.25], dtype=np.float32), size=(B * K, 16, 16))
            elif kind == 2:
                e = (rng.standard_normal((B * K, 16, 16)) * 1e30).astype(np.float32)
            else:
                e = -np.abs(rng.standard_normal((B * K, 16, 16))).astype(np.float32)
            c = rng.integers(0, 248320, size=(B * K, 16))
            got = reference_walk(e, c, B, K)
            for u in range(B):
                want = E.Draft.walk(torch.from_numpy(c[u * K : (u + 1) * K]), torch.from_numpy(e[u * K : (u + 1) * K]))
                assert [int(got[l * B + u]) for l in range(K)] == want
