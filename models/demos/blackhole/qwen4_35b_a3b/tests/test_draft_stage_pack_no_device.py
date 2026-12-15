# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the host half of D-749 R-T1 (packed per-round staging + lean host tables): ``ring.additive_mask_fast`` == ``additive_mask`` bit for bit, ``build_tables(lean=True)`` == the full tables on every field the ring path
reads, and ``dflash2f.pack_round_host`` + the slice layout ``DraftFused.unpack_round`` applies == the per-table values ``stage_round`` stages. The device half (the slices into the persistent tensors) is ``tests/stage_pack_sim.py``."""

import os
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS, DraftConfig
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import build_tables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import pack_round_host
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_ring import POS_WORDS

torch.set_num_threads(1)
CFG = DraftConfig(
    hidden=512,
    layers=2,
    nh=4,
    nkv=1,
    hd=128,
    inter=768,
    window=2048,
    theta=1.0e4,
    taps=(3, 5, 7, 9, 11),
    vocab=1024,
    rank=64,
)


def bits(x):
    return x.contiguous().view(torch.int16)


def test_additive_mask_fast_is_bit_equal():
    rng = np.random.default_rng(3)
    rs, win = CFG.ring_slots, CFG.window
    for trial in range(12):
        p = [int(x) for x in rng.integers(0, 300_000 if trial % 2 else 3000, 4)]
        lo = None if trial % 3 == 0 else [int(x) for x in rng.integers(0, 4000, 4)]
        if trial == 5:
            p, lo = [0, 5, 2047, 2080], [0, 0, 0, 3000]
        for heads in (1, 4):
            a = R.additive_mask(p, LANE_ROWS, rs, win, heads=heads, dtype=torch.bfloat16, lo=lo)
            b = R.additive_mask_fast(p, LANE_ROWS, rs, win, heads=heads, dtype=torch.bfloat16, lo=lo)
            assert a.shape == b.shape and a.dtype == b.dtype
            assert torch.equal(bits(a), bits(b)), f"trial {trial} heads {heads} p {p} lo {lo}"


def test_additive_mask_fast_other_dtype_falls_back():
    p = [10, 20, 30, 40]
    a = R.additive_mask(p, LANE_ROWS, CFG.ring_slots, CFG.window, heads=4, dtype=torch.float32)
    b = R.additive_mask_fast(p, LANE_ROWS, CFG.ring_slots, CFG.window, heads=4, dtype=torch.float32)
    assert torch.equal(a, b)


def test_lean_tables_equal_the_full_ones():
    p_ctx, p_blk = [16, 2100, 96, 5000], [20, 2110, 100, 5003]
    lo = [0, 0, 90, 4990]
    full = build_tables(CFG, 4, p_ctx, p_blk, 4, lo=lo)
    lean = build_tables(CFG, 4, p_ctx, p_blk, 4, lo=lo, lean=True)
    for f in ("ctx_cos", "ctx_sin", "blk_cos", "blk_sin", "mask"):
        assert torch.equal(bits(getattr(full, f)), bits(getattr(lean, f))), f
    assert lean.p_ctx == full.p_ctx and lean.p_blk == full.p_blk
    assert all(getattr(lean, f) is None for f in ("ctx_hit", "ctx_keep", "blk_hit", "blk_keep"))
    assert full.ctx_hit is not None


def test_pack_layout_matches_stage_round():
    """The slices of ``DraftFused.unpack_round`` (a: n-row blocks ctx_cos / ctx_sin / cosk / sink; q: rows | 2 rows; ints rows 0 / 1 / 2:4) rebuild the per-table values of ``stage_round``."""
    B, qh, hd = 4, 4, CFG.hd
    n, rows = B * LANE_ROWS, qh * LANE_ROWS
    assert n == 2 * POS_WORDS
    p_ctx, p_blk = [16, 2100, 96, 5000], [20, 2110, 100, 5003]
    T = build_tables(CFG, B, p_ctx, p_blk, qh, lean=True)
    ids = torch.randint(0, 248320, (B, LANE_ROWS))
    for qs in (1.0, hd**-0.5):
        a, q, ints = pack_round_host(T, ids.reshape(-1), B, qh, hd, qs)
        assert a.shape == (4 * n, hd) and q.shape == (B, 1, 2 * rows, hd) and ints.shape == (1, 1, 8, POS_WORDS)
        for j, name in enumerate(("ctx_cos", "ctx_sin", "blk_cos", "blk_sin")):
            assert torch.equal(bits(a[j * n : (j + 1) * n]), bits(getattr(T, name))), name
        for off, name in ((0, "blk_cos"), (rows, "blk_sin")):  # stage_round's cosq / sinq
            want = (
                (getattr(T, name).reshape(B, 1, LANE_ROWS, -1).repeat(1, qh, 1, 1).float() * qs)
                .to(T.blk_cos.dtype)
                .reshape(B, 1, rows, hd)
            )
            assert torch.equal(bits(q[:, :, off : off + rows]), bits(want)), (name, qs)
        w = ints.reshape(8, POS_WORDS)
        assert w[0].tolist() == p_ctx + [0] * (POS_WORDS - 4) and w[1].tolist() == p_blk + [0] * (POS_WORDS - 4)
        assert torch.equal(w[2:4].reshape(-1), ids.reshape(-1).to(torch.int32))
        assert not w[4:].any()


@pytest.mark.parametrize("B,R_", [(8, 4), (16, 2)])
def test_pack_layout_b8_b16(B, R_):
    """D-759: B * R = 32 rows at B 8 (R 4) / B 16 (R 2): tables, q rows and the POS_WORDS ints keep the stage_round layout."""
    qh, hd = 4, CFG.hd
    n, rows = B * R_, qh * R_
    assert n == 2 * POS_WORDS
    p_ctx = [16 + 301 * i for i in range(B)]
    p_blk = [p + 4 for p in p_ctx]
    T = build_tables(CFG, B, p_ctx, p_blk, qh, lean=True, rows=R_)
    ids = torch.randint(0, 248320, (B, R_))
    a, q, ints = pack_round_host(T, ids.reshape(-1), B, qh, hd, 1.0, rows=R_)
    assert a.shape == (4 * n, hd) and q.shape == (B, 1, 2 * rows, hd) and ints.shape == (1, 1, 8, POS_WORDS)
    for j, name in enumerate(("ctx_cos", "ctx_sin", "blk_cos", "blk_sin")):
        assert torch.equal(bits(a[j * n : (j + 1) * n]), bits(getattr(T, name))), name
    w = ints.reshape(8, POS_WORDS)
    assert w[0].tolist() == p_ctx + [0] * (POS_WORDS - B) and w[1].tolist() == p_blk + [0] * (POS_WORDS - B)
    assert torch.equal(w[2:4].reshape(-1), ids.reshape(-1).to(torch.int32))
    m = R.additive_mask(p_blk, R_, CFG.ring_slots, CFG.window, heads=qh, dtype=torch.bfloat16)
    assert tuple(m.shape) == (B, qh * R_, CFG.ring_slots)
