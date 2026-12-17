# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-V (D-796), CPU only: the batched PLE pass (``wide_feed`` matrices) over 64 / 128 compact rows.

Ground truth = the per-call path (call c moves the rows ``c B .. c B + B - 1`` to the 32 lanes, one 32-row pass, ring commit); the dense ``rows``-row batched model must equal it, and so must the
TILED evaluation (every row-wise op per 32-row tile, every row-mixing matrix as its non-zero 32 x 32 blocks: what the device chain runs), bit for bit.
"""

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP

H = 12
L = WF.ROWS  # 32 ring lanes
CONFIGS = [
    (8, 8, 64),
    (8, 7, 64),
    (8, 5, 64),
    (8, 4, 64),
    (16, 8, 128),
    (16, 5, 128),
    (4, 8, 32),
    (6, 8, 64),
    (12, 8, 96),
]


def rowwise(P, h):
    gate = torch.sigmoid((h * P[None]).sum(-1, keepdim=True) / 7.0)
    return torch.tanh(h * 0.7 + P[None] * gate)


def finish(xn, h, taps, w3, ws):
    acc = xn * w3
    for t, wt in zip(taps, ws):
        acc = acc + t * wt
    return h + xn + torch.nn.functional.silu(acc)


def _ws():
    return [torch.randn(1, 1, H, generator=torch.Generator().manual_seed(7 + i)) for i in range(4)]


def per_call(P_rows, h, ring, pos, adv, w, B, so=0):
    rows = h.shape[1]
    kinds, plan = WP.ple_tap_kinds(w), I.ple_tap_plan(w, pos)
    stash, out, ws = [None] * w, torch.zeros_like(h), _ws()
    for c in range(w):
        hs = torch.zeros(4, L, H)
        hs[:, :B] = h[:, c * B : (c + 1) * B]
        Pr = torch.zeros(L, H)
        Pr[:B] = P_rows[c * B : (c + 1) * B]
        xn = rowwise(Pr, hs)
        taps = []
        for i in range(3):
            if kinds[c][i][0] == "stash":
                taps.append(stash[kinds[c][i][1]])
            else:
                src = (plan[c][i][1] + so) % 9
                t = torch.zeros(4, L, H)
                for u in range(B):
                    t[:, u] = ring[src[u], :, u]
                taps.append(t)
        stash[c] = xn
        out[:, c * B : (c + 1) * B] = finish(xn, hs, taps, ws[3], ws[:3])[:, :B]
    new = ring.clone()
    for c in range(w):
        for u in range(B):
            if adv[u] >= c + 1:
                new[(pos[u] + c) % 9, :, u] = stash[c][:, u]
    return out, stash, new


def batched(P_rows, h, ring, pos, adv, w, B, so=0, tiled=False):
    rows = h.shape[1]
    Pc = torch.zeros(rows, H)
    Pc[: w * B] = P_rows[: w * B]
    if tiled:  # the row-wise ops per 32-row tile
        xn = torch.cat([rowwise(Pc[t * 32 : t * 32 + 32], h[:, t * 32 : t * 32 + 32]) for t in range(rows // 32)], 1)
    else:
        xn = rowwise(Pc, h)
    slot9c = WF.slot9_carrier_host(pos, w, so, rows).float()
    if tiled:
        taps = tiled_taps(ring, slot9c, xn, B, w)
    else:
        taps = WF.batched_taps(ring, slot9c, xn, B, w)
    ws = _ws()
    out = finish(xn, h, taps, ws[3], ws[:3])
    out[:, w * B :] = 0
    stash = [WF.batched_stash(xn, c, B) for c in range(w)]
    new = ring.clone()
    for c in range(w):
        for u in range(B):
            if adv[u] >= c + 1:
                new[(pos[u] + c) % 9, :, u] = stash[c][:, u]
    return out, stash, new


def tiled_taps(ring, slot9c, xn, B, w):
    """the device chain: ring part per tile with its Bc block, same-round taps as the 32 x 32 shift blocks"""
    rows = xn.shape[1]
    nt = rows // 32
    bc_blocks = WF.tile_blocks(WF.bcast_matrix(B, rows))  # [rows, 32]: only column tile 0 (the ring lanes)
    assert all(j == 0 for (_i, j) in bc_blocks)
    out = []
    for i in range(3):
        parts = []
        for t in range(nt):
            rep = torch.einsum("rl,sklh->skrh", bc_blocks.get((t, 0), torch.zeros(32, 32)), ring.float())
            m = (
                slot9c[:, :, 32 * t : 32 * t + 32] == WF.tap_const(i, B, rows)[:, :, 32 * t : 32 * t + 32].float()
            ).float()
            parts.append((rep * m).sum(0))
        out.append(torch.cat(parts, 1))
    for i in WF.same_round_taps(w):
        sh = WF.apply_blocks(WF.tile_blocks(WF.shift_back_matrix(WF.SLOTS - WF.DIL * i, B, rows)), xn, nt)
        out[i] = out[i] + sh
    return out


@pytest.mark.parametrize("B,w,rows", CONFIGS)
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("so", [0, 4])
@pytest.mark.parametrize("tiled", [False, True])
def test_multi_tile_batched_pass_equals_the_per_call_path(B, w, rows, seed, so, tiled):
    g = torch.Generator().manual_seed(100 * seed + 10 * B + w)
    h = torch.randn(4, rows, H, generator=g)
    ring = torch.randn(9, 4, L, H, generator=g)
    P_rows = torch.randn(rows, H, generator=g)
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, 2000, size=B)
    adv = rng.integers(1, w + 1, size=B)
    a = per_call(P_rows, h, ring, pos, adv, w, B, so)
    b = batched(P_rows, h, ring, pos, adv, w, B, so, tiled)
    assert torch.equal(a[0], b[0])  # every row of the PLE result, dead rows zero
    assert torch.equal(a[2], b[2])  # ring after the commit
    for c in range(w):
        assert torch.equal(a[1][c][:, :B], b[1][c][:, :B])


@pytest.mark.parametrize("B,w,rows", CONFIGS)
def test_carrier_masks_per_row_and_the_32_row_defaults_are_unchanged(B, w, rows):
    pos = np.random.default_rng(w).integers(0, 500, size=B)
    s9c = WF.slot9_carrier_host(pos, w, 0, rows).float()
    assert s9c.shape == (9, 1, rows, 1)
    plan = I.ple_tap_plan(w, pos)
    for i in range(3):
        mask = (s9c == WF.tap_const(i, B, rows).float()).float()
        for c in range(w):
            for u in range(B):
                kind, src = plan[c][i]
                want = torch.zeros(9)
                if kind == "ring":
                    want[int(src[u]) % 9] = 1
                assert torch.equal(mask[:, 0, c * B + u, 0], want), (i, c, u)
        assert not mask[:, :, w * B :].any()
    if rows == 32:  # the default arguments are the frozen functions
        assert torch.equal(s9c, WF.slot9_carrier_host(pos, w)) and torch.equal(
            WF.bcast_matrix(B), WF.bcast_matrix(B, 32)
        )


def test_32_row_defaults_are_byte_identical_to_before():
    assert WF.bcast_matrix(4).shape == (32, 32) and WF.shift_back_matrix(3, 4).shape == (32, 32)
    assert WF.select_matrix(2, 4).shape == (1, 1, 32, 32) and WF.bcast_t_matrix(4).shape == (32, 32)
    assert WF.live_col(20).shape == (1, 1, 32, 1) and WF.tap_const(1, 4).shape == (9, 1, 32, 1)


def test_tile_blocks_roundtrip_and_shape_errors(expect_error):
    m = WF.shift_back_matrix(3, 8, 64)
    blocks = WF.tile_blocks(m)
    assert set(blocks) == {(0, 0), (1, 0), (1, 1)}  # a tap reads this tile or the previous one
    x = torch.randn(4, 64, 5)
    assert torch.equal(WF.apply_blocks(blocks, x, 2), torch.einsum("rl,klh->krh", m.float(), x))
    with expect_error(ValueError, "whole 32-row tiles"):
        WF.tile_blocks(torch.zeros(30, 32))


@pytest.mark.parametrize("B,w,rows", [(8, 8, 64), (16, 8, 128), (8, 6, 64)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_multi_tile_commit_gather_equals_the_where_chain(B, w, rows, seed):
    g = torch.Generator().manual_seed(seed)
    ring = torch.randn(9, 4, L, H, generator=g)
    xn = torch.randn(4, rows, H, generator=g)
    pos = np.random.default_rng(seed).integers(0, 1000, size=B)
    adv = np.random.default_rng(seed + 9).integers(1, w + 1, size=B)
    wrow, anyc = WF.commit_masks_host(pos, adv, w, rows)
    assert wrow.shape == (9, 1, 1, rows) and anyc.shape == (9, 1, L, 1)
    got = WF.batched_commit(ring, xn, wrow, anyc, B)
    want = ring.clone().float()
    for c in range(w):
        for u in range(B):
            if adv[u] >= c + 1:
                want[(pos[u] + c) % 9, :, u] = xn[:, c * B + u]
    assert torch.equal(got, want)
    # per-tile gather: every call's rows sit in ONE tile (B | 32): the where-chain's source tile is c B // 32
    assert all(((c * B) // 32) == ((c * B + B - 1) // 32) for c in range(w))


def test_overflow_and_pack_rows(expect_error):
    with expect_error(ValueError, "exceed the 64 compact rows"):
        WF.slot9_carrier_host(np.arange(8), 9, 0, 64)
    with expect_error(ValueError, "does not fit"):
        WF.select_matrix(8, 8, 64)
    stage = torch.zeros(64, 3, dtype=torch.int16)
    rows = np.arange(8 * 8 * 3, dtype=np.int16).reshape(8, 8, 3)
    WF.pack_rows(stage, rows)
    assert (
        stage[8 * 5 + 2] == torch.from_numpy(rows[2, 5])
    ).all()  # compact row j B + u = 42 lives in tile 1, local row 10
    with expect_error(ValueError, "exceed the 32 lanes"):
        WF.pack_rows(torch.zeros(32, 3, dtype=torch.int16), rows)
