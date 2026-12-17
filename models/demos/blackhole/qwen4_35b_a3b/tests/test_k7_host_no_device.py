# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (D-796, KV_TWOTILE_K7.md): the HOST plumbing of K = 7 at B = 8 (64 verify rows, 2 tiles) and B = 16 (128 rows, 4 tiles), behind ``QWEN4_WIDE_ROWS64`` / ``QWEN4_WIDE_ROWS128`` (default OFF).
Flag off: every table below is today's (the existing 32-row tests are the other half of that proof).  Flag on: the geometry is accepted by iface / wide_plan / server.wide / spec_build / dram_budget and the row maps are exact
bijections on 64 / 128 rows; the device kernels that still say no are listed by ``spec_build.kernel_blockers`` (read from their own guards)."""

import os
from pathlib import Path
from types import SimpleNamespace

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

from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import DraftConfig, default_lane_rows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import build_tables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import pack_round_host, pk_rows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_ring import POS_WORDS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import dram_budget as dram
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import spec_build as sb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide

torch.set_num_threads(1)
GIB = 1 << 30


@pytest.fixture
def rows64(monkeypatch):
    monkeypatch.setenv(I.ENV_ROWS64, "1")
    monkeypatch.delenv(I.ENV_ROWS128, raising=False)


@pytest.fixture
def rows128(monkeypatch):
    monkeypatch.setenv(I.ENV_ROWS128, "1")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in (I.ENV_ROWS64, I.ENV_ROWS128, "QWEN4_WIDE", wide.ENV, wide.ENV_DRAFTER):
        monkeypatch.delenv(k, raising=False)


# ---- flag off = today ---------------------------------------------------------------------------------------------------------------------
def test_flag_off_the_32_row_tables_are_unchanged(expect_error):
    assert I.max_rows() == 32 and I.served() == I.SERVED and wide.rows_limit() == 32
    for B, K in ((8, 7), (16, 3), (4, 8)):
        with expect_error(ValueError):
            I.Cfg(B, K)
    with expect_error(ValueError, "not a compile target"):
        I.compile_cfg(8, 7)
    assert [wide.k_max(B) for B in (4, 8, 16)] == [7, 3, 1]
    assert [sb.lane_rows(B) for B in (4, 8, 16)] == [8, 4, 2]
    with expect_error(ValueError, "not a compiled verify geometry"):
        sb.check_config(8, 7)
    assert sb.kernel_blockers(4, 7) == [] and sb.kernel_blockers(8, 3) == []
    c = I.Cfg(4, 7)
    assert (c.tiles, c.tile_rows, c.pair_lanes, c.pad_rows) == (1, 32, 16, 0)
    assert I.taps_shape() == (5, 32, 2048)


def test_flag_off_lane_shifts_are_the_old_ones():
    sh = [5, 6, 7, 8]
    want = [0] * 32
    for u in range(4):
        for r in range(8):
            want[16 * (u // 2) + 8 * (u % 2) + r] = sh[u]
    assert mtp_v2.lane_shifts(sh, 4, 2, 8) == want
    assert len(mtp_v2.lane_shifts([1] * 8, 8, 4, 4)) == 32  # (8, 3): g = 4, still one tile


def test_64_rows_without_the_flag_is_refused_with_the_fix_named(expect_error):
    with expect_error(ValueError, "QWEN4_WIDE_ROWS64=1"):
        sb.check_config(8, 7)


# ---- iface at 64 / 128 rows ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fx,B,tiles", [("rows64", 8, 2), ("rows128", 16, 4)])
def test_the_multi_tile_geometry_is_accepted_and_the_row_maps_are_bijections(request, fx, B, tiles):
    request.getfixturevalue(fx)
    cfg = I.compile_cfg(B, 7)
    n = tiles * 32
    assert (cfg.rows, cfg.tiles, cfg.tile_rows, cfg.pad_rows, cfg.pair_lanes, cfg.served) == (
        B * 8,
        tiles,
        n,
        n - B * 8,
        16 * tiles,
        True,
    )
    assert (B, 7) in I.served() and (4, 7) in I.served()
    # compact rows: j B + u, every row once
    rows = sorted(I.compact_row(cfg, u, j) for u in range(B) for j in range(8))
    assert rows == list(range(B * 8))
    assert I.compact_user_row(cfg, n - 1) is None if cfg.pad_rows else I.compact_user_row(cfg, n - 1) == (B - 1, 7)
    # QSA lanes: pair 0 = lanes [0, pair_lanes), pair 1 = [pair_lanes, 2 pair_lanes); each user W i + j; every live row exactly once
    ltc = I.lane_to_compact(cfg)
    assert ltc.shape == (n,) and sorted(ltc[ltc >= 0]) == list(range(B * 8))
    assert I.lane_row(cfg, 1, 0, 0) == cfg.pair_lanes and I.lane_row(cfg, 1, cfg.h - 1, 7) == 2 * cfg.pair_lanes - 1
    P = I.lane_perm_matrix(cfg, 0) + I.lane_perm_matrix(cfg, 1)
    assert (
        P.shape == (n, n) and (P.sum(0) == 1).all() and (P.sum(1) == 1).all()
    )  # a permutation: no dead lane at (8, 7) / (16, 7)
    x = np.arange(n)
    assert (P @ x == ltc).all()
    # positions: lane of (u, j) at pos[u] + j
    pos = [100 * (u + 1) for u in range(B)]
    lp = I.lane_positions(cfg, pos)
    assert len(lp) == n and all(
        lp[I.lane_row(cfg, u // cfg.h, u % cfg.h, j)] == pos[u] + j for u in range(B) for j in range(8)
    )
    # ids / rows / d2h
    x_, d = np.arange(B) + 1000, (np.arange(B * 7).reshape(B, 7) + 5000)
    ids = I.pack_ids(cfg, x_, d)
    assert ids.shape == (n,) and ids[I.compact_row(cfg, B - 1, 7)] == d[B - 1, 6] and ids[B - 1] == x_[B - 1]
    assert (I.unpack_rows(cfg, ids)[:, 0] == x_).all() and (I.unpack_rows(cfg, ids)[:, 1:] == d).all()
    y = np.arange(n)
    buf = I.pack_d2h(cfg, x_, d, np.ones(B), y)
    assert buf.shape == (I.d2h_words(cfg),) and I.d2h_words(cfg) == B * 8 + B + n
    assert (I.next_ids(cfg, buf) == buf[: B * 8]).all()
    v = I.verdict(cfg, np.tile(np.arange(8), (B, 1)), np.tile(np.arange(7), (B, 1)), np.zeros(B))
    assert (v.adv == 8).all()  # all seven drafts accepted
    taps = np.zeros(I.taps_shape(n), np.float32)
    taps[:, I.compact_row(cfg, B - 1, 7)] = 7
    assert (I.taps_user_rows(cfg, taps, B - 1)[:, 7] == 7).all() and I.taps_shape(n) == (5, n, 2048)
    assert I.ple_onehot([0] * n, n).shape == (9, 1, n, 1)


def test_rows64_does_not_admit_b16_and_keeps_the_32_row_geometries(rows64, expect_error):
    with expect_error(ValueError, "rows do not fit"):
        I.Cfg(16, 7)
    with expect_error(ValueError, "not a compile target"):
        I.compile_cfg(8, 5)  # only K = 7 is the multi-tile compile target at B = 8
    for B, K in I.SERVED:
        c = I.compile_cfg(B, K)
        assert (c.tiles, c.pair_lanes) == (1, 16)
    assert I.compile_cfg(8, 3).pad_rows == 0


# ---- wide_plan / mtp_v2 --------------------------------------------------------------------------------------------------------------------
def test_wide_plan_check_served_shift_and_fill_at_64_rows(rows64, monkeypatch):
    monkeypatch.setenv("QWEN4_WIDE", "8")
    assert WP.width_from_env() == 8
    cfg = WP.check_served(8, 8)
    ups, downs, keep = WP.shift_matrices(cfg)
    assert (
        len(ups) == 7
        and ups[0].shape == (32, 64)
        and downs[0].shape == (64, 32)
        and keep.shape == (32, 1)
        and int(keep.sum()) == 8
    )
    x = torch.arange(64.0)[:, None]
    for j in range(1, 8):  # up_j moves the rows j B .. j B + B - 1 of user u to row u
        assert torch.equal((ups[j - 1] @ x)[:8], x[j * 8 : j * 8 + 8])
    fill = WP.dead_fill_matrix(cfg)
    assert fill.shape == (64, 64) and torch.equal(fill, torch.eye(64))  # no padded row at 64
    pc = WP.lane_perm_canonical(cfg, 1)
    assert (
        pc.shape == (32, 64)
        and pc.sum() == 4 * 8
        and pc[0, I.compact_row(cfg, 4, 0)] == 1
        and pc[31, I.compact_row(cfg, 7, 7)] == 1
    )
    assert WP.paged_extra(2) == 8  # the page reserve is W rows past the last token (= B = 4 K = 7's), independent of B
    assert WP.rounds_snapshots_bytes(cfg) == I.snapshot_bytes_per_chip(8, 8)


def test_wide_plan_refuses_64_rows_without_the_flag(monkeypatch, expect_error):
    monkeypatch.setenv("QWEN4_WIDE", "8")
    with expect_error(ValueError, "not a compile target"):
        WP.check_served(8, 8)
    WP.check_served(4, 8)


def test_lane_shifts_for_eight_users_g8_span_two_lane_tiles():
    sh = [11, 12, 13, 14, 15, 16, 17, 18]
    ls = mtp_v2.lane_shifts(sh, 8, 4, 8)
    assert len(ls) == 64
    for u in range(8):
        pair, i = divmod(u, 4)
        assert ls[32 * pair + 8 * i : 32 * pair + 8 * i + 8] == [sh[u]] * 8
    assert 0 not in ls and sorted(set(ls)) == sh  # every lane of the 64 belongs to a user (no dead lane)
    assert len(mtp_v2.lane_shifts(sh[:4], 4, 2, 8)) == 32  # B = 4 g = 8 keeps one tile


def test_lane_shifts_agree_with_iface_lane_row(rows64):
    cfg = I.compile_cfg(8, 7)
    sh = list(range(1, 9))
    ls = mtp_v2.lane_shifts(sh, 8, cfg.h, cfg.W)
    for u in range(8):
        for j in range(8):
            assert ls[I.lane_row(cfg, u // cfg.h, u % cfg.h, j)] == sh[u]


# ---- server ---------------------------------------------------------------------------------------------------------------------------------
def test_server_k_max_at_64_and_128_rows(rows64):
    assert (wide.rows_limit(), wide.k_max(8), wide.k_max(16)) == (64, 7, 3)
    assert wide.parse_kbr("4:7,8:7", 7, 8) == ((4, 7), (8, 7)) and wide.parse_kbr("4:7,8:3", 7, 8) == ((4, 7), (8, 3))


def test_server_flag_off_k7_at_b8_is_refused(expect_error):
    with expect_error(ValueError, "K <= 3"):
        wide.WideState(
            8,
            7,
            SimpleNamespace(wide_widths=(8,), round_wide=1, commit_wide=1),
            drafter=SimpleNamespace(propose=lambda *a: None),
        )


def test_wide_state_accepts_b8_k7_with_the_flag(rows64):
    ws = wide.WideState(
        8,
        7,
        SimpleNamespace(wide_widths=(4, 8), round_wide=1, commit_wide=1),
        drafter=SimpleNamespace(propose=lambda *a: None),
    )
    assert ws.K == 7


# ---- spec_build ----------------------------------------------------------------------------------------------------------------------------
def test_spec_build_lane_rows_and_check_config_at_64_rows(rows64, expect_error):
    assert [sb.lane_rows(B) for B in (4, 8, 16)] == [8, 8, 4]
    sb.check_config(8, 7)
    with expect_error(ValueError, "not a compiled verify geometry"):
        sb.check_config(16, 7)
    for B, K in I.SERVED:
        sb.check_config(B, K)


def test_spec_build_at_128_rows(rows128):
    assert [sb.lane_rows(B) for B in (4, 8, 16)] == [8, 8, 8]
    sb.check_config(16, 7)
    sb.check_config(8, 7)


def test_kernel_blockers_name_what_is_left(rows64):
    b = sb.kernel_blockers(8, 7)
    txt = "\n".join(b)
    assert (
        "GDN chunk kernel" in txt
        and "MoE at 64 rows" in txt
        and "gr_read" in txt
        and "words consumers" in txt
        and "walk op" not in txt  # D-796 K-E: the 64-word walk row serves B 8 K 7
    )
    assert "walk op" in "\n".join(sb.kernel_blockers(16, 7))
    assert sb.kernel_blockers(4, 7) == [] and sb.kernel_blockers(8, 3) == []


# ---- drafter host side ---------------------------------------------------------------------------------------------------------------------
def test_default_lane_rows():
    assert [default_lane_rows(B) for B in (1, 4, 8, 16)] == [8, 8, 4, 2]
    assert [default_lane_rows(B, 64) for B in (4, 8, 16)] == [8, 8, 4]
    assert [default_lane_rows(B, 128) for B in (8, 16)] == [8, 8]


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


@pytest.mark.parametrize("B", [8, 16])
def test_drafter_tables_and_pack_at_n_64_and_128(B):
    """B x 8 block rows (n = 64 at B 8, 128 at 16): the host tables keep the stage_round layout and the packed ints grow by id rows only (taps [5, n, 2048], words per lane unchanged)."""
    R_, qh, hd = 8, 4, CFG.hd
    n, rows = B * R_, qh * R_
    p_ctx = [16 + 301 * i for i in range(B)]
    p_blk = [p + 3 for p in p_ctx]
    T = build_tables(CFG, B, p_ctx, p_blk, qh, lean=True, rows=R_)
    assert T.ctx_cos.shape[0] == n and T.blk_cos.shape[0] == n and T.mask.shape == (B, 1, qh * R_, CFG.ring_slots)
    # verify layout: row r of the ctx tables is position p_ctx[r % B] + r // B; the block is lane major
    cpos = np.array([p_ctx[r % B] + r // B for r in range(n)])
    bpos = np.array([p_blk[r // R_] + r % R_ for r in range(n)])
    cc, cs = R.rope_rows(cpos, hd, CFG.theta, T.ctx_cos.dtype)
    bc, bs = R.rope_rows(bpos, hd, CFG.theta, T.ctx_cos.dtype)
    assert torch.equal(bits(T.ctx_cos), bits(cc)) and torch.equal(bits(T.blk_sin), bits(bs))
    ids = torch.randint(0, 248320, (B, R_))
    a, q, ints = pack_round_host(T, ids.reshape(-1), B, qh, hd, 1.0, rows=R_)
    nid = n // POS_WORDS
    assert pk_rows(2) == 8 and pk_rows(4) == 8 and pk_rows(8) == 10
    assert a.shape == (4 * n, hd) and q.shape == (B, 1, 2 * rows, hd) and ints.shape == (1, 1, pk_rows(nid), POS_WORDS)
    w = ints.reshape(-1, POS_WORDS)
    assert w[0].tolist() == p_ctx + [0] * (POS_WORDS - B) and w[1].tolist() == p_blk + [0] * (POS_WORDS - B)
    assert torch.equal(w[2 : 2 + nid].reshape(-1), ids.reshape(-1).to(torch.int32)) and not w[2 + nid :].any()
    for j, name in enumerate(("ctx_cos", "ctx_sin", "blk_cos", "blk_sin")):
        assert torch.equal(bits(a[j * n : (j + 1) * n]), bits(getattr(T, name))), name


def test_pack_at_32_rows_is_the_old_layout():
    T = build_tables(CFG, 4, [16, 2100, 96, 5000], [20, 2110, 100, 5003], 4, lean=True)
    ids = torch.randint(0, 248320, (4, 8))
    _, _, ints = pack_round_host(T, ids.reshape(-1), 4, 4, CFG.hd)
    assert ints.shape == (1, 1, 8, POS_WORDS) and torch.equal(
        ints.reshape(8, POS_WORDS)[2:4].reshape(-1), ids.reshape(-1).to(torch.int32)
    )


# ---- DRAM ----------------------------------------------------------------------------------------------------------------------------------
def test_gdn_round_bytes_the_snapshot_strategy_that_fits(expect_error):
    head_b8 = 472 * (1 << 20)  # KS s5: headroom to the budget of the B = 8 spec entry
    dense = {(B, W): dram.gdn_round_bytes(B, W, "dense") for B, W in ((4, 8), (8, 4), (8, 8), (16, 8))}
    chunk = {(B, W): dram.gdn_round_bytes(B, W, "chunk") for B, W in ((4, 8), (8, 4), (8, 8), (16, 8))}
    assert dense[(4, 8)] == 440_401_920 and dense[(8, 8)] == 880_803_840 and dense[(16, 8)] == 1_761_607_680
    assert dense[(8, 8)] - dense[(8, 4)] == 503_316_480 and dense[(8, 8)] - dense[(8, 4)] > head_b8 - (
        8 << 20
    )  # +0.469 GiB over K = 3: eats the whole headroom (472 MiB), nothing left for the 0.97 margin
    assert (
        chunk[(8, 8)] < 0.1 * GIB and chunk[(8, 8)] - chunk[(8, 4)] < 0.06 * GIB
    )  # V2 pending records: +0.05 GiB over (8, 3)
    assert chunk[(16, 8)] < 0.2 * GIB < dense[(16, 8)] / 8
    with expect_error(ValueError):
        dram.gdn_round_bytes(8, 8, "x")


def test_usage_charges_the_chunk_state_only_for_the_multi_tile_geometry(monkeypatch, rows64):
    for k, v in dict(QWEN4_PREFIX_CACHE="1", QWEN4_QSA_LIVE_LANES="1", QWEN4_QSA_KSPLIT="1").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(dram.ROW_ENV, "576")
    o = lambda B: SimpleNamespace(users=32, live=B, mtp_pair_users=None, context=1 << 20)  # noqa: E731
    monkeypatch.setenv(wide.ENV, "3")
    u3 = dram.usage(o(8))
    assert "gdn_round" not in u3
    monkeypatch.setenv(wide.ENV, "7")
    u7 = dram.usage(o(8))
    assert u7["gdn_round"] == dram.gdn_round_bytes(8, 8) and u7["other"] == u3["other"] + u7["gdn_round"]
    assert u7["draft"] == u3["draft"]  # lane rings are per lane, not per row
    monkeypatch.setenv(wide.ENV, "7")
    assert "gdn_round" not in dram.usage(o(4))
