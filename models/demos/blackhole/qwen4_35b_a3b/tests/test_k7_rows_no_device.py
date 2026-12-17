# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-V (D-796), CPU only: multi-tile (2-tile, 64-row) row ops for B = 8 K = 7, behind ``QWEN4_K7_ROWS`` (default OFF).
Mock env, host only:  nice -n 19 taskset -c 4-7 python -m pytest -q -p no:cacheprovider <this file>
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I

PERF = Path(__file__).parent / "perf" / "moeblock"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, PERF / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def k7(monkeypatch):
    monkeypatch.setenv(I.ENV_K7_ROWS, "1")


@pytest.fixture
def k7x(monkeypatch):
    monkeypatch.setenv(I.ENV_K7_ROWS, "2")


# ---------------------------------------------------------------- iface: the flag, Cfg, SERVED
def test_default_off_is_the_frozen_contract(monkeypatch, expect_error):
    monkeypatch.delenv(I.ENV_K7_ROWS, raising=False)
    assert I.rows_cap() == 32 and I.served_pairs() == I.SERVED
    for B, K in ((8, 7), (16, 7), (8, 4)):
        with expect_error(ValueError, "do not fit"):
            I.Cfg(B, K)
    with expect_error(ValueError, "."):
        I.compile_cfg(8, 7)
    for B, K in I.SERVED:  # every frozen geometry: one tile, identical derived values
        c = I.Cfg(B, K)
        assert c.tiles == 1 and c.padded_rows == 32 and c.lanes_per_pair == 16 and c.lane_rows == 32
        assert c.pad_rows == 32 - c.rows


def test_flag_values(monkeypatch, expect_error):
    for v, cap in (("", 32), ("0", 32), ("1", 64), ("2", 128)):
        monkeypatch.setenv(I.ENV_K7_ROWS, v)
        assert I.rows_cap() == cap
    monkeypatch.setenv(I.ENV_K7_ROWS, "3")
    with expect_error(ValueError, "."):
        I.rows_cap()


def test_flag_on_opens_8_7_only_and_keeps_every_frozen_geometry(k7, expect_error):
    c = I.compile_cfg(8, 7)
    assert (c.rows, c.tiles, c.padded_rows, c.pad_rows, c.h, c.lanes_per_pair, c.lane_rows) == (64, 2, 64, 0, 4, 32, 64)
    assert c.served
    with expect_error(ValueError, "."):
        I.compile_cfg(16, 7)  # level 2 only
    with expect_error(ValueError, "do not fit"):
        I.Cfg(16, 7)  # 128 rows > the 64 cap
    with expect_error(ValueError, "W \\|"):
        I.Cfg(8, 5)  # 48 rows, W = 6: a user would straddle two lane tiles
    for B, K in I.SERVED:
        c = I.Cfg(B, K)
        assert c.tiles == 1 and c.lanes_per_pair == 16 and c.padded_rows == 32  # the flag changes no frozen geometry


def test_level_2_opens_16_7(k7x):
    c = I.compile_cfg(16, 7)
    assert (c.rows, c.tiles, c.h, c.lanes_per_pair, c.lane_rows) == (128, 4, 8, 64, 128)
    assert I.compile_cfg(8, 7).tiles == 2


def test_rows_ids_and_d2h_words_per_tile(k7, expect_error):
    c = I.Cfg(8, 7)
    x = np.arange(100, 108)
    d = np.arange(1000, 1056).reshape(8, 7)
    ids = I.pack_ids(c, x, d)
    assert ids.shape == (64,) and ids.dtype == np.uint32
    for u in range(8):  # compact row j B + u
        assert ids[I.compact_row(c, u, 0)] == x[u]
        for j in range(1, 8):
            assert ids[I.compact_row(c, u, j)] == d[u, j - 1]
    t0, t1 = I.split_tiles(ids, c)  # tile 0 = round rows j = 0..3, tile 1 = j = 4..7, every user in both
    assert (t0 == ids[:32]).all() and (t1 == ids[32:]).all()
    assert set(I.compact_user_row(c, r)[1] for r in range(32)) == {0, 1, 2, 3}
    assert set(I.compact_user_row(c, r)[1] for r in range(32, 64)) == {4, 5, 6, 7}
    assert (I.unpack_rows(c, ids)[:, 0] == x).all() and (I.unpack_rows(c, ids)[:, 1:] == d).all()
    assert I.d2h_words(c) == 64 + 8 + 64
    y = np.arange(64)
    buf = I.pack_d2h(c, x, d, np.ones(8), y)
    u = I.unpack_d2h(c, buf)
    assert (u["x_next"] == x).all() and (u["d_next"] == d).all() and (u["y"] == I.unpack_rows(c, y)).all()
    assert (I.next_ids(c, buf) == ids).all()
    with expect_error(ValueError, "."):
        I.pack_d2h(c, x, d, np.ones(8), np.arange(32))  # a one-tile Y word vector is refused
    # a one-tile round padded rows are untouched: B W < padded
    one = I.Cfg(4, 3)
    assert I.pack_ids(one, np.arange(4), np.zeros((4, 3))).shape == (32,)


def test_pad_compact_two_tiles_for_a_partial_second_tile(monkeypatch):
    monkeypatch.setenv(I.ENV_K7_ROWS, "2")
    c = I.Cfg(6, 7)  # 48 rows: tile 1 holds 16 live rows
    assert (c.tiles, c.rows, c.pad_rows) == (2, 48, 16)  # W = 8 divides 32, so it is legal
    v = I.pad_compact(c, np.arange(48))
    assert v.shape == (64,) and (v[48:] == v[0]).all() and (v[:48] == np.arange(48)).all()


@pytest.mark.parametrize("flag,B", (("1", 8), ("2", 16)))
def test_lane_maps_one_lane_tile_per_pair(monkeypatch, flag, B):
    monkeypatch.setenv(I.ENV_K7_ROWS, flag)
    c = I.Cfg(B, 7)
    lt = I.lane_to_compact(c)
    assert lt.shape == (c.lane_rows,)
    ltp = c.lanes_per_pair // 32  # lane tiles per pair
    for pair in range(2):
        for i, u in enumerate(I.users_of_pair(c, pair)):
            for j in range(c.W):
                r = I.lane_row(c, pair, i, j)
                tile, row = divmod(r, 32)
                assert (
                    pair * ltp <= tile < (pair + 1) * ltp
                )  # a pair owns whole lane tiles: no tile shared by two pairs
                assert lt[r] == I.compact_row(c, u, j)
                assert divmod(I.lane_row(c, pair, i, 0), 32)[0] == tile  # a user's W rows sit in ONE lane tile
    assert (lt >= 0).all()  # B = 8 / 16 K = 7: no dead lane
    # the lane position vector: row j of user u at pos[u] + j
    pos = np.arange(B) * 1000
    lp = I.lane_positions(c, pos)
    for r, cr in enumerate(lt):
        u, j = I.compact_user_row(c, int(cr))
        assert lp[r] == pos[u] + j
    # dense P == the 32 x 32 blocks the device chain runs
    for pair in range(2):
        P = I.lane_perm_matrix(c, pair)
        blocks = I.lane_perm_blocks(c, pair)
        x = np.random.default_rng(1).standard_normal((c.padded_rows, 4)).astype(np.float32)
        out = np.zeros((c.lane_rows, 4), np.float32)
        for (l, t), b in blocks.items():
            out[32 * l : 32 * l + 32] += b @ x[32 * t : 32 * t + 32]
        assert np.array_equal(out, P @ x)
        # pair p's blocks live ONLY in its own lane tiles
        assert {l // ltp for (l, _t) in blocks} == {pair}
        # each lane tile is fed from both compact tiles (users of the pair have rows in tile 0 AND tile 1)
        assert {t for (_l, t) in blocks} == set(range(c.tiles))


def test_one_tile_lane_maps_unchanged(monkeypatch):
    monkeypatch.delenv(I.ENV_K7_ROWS, raising=False)
    c = I.Cfg(4, 7)
    assert I.lane_row(c, 1, 0, 0) == 16 and I.lane_perm_matrix(c, 0).shape == (32, 32)
    b = I.lane_perm_blocks(c, 0)
    assert list(b) == [(0, 0)] and (b[(0, 0)] == I.lane_perm_matrix(c, 0)).all()
    monkeypatch.setenv(I.ENV_K7_ROWS, "1")  # the flag does not move a one-tile geometry
    assert (I.lane_perm_matrix(I.Cfg(4, 7), 1) == I.lane_perm_matrix(c, 1)).all()


# ---------------------------------------------------------------- MoE: two row-group calls on ONE weight copy
class _FakeOp:
    """a stand-in for the row-group op: out = f(x, route-id, weights-id), one launch log shared by all ops"""

    log = []

    def __init__(self, kind, *a, **k):
        self.kind, self.rows = kind, k.get("rows")

    def __call__(self, *a, **k):
        _FakeOp.log.append((self.kind, id(self)))


def test_stream_experts_tiles_share_one_weight_copy(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import block as xb

    uploads = []
    ident_calls = []
    fake_cmm = SimpleNamespace(
        GateUpStreamCmm=lambda mesh, h, i, e, rows, readers, trim: _FakeOp("gu", rows=rows),
        DownStreamCmm=lambda mesh, h, i, e, rows, readers, gu: _FakeOp("dn", rows=rows),
        identity_tile=lambda mesh: ident_calls.append(1) or object(),
        act_tensor=lambda mesh, i, rows: object(),
        block_out_tensor=lambda mesh, h: object(),
        make_route=lambda mesh, idx, sc, lo: SimpleNamespace(idx=idx, scores=sc),
    )
    fake_xs = SimpleNamespace(
        to_stream_tensor=lambda mesh, t: uploads.append(1) or object(),
        gate_up_layout=lambda a, b, banks: None,
        down_layout=lambda w, banks: None,
        IDS_PAGE_BYTES=64,
    )
    monkeypatch.setattr(xb, "cmm", fake_cmm)
    monkeypatch.setattr(xb, "xs", fake_xs)
    monkeypatch.setattr(xb.ttnn, "from_torch", lambda *a, **k: object())
    monkeypatch.setattr(xb.ttnn, "ReplicateTensorToMesh", lambda m: object())
    mesh = SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=8))
    geo = SimpleNamespace(hidden=64, inter=32, local_experts=4, local_lo=0)
    w0, w1, w2 = torch.zeros(4, 64, 32), torch.zeros(4, 64, 32), torch.zeros(4, 32, 64)
    t = xb.StreamExpertsTiles(mesh, geo, w0, w1, w2, tiles=2)
    assert len(uploads) == 2 and len(ident_calls) == 1  # w_gu + w_dn ONCE for both tiles, one identity tile
    a, b = t.parts
    assert a.w_gu is b.w_gu and a.w_dn is b.w_dn and a.ident is b.ident and a.ids is b.ids and a.sc is b.sc
    assert (
        a.act is not b.act and a.out is not b.out and a.gu is not b.gu and a.dn is not b.dn
    )  # own ops / buffers per tile
    assert a.rows == b.rows == 32 and a.gu.rows == 32 and t.rows == 64 and len(t.outs) == 2
    # per-tile dispatch: tile t reads tile t's inputs
    xs_, sh_, ix_, sc_ = [object(), object()], [object(), object()], [object(), object()], [object(), object()]
    seen = []
    monkeypatch.setattr(
        xb.StreamExperts, "__call__", lambda self, x, sh, i, s: seen.append((self, x, sh, i, s)) or self.out
    )
    outs = t(xs_, sh_, ix_, sc_)
    assert [s[0] for s in seen] == [a, b] and outs == [a.out, b.out]
    for k, (_p, x, sh, i, s) in enumerate(seen):
        assert (x, sh, i, s) == (xs_[k], sh_[k], ix_[k], sc_[k])
    with expect_error(ValueError, "."):
        t(xs_[:1], sh_, ix_, sc_)
    with expect_error(ValueError, "."):
        xb.StreamExpertsTiles(mesh, geo, w0, w1, w2, tiles=1)


def test_stream_experts_single_tile_build_is_unchanged(monkeypatch, expect_error):
    """share=None builds exactly what it built before (one upload pair, its own scratch)"""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import block as xb

    up = []
    fake_cmm = SimpleNamespace(
        GateUpStreamCmm=lambda *a, **k: _FakeOp("gu"), DownStreamCmm=lambda *a, **k: _FakeOp("dn"),
        identity_tile=lambda m: object(), act_tensor=lambda *a: object(), block_out_tensor=lambda *a: object(),
    )  # fmt: skip
    monkeypatch.setattr(xb, "cmm", fake_cmm)
    monkeypatch.setattr(
        xb,
        "xs",
        SimpleNamespace(
            to_stream_tensor=lambda m, t: up.append(1) or object(),
            gate_up_layout=lambda *a: 0,
            down_layout=lambda *a: 0,
            IDS_PAGE_BYTES=64,
        ),
    )
    monkeypatch.setattr(xb.ttnn, "from_torch", lambda *a, **k: object())
    monkeypatch.setattr(xb.ttnn, "ReplicateTensorToMesh", lambda m: object())
    geo = SimpleNamespace(hidden=64, inter=32, local_experts=4, local_lo=0)
    s = xb.StreamExperts(
        SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=8)),
        geo,
        torch.zeros(4, 64, 32),
        torch.zeros(4, 64, 32),
        torch.zeros(4, 32, 64),
        rows=32,
    )
    assert len(up) == 2 and s.rows == 32
    with expect_error(AssertionError, "."):
        xb.StreamExperts(
            SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=8)),
            geo,
            torch.zeros(3, 64, 32),
            torch.zeros(4, 64, 32),
            torch.zeros(4, 32, 64),
            rows=32,
        )


# ---------------------------------------------------------------- moe_front over tiles
def test_front_tile_helpers(expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_front import wide

    assert [wide.tile_live_tokens(64, t) for t in range(2)] == [32, 32]
    assert (
        [wide.tile_live_tokens(48, t) for t in range(2)] == [32, 16]
        and wide.tile_count(33) == 2
        and wide.tile_count(32) == 1
    )
    with expect_error(ValueError, "."):
        wide.tile_live_tokens(64, 2)
    assert (
        wide.block_kind_tiles(4, 2) == "k2a"
        and wide.block_kind_tiles(4, 8) == "stock"
        and wide.block_kind_tiles(8, 8) == "rg32x2"
        and wide.block_kind_tiles(16, 8) == "rg32x4"
    )
    # the all-live B = 8 W = 8 round: every row of both tiles routes by itself
    tabs = wide.source_table_tiles(8, 8)
    assert tabs == [list(range(32)), list(range(32))]
    # an idle lane: its rows (u = 3 of 8, rows 3, 11, ..) route by the lowest live row of THEIR tile
    live = [u != 3 for u in range(8)]
    t0, t1 = wide.source_table_tiles(8, 8, live)
    assert t0[3] == 0 and t0[11] == 0 and t1[3] == 0 and t0[4] == 4 and t1[5] == 5  # tile-local row indices
    # the one-tile helper agrees with the tiled one at 32 rows
    assert wide.source_table_tiles(4, 8)[0] == wide.source_table(4, 8)
    # a 48-row round: tile 1's 16 padded rows route by its row 0
    t0, t1 = wide.source_table_tiles(6, 8)
    assert t1[:16] == list(range(16)) and t1[16:] == [0] * 16


class _FakeFront:
    made = []

    def __init__(self, mesh, weights, routing_l1, opts, layout=None, drain=None):
        self.weights, self.layout, self.live, self.calls = weights, layout or object(), 32, []
        _FakeFront.made.append(self)

    def set_live_tokens(self, n):
        self.live = n

    def __call__(self, x):
        self.calls.append(x)
        return dict(shared=("sh", id(self)), idx_l1=("i", id(self)), scores_l1=("s", id(self)))


def test_front_tiles_share_weights_and_layout_and_fold_per_tile(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_front as mf

    _FakeFront.made.clear()
    monkeypatch.setattr(mf, "MoeFront", _FakeFront)
    w = {"wr": 1}
    ft = mf.MoeFrontTiles(None, w, None, 2)
    a, b = ft.fronts
    assert a.weights is b.weights is w and b.layout is a.layout  # one upload, one layout check
    ft.set_live_rows(48)
    assert (a.live, b.live) == (32, 16)
    with expect_error(ValueError, "."):
        ft.set_live_rows(64 + 32)  # 3 tiles
    outs = ft(["x0", "x1"])
    assert a.calls == ["x0"] and b.calls == ["x1"] and outs[0]["shared"] != outs[1]["shared"]  # per-tile outputs
    with expect_error(ValueError, "."):
        ft(["x0"])
    with expect_error(ValueError, "."):
        mf.MoeFrontTiles(None, w, None, 1)


# ---------------------------------------------------------------- the model flag
def test_block_opts_tiles_flag(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag as mf

    for leak in (
        "QWEN4_WIDE",
        "QWEN4_DFL_K",
    ):  # other host suites set these in os.environ without restoring: the wide round forces the stream off (wide_plan.moe_stream_forced_off)
        monkeypatch.delenv(leak, raising=False)
    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    monkeypatch.setenv("QWEN4_MOE32", "1")
    monkeypatch.delenv(I.ENV_K7_ROWS, raising=False)
    with expect_error(ValueError, "QWEN4_K7_ROWS"):
        mf.block_opts(live=8, rows=64)  # flag off: 64 rows are refused, never a silent stock fallback
    o32 = mf.block_opts(live=32, rows=32)
    assert o32.tiles == 1 and o32.stream32
    monkeypatch.setenv(I.ENV_K7_ROWS, "1")
    o = mf.block_opts(live=8, rows=64)
    assert o.tiles == 2 and o.stream and o.stream32 and o.stream_rows == 32
    assert mf.block_opts(live=32, rows=32) == o32  # the flag changes no 32-row build
    with expect_error(ValueError, "."):
        mf.block_opts(live=16, rows=128)  # level 1 caps at 64
    monkeypatch.setenv(I.ENV_K7_ROWS, "2")
    assert mf.block_opts(live=16, rows=128).tiles == 4
    with expect_error(ValueError, "."):
        mf.block_opts(live=8, rows=48)  # whole tiles only
    monkeypatch.delenv("QWEN4_MOE32")
    with expect_error(ValueError, "QWEN4_MOE32"):
        mf.block_opts(live=8, rows=64)
