# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-V integration (D-796), CPU only, NO device: the B = 8 K = 7 (64 rows, 2 carrier tiles) model wiring, with a torch stand-in for the few ttnn ops the new code calls.

* GdnShard.mixer_chunk_tiles  (half-tile permutation P / P^T around ONE launch)  == the per-user reference on the carrier rows ``j B + u``
* QsaShard.mixer_lanes_tiles  (the [32, 64] canonical composite as 32 x 32 blocks)  == the dense composite
* PleBatchTiles / CommitBatchTiles math (taps by blocks, same-round shift across the tile boundary, commit gather)  == the dense 64-row numpy models of ``wide_feed``
* MtpWideModel._stage_body_tiles  (list-of-tiles residual flow, seams per tile, head per tile, token rows) == the same body at 64 rows in one array
* kernel_blockers(8, 7) / check_tiles with the flags; flag off = the old refusals
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as LY
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_wide as MW
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import chunk_plan as CP
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP

B, W, TL_ = 8, 8, 4
FLAGS = {
    "QWEN4_WIDE_ROWS64": "1",
    "QWEN4_K7_ROWS": "1",
    "QWEN4_GDN_TILE_LANES": "4",
    "QWEN4_WIDE_GDN": "chunk",
    "QWEN4_GDN_COMMIT_WIDE": "1",
    "QWEN4_MOE_STREAM": "1",
    "QWEN4_MOE32": "1",
    "QWEN4_WIDE": "8",
}
ALL_ENV = tuple(FLAGS) + (
    "QWEN4_DFL_K",
    "QWEN4_WIDE_FEED",
    "QWEN4_WIDE_PLE_BATCH",
    "QWEN4_WIDE_COMMIT_BATCH",
    "QWEN4_WIDE_ABSORB",
)


@pytest.fixture
def flags(monkeypatch):
    for k in ALL_ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in FLAGS.items():
        monkeypatch.setenv(k, v)
    return I.Cfg(B, W - 1)


@pytest.fixture
def noflags(monkeypatch):
    for k in ALL_ENV:
        monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------------------------------------- a torch stand-in for the ttnn ops the new code calls
def fake_ttnn():
    t = lambda x: x  # noqa: E731
    return SimpleNamespace(
        bfloat16=None,
        concat=lambda xs, dim=0, memory_config=None: torch.cat(list(xs), dim=dim),
        matmul=lambda a, b, **kw: a.float() @ b.float(),
        add=lambda a, b, memory_config=None: a + b,
        slice=lambda x, s, e: x[tuple(slice(a, b) for a, b in zip(s, e))],
        deallocate=lambda x: None,
        L1_MEMORY_CONFIG=None,
        to_memory_config=lambda x, mc: t(x),
    )


# ---------------------------------------------------------------------------------------------- GDN half-tile permutation around one launch
def row_of(u, j, tl=TL_):
    return (u // tl) * 32 + j * tl + u % tl  # the kernel's layout (KV doc: carrier_row + the page shift u // TL tiles)


def gdn_shard(flags):
    h = SimpleNamespace(
        tl=TL_, rows=64, ckc=None,
        P=torch.from_numpy(CP.half_perm_matrix(B, W, TL_)).reshape(1, 1, 64, 64),
        out=torch.zeros(1, 1, 64, 6),
    )  # fmt: skip
    g = LY.GdnShard.__new__(LY.GdnShard)
    g.half, g.table, g.rec, g.packed_taps = h, object(), None, None
    h.PT = h.P.transpose(-1, -2).contiguous()
    g.ring_stack, g.taps, g.constants, g.norm, g.state = None, None, None, None, None
    g.project = lambda blk: blk  # the in-projection is row-wise: identity stand-in
    g.out_project = lambda src: src * 2  # row-wise
    return g, h


def per_user_scan(x_u):  # x_u [W, C]: a recurrent (cumulative) function over the user's W rows
    return torch.cumsum(x_u, dim=0)


def test_gdn_mixer_chunk_tiles_equals_the_per_user_reference(flags, monkeypatch):
    g, h = gdn_shard(flags)
    monkeypatch.setattr(LY, "ttnn", fake_ttnn())
    monkeypatch.setattr(LY.gs, "KERNEL_REAL", True)
    seen = {}

    class Ctx:
        def __enter__(self):
            seen["ctx"] = True

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        LY.gs, "chunk_round", lambda w, tile_lanes_=None, **k: (seen.update(w=w, tl=tile_lanes_), Ctx())[1]
    )

    def run(
        proj, hist, write, taps, consts, norm, state, out, **kw
    ):  # the half-tile kernel: tile h rows (j TL + u % TL) belong to user h TL + u % TL
        assert tuple(proj.shape) == (1, 1, 64, 6)
        for u in range(B):
            rows = [row_of(u, j) for j in range(W)]
            out[0, 0, rows] = per_user_scan(proj[0, 0, rows])

    monkeypatch.setattr(LY.gs, "run", run)
    rng = torch.Generator().manual_seed(3)
    carrier = torch.randn(1, 1, 64, 6, generator=rng)  # compact rows j B + u
    blocks = [carrier[:, :, 32 * t : 32 * t + 32].clone() for t in range(2)]
    outs = g.mixer_chunk_tiles(blocks, W)
    got = torch.cat(outs, dim=2)[0, 0]
    want = torch.zeros(64, 6)
    for u in range(B):
        rows = [j * B + u for j in range(W)]
        want[rows] = 2 * per_user_scan(carrier[0, 0, rows])
    assert torch.equal(got, want) and seen["w"] == W and seen["tl"] == TL_


def test_gdn_mixer_chunk_tiles_refuses_without_the_real_kernel(flags, monkeypatch, expect_error):
    g, _ = gdn_shard(flags)
    monkeypatch.setattr(LY.gs, "KERNEL_REAL", False)
    with expect_error(RuntimeError, "REAL chunked round"):
        g.mixer_chunk_tiles([None, None], W)


# ---------------------------------------------------------------------------------------------- QSA lane tiles
def test_qsa_lane_tiles_equal_the_dense_composite(flags, monkeypatch):
    cfg = flags
    monkeypatch.setattr(LY, "ttnn", fake_ttnn())
    monkeypatch.setattr(
        torch.Tensor, "memory_config", lambda self: None, raising=False
    )  # the stand-in tensors carry no memory config
    for pair in (0, 1):
        P = torch.from_numpy(WP.lane_perm(cfg, pair, True))  # [32, 64]
        assert P.shape == (32, 64)
        q = LY.QsaShard.__new__(LY.QsaShard)
        q.perm_in = None
        q.lane_perm_tiles = (
            [P[:, 32 * t : 32 * t + 32].reshape(1, 1, 32, 32) for t in range(2)],
            [P.t()[32 * t : 32 * t + 32].reshape(1, 1, 32, 32) for t in range(2)],
            None,
        )
        q.mixer = lambda lanes, permute=True: lanes * 3 + 1  # the lanes chain: row-wise stand-in
        blocks = [torch.randn(1, 1, 32, 5, generator=torch.Generator().manual_seed(t)) for t in range(2)]
        got = q.mixer_lanes_tiles(blocks)
        x = torch.cat(blocks, dim=2)[0, 0]
        want = P.t() @ (3 * (P @ x) + 1)  # [64, 5]
        assert torch.equal(torch.cat(got, dim=2)[0, 0], want)


# ---------------------------------------------------------------------------------------------- PLE: taps / commit by 32 x 32 blocks == the dense 64-row models
def _ple_inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    ring = torch.randn(9, 4, 32, 16, generator=g)
    xn = torch.randn(4, 64, 16, generator=g)
    pos = np.array([5, 17, 3, 40, 22, 8, 90, 61])
    return ring, xn, pos


def test_ple_taps_by_blocks_equal_the_dense_taps_across_the_tile_boundary():
    ring, xn, pos = _ple_inputs()
    rows, w = B * W, W
    slot9c = WF.slot9_carrier_host(pos, w, 0, rows=rows)  # [9, 1, 64, 1]
    dense = WF.batched_taps(ring, slot9c.float(), xn, B, w)
    bc = WF.bcast_matrix(B, 32).float()  # B | 32: the same block on every tile
    rep = torch.einsum("rl,sklh->skrh", bc, ring)
    shifts = {i: WF.tile_blocks(WF.shift_back_matrix(9 - WF.DIL * i, B, rows)) for i in WF.same_round_taps(w)}
    for t in range(2):
        consts = [WF.tap_const(i, B, rows)[:, :, 32 * t : 32 * t + 32].float() for i in range(3)]
        s9 = slot9c[:, :, 32 * t : 32 * t + 32].float()
        for i in range(3):
            g = (rep * (s9 == consts[i]).float()).sum(0)
            if i in shifts:
                for (tt, tp), blk in shifts[i].items():
                    if tt == t:
                        g = g + torch.einsum("rl,klh->krh", blk, xn[:, 32 * tp : 32 * tp + 32])
            assert torch.equal(g, dense[i][:, 32 * t : 32 * t + 32]), (t, i)
    assert any(tp != tt for i in shifts for (tt, tp) in shifts[i]), "the test must cross the tile boundary"


def test_ple_commit_by_blocks_equals_the_dense_commit():
    ring, xn, pos = _ple_inputs(1)
    adv = np.array([1, 8, 3, 8, 2, 5, 8, 4])
    wrow, anyc = WF.commit_masks_host(pos, adv, W, rows=64)
    dense = WF.batched_commit(ring, xn, wrow, anyc, B)
    bct = WF.bcast_t_matrix(B, 32).float()
    u = 0
    for t in range(2):
        g = bct[None] * wrow.float()[..., 32 * t : 32 * t + 32].reshape(9, 1, 32)
        u = u + torch.einsum("slr,krh->sklh", g, xn[:, 32 * t : 32 * t + 32])
    got = torch.where(anyc.float() > 0, u, ring)
    assert torch.equal(got, dense)


def test_ple_batch_tiles_refuses_without_the_compact_commit(flags, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_ple_batch as PB

    with expect_error(ValueError, "CommitBatchTiles"):
        PB.PleBatchTiles(None, None, B, W, lambda: W, xn_keep=None)


# ---------------------------------------------------------------------------------------------- the stage body over a list of tiles
class _Layer:
    def __init__(self, kind, index):
        self.kind, self.index = kind, index

    # the row-wise ops, on numpy tiles [32, H]
    def hc_read(self, which, R):
        block = R + 1.0
        return block, block.mean(-1, keepdims=True)

    def hc_write(self, which, reduced, R, coef):
        return R + coef * reduced


def _users_scan(x):  # x [64, H] compact rows j B + u: per-user cumulative over j
    out = np.zeros_like(x)
    for u in range(B):
        out[[j * B + u for j in range(W)]] = np.cumsum(x[[j * B + u for j in range(W)]], axis=0)
    return out


class _Parts:
    def residual(self, ids):
        return np.repeat(ids.reshape(-1, 1).astype(np.float64), 4, axis=1) * 0.01

    def head_logits(self, R):
        return R

    def tail(self, logits):
        return logits

    def can_resolve(self, g):
        return True

    def resolve(self, g, into):
        into[:] = np.argmax(np.stack([g.sum(-1), -g.sum(-1)], -1), axis=-1)

    def copy_into(self, src, dst):
        dst[:] = src


class _TLayer(_Layer):
    """Tile API of the fakes = the 64-row function on the concatenated tiles, split back (the real tile math is tested above)."""

    def mixer_chunk_tiles(self, blocks, lc, k):
        return list(np.split(_users_scan(np.concatenate(blocks)) * 0.5, 2))

    def mixer_vk_tiles(self, blocks, lc):
        return list(np.split(np.concatenate(blocks) * 0.25, 2))

    def moe_tiles(self, blocks, lc):
        return [b * 0.125 + 1 for b in blocks]


def _model(tiles):
    m = MW.MtpWideModel.__new__(MW.MtpWideModel)
    m.tiles, m.vk, m.parts = tiles, SimpleNamespace(w=W), _Parts()
    m.cfg = SimpleNamespace(ple_layers=())
    m.layers = [_TLayer("gdn", 0), _TLayer("qsa", 1), _TLayer("gdn", 2)]
    m.layer_ids = (0, 1, 2)
    m.hooks = SimpleNamespace(allreduce=lambda part, seam: part * 1.0, candidate_gather=lambda c, seam: c)
    m.ids4_t = [np.arange(32.0) + 100 * t for t in range(tiles)]
    m.R_buf_t = [np.zeros((32, 4)) for _ in range(tiles)]
    m.token_row_t = [np.zeros(32) for _ in range(tiles)]
    return m


def _run(m, st):
    return m._drive(m._stage_body(st, SimpleNamespace(pos=0)))


def test_stage_body_tiles_equals_the_64_row_flow(flags, monkeypatch):
    monkeypatch.setattr(MW, "StepCtx", lambda *a: SimpleNamespace(args=a))
    monkeypatch.setattr(MW.hc_taps, "active", lambda: None)
    m = _model(2)
    seams = []
    m.hooks = SimpleNamespace(
        allreduce=lambda part, seam: (seams.append(("ar", seam.layer, seam.block)), part)[1],
        candidate_gather=lambda c, seam: (seams.append(("cg",)), c)[1],
    )
    st = SimpleNamespace(name="ALL", embed=True, head=True, layers=[0, 1, 2], ple=False)
    _run(m, st)
    # reference: the same body on ONE 64-row array
    ids = np.concatenate(m.ids4_t)
    R = m.parts.residual(ids)
    lay = m.layers
    for L in lay:
        for which in ("attn", "mlp"):
            block, coef = L.hc_read(which, R)
            if which == "attn":
                part = _users_scan(block) * 0.5 if L.kind == "gdn" else block * 0.25
            else:
                part = block * 0.125 + 1
            R = L.hc_write(which, part, R, coef)
    want_tokens = np.zeros(64)
    m.parts.resolve(R, into=want_tokens)
    got = np.concatenate(m.token_row_t)
    assert np.array_equal(got, want_tokens)
    # one seam per tile per all-reduce (2 x 6 x 2 = ... 3 layers x 2 sub-blocks x 2 tiles) + one gather per tile
    assert sum(1 for s in seams if s[0] == "ar") == 3 * 2 * 2 and sum(1 for s in seams if s[0] == "cg") == 2


def test_stage_body_residual_stage_keeps_the_tiles(flags, monkeypatch):
    monkeypatch.setattr(MW, "StepCtx", lambda *a: SimpleNamespace(args=a))
    monkeypatch.setattr(MW.hc_taps, "active", lambda: None)
    m = _model(2)
    st = SimpleNamespace(name="A", embed=True, head=False, layers=[0], ple=False)
    _run(m, st)
    assert all(np.any(b != 0) for b in m.R_buf_t)  # stage A wrote the persistent residual of EVERY tile
    st = SimpleNamespace(name="B", embed=False, head=True, layers=[1, 2], ple=False)
    _run(m, st)
    assert all(t.shape == (32,) for t in m.token_row_t)


def test_one_tile_model_still_takes_the_old_body(noflags):
    assert MW.MtpWideModel.tiles == 1  # the class default: nothing multi-tile unless the build set it


# ---------------------------------------------------------------------------------------------- the verdict read over tile rows
def test_read_verdict_concatenates_the_tile_rows(flags):
    m = _model(2)
    m.B = B
    ids = torch.arange(64)
    parts = SimpleNamespace(read_dev0_finish=lambda p: [ids[:32].clone(), ids[32:].clone()])
    m.parts, m.check_chips = parts, True
    h = SimpleNamespace(dev0=True, pending=object(), w=W)
    y = m._read_verdict(h)
    assert y.shape == (B, W) and (y == ids.reshape(W, B).t().numpy()).all()


# ---------------------------------------------------------------------------------------------- requirements / blockers
def test_check_tiles_names_every_missing_flag(noflags, monkeypatch, expect_error):
    monkeypatch.setenv("QWEN4_WIDE_ROWS64", "1")
    cfg = I.Cfg(B, W - 1)
    with expect_error(
        NotImplementedError, r"QWEN4_WIDE_GDN=chunk.*QWEN4_GDN_TILE_LANES=4.*QWEN4_GDN_COMMIT_WIDE=1.*QWEN4_MOE32"
    ):
        MW.WideMixers.check_tiles(cfg)


def test_kernel_blockers_empty_with_the_flags_and_named_without(flags, monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import spec_build as sb

    assert sb.kernel_blockers(8, 7) == []
    sb.check_config(8, 7)
    monkeypatch.delenv("QWEN4_GDN_TILE_LANES")
    monkeypatch.delenv("QWEN4_MOE32")
    bl = sb.kernel_blockers(8, 7)
    assert bl and any("GDN" in b for b in bl) and any("QWEN4_MOE32" in b for b in bl)
    assert sb.kernel_blockers(4, 7) == [] and sb.kernel_blockers(8, 3) == []  # the 32-row geometries


def test_flags_off_check_config_and_blockers_are_the_old_refusals(noflags, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import spec_build as sb

    with expect_error(ValueError, "not a compiled verify geometry"):
        sb.check_config(8, 7)
    assert sb.kernel_blockers(8, 7)[0].startswith("verify geometry")
    sb.check_config(4, 7)
    sb.check_config(8, 3)


def test_hc_taps_tiles_complete_the_slot_with_the_last_tile(monkeypatch):
    """Taps.record at tile 0 stages, at the last tile concatenates the stage + block into the persistent slot."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_taps

    fake = fake_ttnn()
    fake.copy = lambda src, dst: dst.copy_(src)
    monkeypatch.setattr(hc_taps, "ttnn", fake)
    t = hc_taps.Taps.__new__(hc_taps.Taps)
    t.source, t.tiles, t.rows, t.written = "A", 2, 64, 0
    t.slots = [torch.zeros(1, 1, 64, 4) for _ in range(5)]
    t.stage = [[torch.zeros(1, 1, 32, 4)] for _ in range(5)]
    layer = SimpleNamespace(index=I.TAP_READ_LAYERS[2])
    a, b = torch.ones(1, 1, 32, 4), 2 * torch.ones(1, 1, 32, 4)
    t.record(layer, "attn", a, None, tile=0)
    assert not t.slots[2].any()
    t.record(layer, "attn", b, None, tile=1)
    assert torch.equal(t.slots[2], torch.cat([a, b], dim=2)) and t.written == 2
