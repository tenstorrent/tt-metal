# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP7a host checks (no device): the vectorised QSA lane tables are bit-exact with ``StepInputs.host_lanes``, the per-round input subset matches what the chain reads, the PLE
page-cache scan, the vectorised one-hot masks.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=<tests dir> tests/test_host_feed_no_device.py
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.host_feed import SUPPORTED, LaneTables, used_inputs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import PleLaneRing, lane_positions


def shape(users, ctx):
    return qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, ctx)


def tables(ctx, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(ctx, 64, generator=g), torch.randn(ctx, 64, generator=g)


def as_bits(t):
    return t.to(torch.int64) if t.dtype == torch.uint32 else t


def host_view(item):
    """What the device receives: the ttnn host tensor of (torch, dtype, layout), read back as torch."""
    t, dt, lay = item
    return ttnn.to_torch(ttnn.from_torch(t, dtype=dt, layout=lay))


def assert_same(ref: dict, fast: dict):
    assert set(fast) <= set(ref)
    for name, (t, dt, lay) in fast.items():
        rt, rdt, rlay = ref[name]
        assert (dt, lay) == (rdt, rlay), name
        assert tuple(t.shape) == tuple(rt.shape), name
        assert torch.equal(host_view((t, dt, lay)), host_view(ref[name])), name
        if t.dtype == rt.dtype and t.dtype != torch.bfloat16:  # integer tables: the torch tensors themselves are equal
            assert torch.equal(as_bits(t), as_bits(rt)), name


CTX = 8320
POSITIONS = [0, 1, 2, 3, 4, 5, 1023, 2043, 2044, 2045, 2046, 2047, 2048, 2049, 2050, 2051, 2052, 4000, 6147, 8316, 8318]


@pytest.mark.parametrize("ctx", [8320, 4224])
@pytest.mark.parametrize("users,live", [(8, 2), (8, 4), (8, 8), (16, 4), (4, 3)])
def test_lane_tables_bit_exact(ctx, users, live):
    cos, sin = tables(ctx)
    si = qs.StepInputs(shape(users, ctx), 0, cos, sin, live, 2)
    fast = LaneTables(si, SUPPORTED)
    rng = np.random.default_rng(users * 100 + live)
    for trial in range(12):
        lp = (
            rng.choice([p for p in POSITIONS if p < ctx - 1], size=2 * live).tolist()
            if trial % 2
            else rng.integers(0, ctx - 1, size=2 * live).tolist()
        )
        assert_same(si.host_lanes(lp), fast(lp))


def test_lane_tables_row0_offset_and_rpu1():
    """Non-canonical row0 (pair 1 of a single-chip lanes chain) and one row per user."""
    cos, sin = tables(CTX, 1)
    for row0, users, live, rpu in ((16, 8, 4, 2), (0, 16, 5, 1), (16, 16, 16, 1)):
        si = qs.StepInputs(shape(users, CTX), row0, cos, sin, live, rpu)
        fast = LaneTables(si, SUPPORTED)
        lp = np.random.default_rng(row0 + live).integers(0, CTX - 1, size=live * rpu).tolist()
        assert_same(si.host_lanes(lp), fast(lp))


def test_lane_tables_validation_matches_reference():
    cos, sin = tables(CTX)
    si = qs.StepInputs(shape(8, CTX), 0, cos, sin, 2, 2)
    fast = LaneTables(si, {"it_pos"})
    for bad in ([0, 1, 2], [0, 1, 2, CTX - 1], [-1, 0, 1, 2]):
        with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
            si.host_lanes(bad)
        with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
            fast(bad)
    with pytest.raises(ValueError, match="unsupported"):  # allow-pytest.raises: run with --noconftest
        LaneTables(si, {"kv_keep"})


def chain(**kw):
    base = dict(
        fused=True, idx_tail=True, idx_fast=True, kv_mode="row", seg_mask=True, mask_out=False, ksplit_host=lambda h: h
    )  # ksplit_host: the identity of a chain without K-split
    return SimpleNamespace(**{**base, **kw})


def test_used_inputs_per_chain_configuration():
    assert used_inputs(chain()) == {"cos", "sin", "cosb32", "sinb32", "it_pos", "keep_bits", "fill", "mt_row"}
    assert "neg_mask" in used_inputs(chain(seg_mask=False))
    assert "row_mask" in used_inputs(chain(mask_out=True))
    for kw in (dict(fused=False), dict(idx_tail=False), dict(idx_fast=False), dict(kv_mode="slab")):
        assert used_inputs(chain(**kw)) is None  # not analysed: every table is fed
    assert used_inputs(chain()) <= SUPPORTED
    # IDX: a chain with a paged index also reads the writer tile ids and the scorer's valid rows / bound (flag off: exactly the 8 tables above)
    assert used_inputs(chain(pidx=object())) == used_inputs(chain()) | {"it_tile", "valid_rows", "bound"}
    assert used_inputs(chain(pidx=None)) == used_inputs(chain())


def test_used_inputs_cover_every_read_of_the_fused_chain():
    """Every ``I["name"]`` read by ``QsaChipStock.steps()`` is in ``used_inputs`` or is a legacy input that only the non-fused / non-idx_tail branches read (static check of the source: a new read must extend the set)."""
    import inspect
    import re

    read = set(re.findall(r'I\["(\w+)"\]', inspect.getsource(qs.QsaChipStock.steps)))
    # reads of the idx_tail / idx_fast / kv_mode "row" / seg_mask / mt_live variant; the others sit in branches the chain does not take (checked by used_inputs' conditions)
    taken = used_inputs(
        chain(seg_mask=False, mask_out=True, pidx=object())
    )  # pidx set: the paged-index reads (it_tile, valid_rows) count too
    legacy = {
        "cosb",
        "sinb",
        "ring_keep",
        "ring_hit",
        "kv_keep",
        "kv_hit",
        "block_idx",
        "kv_start",
        "ring_slot",
        "mt_start",
        "mt_hit",
    }
    assert read - taken <= legacy, sorted(read - taken - legacy)
    assert {"cos", "sin", "cosb32", "sinb32", "it_pos", "keep_bits", "fill", "mt_row", "neg_mask", "row_mask"} <= read


def reference_onehot(slots, SLOTS=9, ROWS=32):
    m = torch.zeros(SLOTS, 1, ROWS, 1)
    for lane, s in enumerate(slots):
        if s is not None:
            m[s % SLOTS, 0, lane, 0] = 1
    return m


def test_onehot_matches_reference_loop():
    ring = PleLaneRing.__new__(PleLaneRing)
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = int(rng.integers(1, 17))
        slots = [None if rng.random() < 0.3 else int(rng.integers(0, 3000)) for _ in range(n)]
        assert torch.equal(ring._onehot(slots), reference_onehot(slots))
    assert torch.equal(ring._onehot([]), reference_onehot([]))


def test_lane_positions_unchanged_by_vectorised_tables():
    """The V2 loop feeds ``lane_positions`` to ``LaneTables``: both pairs get their own 2 x live lanes."""
    B, h = 8, 4
    pos = np.array([5, 9, 100, 2047, 3, 4000, 7, 8])
    lp = lane_positions(pos, B, h)
    cos, sin = tables(CTX)
    si = qs.StepInputs(shape(h, CTX), 0, cos, sin, h, 2)
    fast = LaneTables(si, SUPPORTED)
    for pair in (0, 1):
        assert_same(si.host_lanes(lp[16 * pair : 16 * pair + 2 * h]), fast(lp[16 * pair : 16 * pair + 2 * h]))


class FakePerDevice:
    """Records what ``QsaShard._feed_devices`` does: ``upload`` creates a device tensor, ``feed`` refreshes one in place."""

    def __init__(self):
        self.uploads, self.feeds = {}, []

    def hosts(self, tensors, dtype, layout):
        return list(tensors)

    def upload(self, tensors, dtype, layout, memory_config):
        key = f"dev{len(self.uploads)}"
        self.uploads[key] = list(tensors)
        return key

    def feed(self, hosts, dev):
        self.feeds.append((dev, hosts))


def test_qsa_shard_first_feed_creates_all_tables_then_only_the_used_ones():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

    cos, sin = tables(CTX)
    users, live, rpu = 8, 4, 2
    shard = L.QsaShard.__new__(L.QsaShard)
    shard.live, shard.rpu, shard.row0, shard.lanes, shard.perm_in = live, rpu, 0, users * rpu, "perm"
    shard.block = users * rpu  # pair stride of the full tile (D-69: ``QsaShard.block``)
    shard.shape = shape(users, CTX)
    shard.chain = chain(inp={})
    pd, pairs = FakePerDevice(), [0, 0, 1, 1]
    B, h = 8, 4
    si = qs.StepInputs(shard.shape, 0, cos, sin, live, rpu)

    pos = np.array([5, 9, 100, 2047, 3, 4000, 7, 8])
    shard.set_lane_pos(lane_positions(pos, B, h), cos, sin, pd, pairs)
    assert (
        len(pd.uploads) == 21 and len(shard.chain.inp) == 21 and not pd.feeds
    )  # the reference feed: every tensor is created
    created = dict(shard.chain.inp)

    pos = pos + np.array([1, 2, 1, 1, 2, 2, 1, 2])
    lp = lane_positions(pos, B, h)
    shard.set_lane_pos(lp, cos, sin, pd, pairs)
    names = [next(k for k, v in created.items() if v == dev) for dev, _ in pd.feeds]
    assert set(names) == set(used_inputs(shard.chain)) and len(names) == 8  # 13 inert tables are not re-fed
    assert shard.chain.inp == created  # no tensor was re-created
    for (dev, per_device), name in zip(pd.feeds, names):
        for d, pair in enumerate(pairs):
            ref = si.host_lanes(lp[16 * pair : 16 * pair + 2 * live])[name]
            assert torch.equal(host_view((per_device[d], ref[1], ref[2])), host_view(ref)), (name, d)


class FakeChain(SimpleNamespace):
    def set_inputs(self, host):
        self.fed.append(host)


@pytest.mark.parametrize("full", [False, True])
def test_qsa_shard_single_chip_feed_matches_reference(full, monkeypatch):
    """One chip (``pd`` None): the first feed is the full reference set, later feeds only the used tables (all 21 with ``QWEN4_FEED_FULL=1``); values equal ``host_lanes``."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

    monkeypatch.setenv("QWEN4_FEED_FULL", "1") if full else monkeypatch.delenv("QWEN4_FEED_FULL", raising=False)
    cos, sin = tables(CTX)
    users, live, rpu = 8, 4, 2
    shard = L.QsaShard.__new__(L.QsaShard)
    shard.live, shard.rpu, shard.row0, shard.lanes, shard.perm_in, shard.global_row0 = (
        live,
        rpu,
        16,
        users * rpu,
        None,
        16,
    )
    shard.block = users * rpu  # pair stride of the full tile (D-69: ``QsaShard.block``)
    shard.shape = shape(users, CTX)
    shard.chain = FakeChain(**vars(chain(inp={}, fed=[])))
    si = qs.StepInputs(shard.shape, 16, cos, sin, live, rpu)
    rng = np.random.default_rng(5)
    for rnd in range(4):
        lp = rng.integers(0, CTX - 1, size=32).tolist()
        shard.set_lane_pos(lp, cos, sin)
        fed = shard.chain.fed[-1]
        want = 21 if rnd == 0 or full else 8
        assert len(fed) == want
        assert_same(si.host_lanes(lp[16 : 16 + live * rpu]), fed)


# ---- stage C / K4: the K-split virtual-row tables built straight from the templates (no 4x ``ksplit_host``) ---------------------------------------
KS_POSITIONS = POSITIONS + [6, 7, 8, 9, 31, 255, 256, 257, 511, 512, 1000, 2040, 2041, 2042, 2043]


def ks_case(live, rpu, k, row0, ctx):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp

    users = live  # LIVE_LANES / K-split: the pool is the live users
    cos, sin = tables(ctx)
    s = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, ctx, 2112)
    si = qs.StepInputs(s, row0, cos, sin, live, rpu)
    ks = ksp.KSplit(k, live * rpu)
    me = SimpleNamespace(ks=ks, row0=row0, s=s)
    return si, ks, me


@pytest.mark.parametrize("ctx", [8320, 4224])
@pytest.mark.parametrize("row0", [0, 16])
@pytest.mark.parametrize(
    "live,rpu,k",
    [
        (1, 2, 16),
        (1, 2, 32),
        (2, 2, 8),
        (2, 2, 16),
        (2, 2, 2),
        (4, 2, 8),
        (4, 2, 4),
        (8, 2, 4),
        (4, 1, 16),
        (8, 1, 8),
        (16, 1, 4),
        (3, 2, 8),
        (1, 1, 2),
    ],
)
def test_ksplit_tables_bit_exact(ctx, row0, live, rpu, k):
    """``LaneTables(..., ks=)`` == ``QsaChipStock.ksplit_host(StepInputs.host_lanes(...))`` bit for bit (``keep_bits`` / ``fill`` of the virtual rows incl. the F-1 dummy keys of the empty
    splits), every other table unchanged; positions at the block / top-k budget edges and random ones, per-lane (rpu 2: row 1 = row 0 + 1).
    """
    if row0 + live * rpu > 32:
        pytest.skip("lanes outside the tile")
    si, ks, me = ks_case(live, rpu, k, row0, ctx)
    fast = LaneTables(si, used_inputs(chain(seg_mask=True, mask_out=False)), ks=ks)
    rng = np.random.default_rng(live * 1000 + rpu * 100 + k)
    valid = [p for p in KS_POSITIONS if p < ctx - 2]
    for trial in range(30):
        base = (
            rng.choice(valid, size=live).tolist() if trial % 3 else rng.integers(0, ctx - 2, size=live).tolist()
        )  # per USER position, row r of the user at + r
        lp = [int(base[i // rpu]) + i % rpu for i in range(live * rpu)]
        host = si.host_lanes(lp)
        ref = qs.QsaChipStock.ksplit_host(me, host)
        got = fast(lp)
        assert getattr(got, "ks_ready", False) and set(got) <= set(ref)
        assert qs.QsaChipStock.ksplit_host(me, got) is got  # passed through, not converted twice
        for name in ("keep_bits", "fill"):
            assert tuple(got[name][0].shape) == (1, 1, ks.rows, ks.cols), name
        assert_same(ref, got)


def test_ksplit_tables_reject_geometries_they_do_not_cover():
    si, ks, me = ks_case(4, 2, 8, 0, 8320)
    with pytest.raises(ValueError, match="K-split tables need"):  # allow-pytest.raises: run with --noconftest
        LaneTables(si, SUPPORTED, ks=ks.__class__(8, 2))  # pool lanes != live lanes
    s = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, 4, 8320)  # pad_to 0: selection width 2080
    cos, sin = tables(8320)
    with pytest.raises(ValueError, match="K-split tables need"):  # allow-pytest.raises: run with --noconftest
        LaneTables(qs.StepInputs(s, 0, cos, sin, 4, 2), SUPPORTED, ks=ks)


def test_qsa_shard_ksplit_feed_builds_the_virtual_tables_once_per_pair():
    """1x4 mesh feed of a K-split chain: after the first (reference) feed only the used tables are re-fed, the virtual-row tables come from the templates (no ``ksplit_host`` conversion runs),
    and the first feed converts each distinct pair dict ONCE (not once per device)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

    live, rpu, users, ctx = 2, 2, 2, 8320  # LIVE_LANES pool: 2 users x 2 rows = 4 lanes per pair
    cos, sin = tables(ctx)
    si_shape = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, ctx, 2112)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp

    ks = ksp.KSplit(8, users * rpu)
    calls = []
    me = SimpleNamespace(ks=ks, row0=0, s=si_shape)

    def counted(h):
        out = qs.QsaChipStock.ksplit_host(me, h)
        if out is not h:  # a real conversion (a ``Ready`` dict passes through)
            calls.append(id(h))
        return out

    shard = L.QsaShard.__new__(L.QsaShard)
    shard.live, shard.rpu, shard.row0, shard.lanes, shard.perm_in = live, rpu, 0, users * rpu, "perm"
    shard.block = 4
    shard.shape = si_shape
    shard.chain = chain(inp={}, ks=ks, ksplit_host=counted)
    pd, pairs = FakePerDevice(), [0, 0, 1, 1]
    si = qs.StepInputs(si_shape, 0, cos, sin, live, rpu)
    pos = np.array([5, 2100, 100, 2047])
    lp = [int(pos[i // 2]) + i % 2 for i in range(4)] + [0] * 4  # block 4 per pair (pair 1 at rows 4..7)
    full = lambda pos: [
        int(pos[(i % 4) // 2 + 2 * (i // 4)]) + (i % 4) % 2 if i < 8 else 0 for i in range(32)
    ]  # noqa: E731
    shard.set_lane_pos(full(pos), cos, sin, pd, pairs)
    assert len(calls) == 2 and len(set(calls)) == 2  # the first feed: once per distinct pair dict
    calls.clear()
    pos2 = pos + np.array([1, 2, 1, 2])
    shard.set_lane_pos(full(pos2), cos, sin, pd, pairs)
    assert calls == []  # later feeds: the virtual tables are built directly
    names = {next(k for k, v in shard.chain.inp.items() if v == dev) for dev, _ in pd.feeds}
    assert names == set(used_inputs(shard.chain)) and {"keep_bits", "fill"} <= names
    for (dev, per_device), name in zip(
        pd.feeds, [next(k for k, v in shard.chain.inp.items() if v == d) for d, _ in pd.feeds]
    ):
        for d, pair in enumerate(pairs):
            lpp = full(pos2)[4 * pair : 4 * pair + 4]
            ref = qs.QsaChipStock.ksplit_host(me, si.host_lanes(lpp))[name]
            assert torch.equal(host_view((per_device[d], ref[1], ref[2])), host_view(ref)), (name, d)
