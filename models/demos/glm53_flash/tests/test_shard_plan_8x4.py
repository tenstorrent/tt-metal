# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only (torch, no ttnn, no device) checks of the sequence-sharded DSA plan on the 8x4 Galaxy mesh
(doc/perf/shard_8x4_design.md; tt/shard_plan.py Geometry(8, 4)): the geometry, the stream / link / packet-header
plan of every chip, the two reduce-scatter rounds emulated against a direct 32-way combine, the global top-512 merge
over 32 candidate lists against the serial reference. The 2x4 plan is regression-checked the same way.

    pytest models/demos/glm53_flash/tests/test_shard_plan_8x4.py -q    (never beside a running mesh job: imports torch only)
"""

from __future__ import annotations

import contextlib
import os
import random
import re
import sys

import pytest
import torch
from loguru import logger

from models.autoports.zai_org_glm_5_3_flash.tt import reader_place as RP
from models.autoports.zai_org_glm_5_3_flash.tt import shard_plan as SP

D = 512


def _direct_parts(gen, n: int, keys_per_chip: int = 48):
    """per chip random local keys / values; parts_fn(rank, q_tile) = the chip's partial softmax stats over its keys for
    the 32 heads of q_tile; plus the exact attention over EVERY chip's keys per head (the reference)"""
    K = {r: torch.randn(keys_per_chip, D, generator=gen) / D**0.5 for r in range(n)}
    V = {r: torch.randn(keys_per_chip, D, generator=gen) for r in range(n)}

    def parts(r, qt):  # qt [32, D] -> (m [32], l [32], O [32, D]) over chip r's keys
        s = qt @ K[r].T  # [32, keys]
        m = s.max(dim=1).values
        e = torch.exp(s - m[:, None])
        return m, e.sum(dim=1), e @ V[r]

    def exact(q):  # q [64, D] -> o [64, D] over all chips' keys
        Kall = torch.cat([K[r] for r in range(n)])
        Vall = torch.cat([V[r] for r in range(n)])
        return torch.softmax(q @ Kall.T, dim=1) @ Vall

    return parts, exact


@pytest.mark.parametrize("R,C", [(2, 4), (8, 4)])
def test_geometry(R, C):
    g = SP.Geometry(R, C)
    n = R * C
    assert g.n == n and g.P * g.L == n and g.hpc * n == 64
    assert g.piece_rows * (n // 2) == 32
    assert sorted(g.tile_ranks(0) + g.tile_ranks(1)) == list(range(n))
    for r in range(n):
        assert g.rank(*g.coord(r)) == r
        assert r in g.tile_ranks(g.tile(r))
        assert g.piece(r) == g.tile_ranks(g.tile(r)).index(r)
        assert g.pass_tile(r, 1) == g.tile(r) and g.pass_tile(r, 0) == 1 - g.tile(r)
        assert len(g.column_peers(r)) == g.P - 1 and all(g.line_pos(s) == g.line_pos(r) for s in g.column_peers(r))
        assert len(g.line_peers(r)) == g.L - 1
    assert len({g.ag_blk(r) for r in range(n)}) == n  # distinct y_ag blocks
    if R == 8:
        assert g.P == 8 and g.rs1_rows == 8 and g.rs2_rows == 2 and g.piece_rows == 2
        assert g.tile(0) == 0 and g.tile(15) == 0 and g.tile(16) == 1 and g.tile(31) == 1
        # the final owner of heads [2 r, 2 r + 2): round 1 slice [8 i, +8) of row i, round 2 sub-slice [2 j, +2)
        for r in range(n):
            i, j = g.pair_pos(r), g.line_pos(r)
            assert g.rs1_rows * i + g.rs2_rows * j == g.hpc * r


@pytest.mark.parametrize("R,C", [(2, 4), (8, 4)])
@pytest.mark.parametrize("t", [1, 4, 16])
def test_streams_and_audits(R, C, t):
    g = SP.Geometry(R, C)
    st = g.streams(t)
    if R == 2:
        with expect_error(AssertionError, "AG2 split: the 8x4 row all-gather"):
            g.streams(t, ag2s=True)
    assert set(st) == {"ag1", "ag2", "rs1", "rs2"}
    assert st["ag2"]["chunks"] == g.P * g.ag_chunks(t)
    assert st["rs1"]["kind"] == ("rs2" if g.P == 2 else "scatter")
    for r in range(R):
        for c in range(C):
            SP.audit_links(g.holders(r, c, t))
            SP.audit_headers(g.header_budget(r, c, t))
            for name in st:
                b = g.block(name, t, r, c)
                n_axis = g.axis_len(st[name]["axis"])
                assert b["up"] + b["dn"] == n_axis - 1
                if st[name]["kind"] == "scatter":
                    assert sorted(q for q, _, _, _ in b["dsts"]) == [q for q in range(n_axis) if q != b["p"]]
                    assert all(h == abs(q - b["p"]) for q, _, _, h in b["dsts"])
            if R == 8:  # rev 76 RS1 split: + rs1a on link 0 of the column axis, chained behind AG1 (never an AR lane's)
                hs = g.holders(r, c, t, rs1s=True)
                assert sorted(set(hs) - set(g.holders(r, c, t))) == sorted(
                    ("rs1a", 0, d, "chained", "ag1") for d in g.directions(r, c, g.pair_axis)
                )
                aud = SP.audit_links(hs)
                assert all(sorted(v) == ["ag1 gated", "ar_lane0 late", "rs1a chained"]
                           for k, v in aud.items() if k.startswith("0:a0")), aud  # fmt: skip
                hb = g.header_budget(r, c, t, rs1s=True)
                assert hb.pop(("rs1a", "brisc")) == hb[("rs1", "brisc")] and hb == g.header_budget(r, c, t)
                SP.audit_headers(g.header_budget(r, c, t, rs1s=True))
                # rev 83 AG2 split: AG2's lane 1 holds row link 1 (gated by AR lane 1, its release list), rs2 there
                # chained behind AG2's waiter instead of gated; nothing else moves (knob off: the plan above)
                d1 = g.directions(r, c, g.line_axis)
                for rs1s_ in (False, True):
                    hs0, hs2 = g.holders(r, c, t, rs1s=rs1s_), g.holders(r, c, t, rs1s=rs1s_, ag2s=True)
                    assert sorted(set(hs2) - set(hs0)) == sorted(
                        [("ag2", 1, d, "gated", "ar_lane1") for d in d1] + [("rs2", 1, d, "chained", "ag2") for d in d1]
                    )
                    assert sorted(set(hs0) - set(hs2)) == sorted(("rs2", 1, d, "gated", "ar_lane1") for d in d1)
                    aud = SP.audit_links(hs2)
                    assert all(sorted(v) == ["ag2 gated", "ar_lane1 late", "rs2 chained"]
                               for k, v in aud.items() if k.startswith("1:a1")), aud  # fmt: skip
                    assert all(
                        sorted(v) == ["ag2 gated", "ar_lane0 late"] for k, v in aud.items() if k.startswith("0:a1")
                    )
                    hb = g.header_budget(r, c, t, rs1s=rs1s_, ag2s=True)
                    assert hb.pop((SP.AG2S_NAME, "brisc")) == hb[("ag2", "brisc")] == 4 * len(d1)
                    assert hb == g.header_budget(r, c, t, rs1s=rs1s_)
                    SP.audit_headers(g.header_budget(r, c, t, rs1s=rs1s_, ag2s=True))
    if R == 8:
        assert g.release_lists(t, rs1s=True) == g.release_lists(t) == {0: ["ag1", "ag2"], 1: ["rs1", "rs2"]}
        # rev 83: AR lane 1 releases AG2's lane 1 instead of rs2; tt/tp_dsa_shard.py's late lists (ar_release over the
        # stream objects in kernel order, lane k on link_base + k, chained streams never) hold the same lanes
        assert g.release_lists(t, rs1s=True, ag2s=True) == {0: ["ag1", "ag2"], 1: ["rs1", SP.AG2S_NAME]}
        objs = [("ag1", 0, [(1, 2)], None), ("ag2", 0, [(2, 2), (9, 9)], None), ("rs1", 1, [(3, 2)], None),
                ("rs2", 1, [(4, 2)], "ag2"), ("rs1a", 0, [(5, 2)], "ag1")]  # fmt: skip
        rel = SP.ar_release(objs)
        assert rel == {0: [("ag1", (1, 2)), ("ag2", (2, 2))], 1: [(SP.AG2S_NAME, (9, 9)), ("rs1", (3, 2))]}, rel
        assert {h: sorted(n_ for n_, _ in v) for h, v in rel.items()} == {
            h: sorted(v) for h, v in g.release_lists(t, rs1s=True, ag2s=True).items()
        }
        # knob off: one lane each, rs2 gated
        off = [(n_, b_, x_[:1], None if n_ == "rs2" else r_) for n_, b_, x_, r_ in objs]
        assert {h: [n_ for n_, _ in v] for h, v in SP.ar_release(off).items()} == g.release_lists(t, rs1s=True)
        # rs2 still gated by AR lane 1 beside AG2's lane 1 = two gated connections on row link 1 (refused)
        late1 = [("ar_lane1", 1, "a1+", "late", None), ("ag2", 1, "a1+", "gated", "ar_lane1")]
        SP.audit_links(late1 + [("rs2", 1, "a1+", "chained", "ag2")])
        with expect_error(ValueError, "link \\(1, 'a1\\+'\\): more than one late / gated connection"):
            SP.audit_links(late1 + [("rs2", 1, "a1+", "gated", "ar_lane1")])
        if t == 16:  # rev 83: the split's gate counts (ag2_split_gates) under random interleavings of every RISC and
            # packet of a row (ag2_split_emulate): no two connections on a row link, y_ag complete at the consumers'
            # signal, no hang -- knob on and off; each one-short count (DONE, ARR), a missing AG1 consumer, lane 1 on
            # AR lane 0's release and the all-dense launch (refused) fail
            gt = SP.ag2_split_gates(8)
            assert (gt["arr"], gt["done"], gt["arr_words"], gt["lane_wait"]) == (4, 2, 6, 1), gt
            assert gt["late"] == {0: ["ag2"], 1: [SP.AG2S_NAME]} and gt["ag1_cons"] == ["ag2", SP.AG2S_NAME]
            assert SP.ag2_split_gates(8, split=False)["arr"] == 8 and SP.ag2_split_gates(8, split=False)["done"] == 1
            for split in (True, False):
                for s_ in range(150):
                    res = SP.ag2_split_emulate(s_, split=split)
                    assert not res["violations"] and not res["hang"], (split, s_, res)
            hit = {m: next((s_ for s_ in range(600) if SP.ag2_split_emulate(s_, mutate=m)["violations"]), None)
                   for m in ("done_minus1", "arr_minus1", "ag2a_ar0")}  # fmt: skip
            assert all(v is not None for v in hit.values()), hit
            assert any("rs2 opens while ['ag2a'] hold it" in v or "ar_lane1 opens while ['ag2a'] hold it" in v
                       for v in SP.ag2_split_emulate(hit["done_minus1"], mutate="done_minus1")["violations"])  # fmt: skip
            assert any(
                "chunks in flight" in v
                for v in SP.ag2_split_emulate(hit["arr_minus1"], mutate="arr_minus1")["violations"]
            )
            nc = SP.ag2_split_emulate(0, mutate="no_ag2a_cons")
            assert nc["hang"] and not nc["violations"], nc
            assert any("opens while ['ag2a'] hold it" in v for s_ in range(40)
                       for v in SP.ag2_split_emulate(s_, dense=True)["violations"])  # fmt: skip
            # rev 84 GLM53_DSA_SHARD_AG1_OWNERPACK: AG1's gate (ag1_ownerpack_gates = ag_producers: no count changes)
            # under random interleavings of every producer's key / q writes, +1s and the lane's staging
            # (ag1_ownerpack_emulate), t 8 and 16 on 8 lanes (the engaged builds): every staged q / key page complete,
            # no hang; the gate one short, an owner's +1 before its key write landed and the last core without its
            # zero tail each stage words of an earlier launch, one more never opens
            for tt_, ln_ in SP.AG1P_SHAPES:
                g1 = SP.ag1_ownerpack_gates(tt_, 64, ln_)
                assert (g1["wait"], g1["per_token"], g1["key_writers"], g1["tail_core"]) == (9 * tt_ + 1, 9, 8, 7), g1
                assert g1["wait"] == SP.ag_producers(tt_, 64, ln_)
                for s_ in range(60):
                    res = SP.ag1_ownerpack_emulate(s_, tt_, lanes=ln_)
                    assert not res["violations"] and not res["hang"], (tt_, s_, res)
            hit = {m: next((s_ for s_ in range(600) if SP.ag1_ownerpack_emulate(s_, mutate=m)["violations"]), None)
                   for m in ("minus1", "no_barrier", "no_tail")}  # fmt: skip
            assert all(v is not None for v in hit.values()), hit
            assert all("words of an earlier launch" in SP.ag1_ownerpack_emulate(v, mutate=m)["violations"][0]
                       for m, v in hit.items())  # fmt: skip
            pl = SP.ag1_ownerpack_emulate(0, mutate="plus1")
            assert pl["hang"] and pl["gate"] == pl["wait"] + 1, pl
            # rev 85 GLM53_MLA_DSA_NOBATON (ix_dm1.cpp MLA_DSA_ONE_SLOT_NOBATON): the verify's index lanes without the
            # baton under random interleavings over two back-to-back launches (ix_nobaton_emulate; idle slots and
            # inactive rows) -- the lone 1 x 3 (4 rows, 4 lanes), the 4 x 3 (4 slots of 4 rows) and the 8 x 1 (8 slots
            # of 2 rows) on 8 lanes, one 16-row slot: every pool's last row sees the baton's ring, the final ring rows
            # and pooled keys are the baton's, no owner reads a closed pool before its key landed, the semaphores are
            # back at 0 at each launch boundary; no overlay, the 4-row write-back, every row writing the pooled key, no
            # wait, the increment before the key landed and no take-back each fail
            nb_shapes = ((4, 0, 4), (16, 4, 8), (16, 2, 8), (16, 0, 8))
            for rows_, gr_, ln_ in nb_shapes:
                for s_ in range(100):
                    res = SP.ix_nobaton_emulate(s_, rows_, gr_, ln_)
                    assert not res["violations"], (rows_, gr_, ln_, s_, res)
            for m in ("no_overlay", "full_writeback", "every_row_writes_pool", "no_wait", "inc_before_land",
                      "no_takeback"):  # fmt: skip
                assert all(any(SP.ix_nobaton_emulate(s_, rows_, gr_, ln_, mutate=m)["violations"] for s_ in range(60))
                           for rows_, gr_, ln_ in nb_shapes[:3]), m  # fmt: skip
        # the chain rules: a chained holder follows the gated one of its key, one releaser each, no stray / loop
        late = [("ar_lane0", 0, "a0+", "late", None), ("ag1", 0, "a0+", "gated", "ar_lane0")]
        SP.audit_links(late + [("rs1a", 0, "a0+", "chained", "ag1"), ("x", 0, "a0+", "chained", "rs1a")])
        for bad in ([("rs1a", 0, "a0+", "chained", "ag1"), ("x", 0, "a0+", "chained", "ag1")],
                    [("rs1a", 0, "a0+", "chained", "ag2")],
                    [("rs1a", 0, "a0+", "chained", "x"), ("x", 0, "a0+", "chained", "rs1a")]):  # fmt: skip
            with expect_error(ValueError, "link \\(0, 'a0\\+'\\): (chained streams need|the chained streams do not)"):
                SP.audit_links(late + bad)
        with expect_error(ValueError, "chained streams need the gated holder"):
            SP.audit_links(late[:1] + [("rs1a", 0, "a0+", "chained", "ar_lane0")])


@pytest.mark.parametrize("R,C", [(2, 4), (8, 4)])
def test_exchange_matches_direct(R, C):
    gen = torch.Generator().manual_seed(1234 + R)
    g = SP.Geometry(R, C)
    parts, exact = _direct_parts(gen, g.n)
    q = torch.randn(64, D, generator=gen)
    out = SP.emulate_exchange(g, q, parts)
    ref = exact(q)
    for r in range(g.n):
        want = ref[g.hpc * r : g.hpc * (r + 1)]
        assert out[r].shape == want.shape, (r, out[r].shape)
        torch.testing.assert_close(out[r], want, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("C,lanes", [(8, 1), (32, 1), (32, 2)])
def test_lane_merge_32_lists(C, lanes):
    """the helpers' merge over the chips' sorted local top-512 lists == the serial merge; the kernels' local select
    (shard_plan.local_select over each chip's lane chunk cores) gives those lists bitwise in 4-bit digits and in R8's
    8-bit digits (GLM53_DSA_SHARD_R8), and the merge in 8-bit digits the same T_g / quotas"""
    gen = torch.Generator().manual_seed(7)
    n_pools = 32 * C * 6  # ~6 pool pages per chip
    keys = torch.randint(1, 1 << 31, (n_pools,), generator=gen, dtype=torch.int64)
    res = SP.emulate_lane_merge(keys, C, chunks=64, lanes=lanes, k=512)
    ref = SP.serial_merge(res["lists"], 0, k=512)
    assert res["T_g"] == ref["T_g"], (res["T_g"], ref["T_g"])
    assert res["core_quota"][0] == ref["core_quota"]
    for bits in (4, 8):
        got = SP.emulate_lane_merge(keys, C, chunks=64, lanes=lanes, k=512, digit_bits=bits)
        assert got == res, (C, lanes, bits)
    assert SP.lanes_reasons(16, 2, 64, 4, 1, nchips=C) == []
    assert SP.lanes_reasons(32, 4, 64, 4, 1, nchips=32) == ["32 merge helpers among 16 lane chunk cores"]


@pytest.mark.parametrize("lanes", [1, 4, 8])
def test_local_all_matches_the_rounds(lanes):
    """rev 72 GLM53_DSA_SHARD_LOCAL_ALL: on a chip lane with <= 512 closed local pools the skip (local_select_all: no
    rounds, no tie message, every key kept, the analytic offsets of dsa_shard.hpp local_all_offset) gives the radix
    select's kept pairs, records, record offsets and header count bitwise, in 4-bit and R8 digits, for random keys and
    for heavy ties (key 0 included); and the global merge over 32 chips around the 64 K boundary (some chips over 512
    local pools: the rounds, the others the skip) is the all-rounds merge"""
    gen = torch.Generator().manual_seed(72 + lanes)
    rnd = random.Random(72 + lanes)
    cl = 64 // lanes
    sizes = list(range(0, 40)) + list(range(480, 513)) + rnd.sample(range(40, 480), 24)
    for n in sizes:
        lq = torch.arange(n)
        for heavy in (False, True):
            hi = 4 if heavy else 1 << 32
            keys = torch.randint(0, hi, (n,), generator=gen, dtype=torch.int64)
            core_keys = SP.lane_core_keys(keys, lq, 64, lanes)
            assert [len(v) for v in core_keys] == [SP.local_all_pools(n, c, cl) for c in range(cl)], (n, lanes)
            got = SP.local_select_all(core_keys, 512)
            assert got["offsets"] == [SP.local_all_offset(n, c, cl) for c in range(cl)]
            assert got["messages"] == 0 and got["n_rec"] == n
            # rev 84 GLM53_DSA_SHARD_AG1_OWNERPACK: the owners' key-page writes (kept keys at the record offsets, the
            # lane's last chunk core through 512 with zeros) in a random core order over a stale page = the page
            # FS_KEYPACK packs from the x_ag chunk (stale words past the records), for the skip and both rounds
            kpg = slice(SP.AG32_QPAGES * SP.WORDS, SP.AGK_PPC * SP.WORDS)
            ref = SP.keypack_chunk(SP.x_ag_chunk(got["records"], n_rec=got["n_rec"], stale=_stale(rnd)))[kpg]
            stale_k = [rnd.randrange(1, 1 << 32) for _ in range(SP.WORDS)]
            kept = [[kk for kk, _ in got["kept"][c]] for c in range(cl)]
            assert SP.ag1_ownerpack_page(kept, got["offsets"], stale_k, rnd.sample(range(cl), cl)) == ref, (n, lanes)
            for m in (("no_tail", "tail_short") if n < 512 else ()) + (("off_plus1",) if n else ()):
                assert SP.ag1_ownerpack_page(kept, got["offsets"], stale_k, mutate=m) != ref, (n, lanes, m)
            for bits in (4, 8):
                want = SP.local_select(core_keys, 512, bits)
                assert got["kept"] == want["kept"] and got["records"] == want["records"], (n, lanes, bits, heavy)
                assert got["n_rec"] == want["n_rec"] and got["offsets"] == [o for _, o in want["qpair"]], (n, bits)
                assert SP.x_ag_chunk(got["records"], n_rec=got["n_rec"]) == SP.x_ag_chunk(
                    want["records"], n_rec=want["n_rec"]
                )
                kw = [[kk for kk, _ in want["kept"][c]] for c in range(cl)]
                assert SP.ag1_ownerpack_page(kw, [o for _, o in want["qpair"]], stale_k,
                                             rnd.sample(range(cl), cl)) == ref, (n, lanes, bits)  # fmt: skip
    with expect_error(ValueError, "513 keys > k = 512"):
        SP.local_select_all([[1] * 513], 512)
    # the boundary: p = 65535 -> every chip at 512 (the skip everywhere); 66000 -> chips 0..3 over 512 (the rounds)
    assert {SP.n_closed_local(65535, r, 32) for r in range(32)} == {512}
    over = [r for r in range(32) if SP.n_closed_local(66000, r, 32) > 512]
    assert over == [0, 1, 2, 3], over
    for p in (65535, 66000):
        n_pools = (p + 1) // 4
        keys = torch.randint(1, 1 << 31, (n_pools,), generator=gen, dtype=torch.int64)
        g = torch.arange(n_pools)
        owner = (g // SP.POOL_PAGE) % 32
        rounds, mixed = [], []
        for r in range(32):
            mine = torch.nonzero(owner == r).reshape(-1)
            lq = (mine // SP.POOL_PAGE // 32) * SP.POOL_PAGE + mine % SP.POOL_PAGE
            ck = SP.lane_core_keys(keys[mine], lq, 64, lanes)
            sel = SP.local_select(ck, 512, 8)["records"]
            rounds.append(sel)
            n = SP.n_closed_local(p, r, 32)
            mixed.append(SP.local_select_all(ck, 512)["records"] if n <= 512 else sel)
            assert len(mixed[-1]) == SP.agk_count(p, r, 32)
        assert mixed == rounds
        for rank in (0, 5, 31):
            assert SP.helper_merge(mixed, rank, 512, digit_bits=8, kph=4) == SP.helper_merge(
                rounds, rank, 512, digit_bits=8, kph=4
            )


def test_local_all_knobs(monkeypatch):
    """GLM53_DSA_SHARD_LOCAL_ALL / GLM53_DSA_SHARD_ROUND_MARKS: default off, the 8x4 only, 0 / 1 only; ROUND_MARKS needs
    R8; the kernels and mk_mla.py carry the same define names (a renamed define would silently build knob-off)"""
    for k in ("GLM53_DSA_SHARD_LOCAL_ALL", "GLM53_DSA_SHARD_ROUND_MARKS"):
        monkeypatch.delenv(k, raising=False)
    assert not SP.shard_local_all(8) and not SP.shard_round_marks(8)
    monkeypatch.setenv("GLM53_DSA_SHARD_LOCAL_ALL", "1")
    assert SP.shard_local_all(8) and not SP.shard_local_all(2)
    monkeypatch.setenv("GLM53_DSA_SHARD_ROUND_MARKS", "1")
    assert SP.shard_round_marks(8, r8=True) and not SP.shard_round_marks(2, r8=False)
    with expect_error(ValueError, "needs GLM53_DSA_SHARD_R8=1"):
        SP.shard_round_marks(8, r8=False)
    monkeypatch.setenv("GLM53_DSA_SHARD_LOCAL_ALL", "yes")
    with expect_error(ValueError, "GLM53_DSA_SHARD_LOCAL_ALL=yes: 0 or 1"):
        SP.shard_local_all(8)
    import os

    kd = os.path.join(SP.KDIR, "mla")
    for f, names in (
        ("ix_dm0.cpp", ("MLA_DSA_SHARD_LOCAL_ALL", "MLA_DSA_ROUND_MARKS")),
        ("att_dsa_shard_dm1.cpp", ("MLA_DSA_SHARD_LOCAL_ALL",)),
        ("dsa_shard.hpp", ("MLA_DSA_SHARD_LOCAL_ALL", "MLA_DSA_ROUND_MARKS", "local_all_offset")),
    ):
        with open(os.path.join(kd, f)) as fh:
            src = fh.read()
        assert all(nm in src for nm in names), (f, names)
    with open(os.path.join(os.path.dirname(SP.KDIR), "mk_mla.py")) as fh:
        src = fh.read()
    assert '("MLA_DSA_SHARD_LOCAL_ALL", "1")' in src and '("MLA_DSA_ROUND_MARKS", "1")' in src


def test_decode_probe_round_marks():
    """rev 72 ROUND_MARKS: ix_dm0's row with 16 marks (start, i1_in, y_in, 4 R8 rounds + the tie x (histograms in,
    broadcast), local_coord, ag_landed, merge_done) decodes to the 6 IX0 marks + the rounds and their spans; 6 marks
    (the knob off, or the lane's first token took LOCAL_ALL) decode as before"""
    p = torch.zeros(SP.PROBE_LANE_ROW["rs2"] + 1, 16, dtype=torch.int64)
    nc = [1000 + 1350 * k for k in range(9)]  # the root's 9 attention marks: att_start = 1000 cycles
    p[SP.PROBE_ROOT_NC, : len(nc)] = torch.tensor(nc)
    ix = [100 + 135 * k for k in range(16)]
    p[SP.PROBE_IX0, :16] = torch.tensor(ix)
    out = SP.decode_probe(p, line=4)
    us = lambda v: round((v - 1000) / 1350.0, 2)  # noqa: E731
    assert list(out["ix0"].values()) == [us(v) for v in ix[:3] + ix[13:]]
    assert [(x["hist_in"], x["out"]) for x in out["rounds"]] == [
        (us(ix[3 + 2 * r]), us(ix[4 + 2 * r])) for r in range(5)
    ]
    sp = out["span"]
    assert sp["r0_owners"] == round(us(ix[3]) - us(ix[2]), 2) and sp["tie_coord"] == round(us(ix[12]) - us(ix[11]), 2)
    assert sp["records"] == round(us(ix[13]) - us(ix[12]), 2)
    p[SP.PROBE_IX0] = 0
    p[SP.PROBE_IX0, :6] = torch.tensor(ix[:6])
    out = SP.decode_probe(p, line=4)
    assert "rounds" not in out and list(out["ix0"].values()) == [us(v) for v in ix[:6]]
    # the RS1 split's link-0 lane (rs1a, row 240) and the latent core's NCRISC (row 131: start, cache written, QL in,
    # q sent); a tensor without row 240 decodes without rs1a
    assert SP.PROBE_LANE_ROW[SP.RS1S_NAME] == 240 and len(set(SP.PROBE_LANE_ROW.values())) == 5
    assert "lat1" not in out and SP.RS1S_NAME not in out["lanes"]
    p = torch.cat([p, torch.zeros(SP.PROBE_LANE_ROW[SP.RS1S_NAME] + 1 - p.shape[0], 16, dtype=torch.int64)])
    lane = [2000 + 270 * k for k in range(5)]
    p[SP.PROBE_LANE_ROW[SP.RS1S_NAME], :5] = torch.tensor(lane)
    p[SP.PROBE_LANE_ROW["ag1"], :5] = torch.tensor([200 + 270 * k for k in range(5)])
    lat = [50, 400, 410, 700]
    p[SP.PROBE_LAT1, :4] = torch.tensor(lat)
    out = SP.decode_probe(p, line=4)
    assert list(out["lanes"][SP.RS1S_NAME].values()) == [us(v) for v in lane]
    assert out["lat1"] == {k: us(v) for k, v in zip(SP.LAT1_MARKS, lat)}
    sp = out["span"]
    assert sp["lat_q_copy"] == round(out["lat1"]["q_sent"] - out["lat1"]["ql_in"], 2)
    assert sp["lat_q_sent_to_ag1_open"] == round(us(200 + 270) - out["lat1"]["q_sent"], 2)
    assert sp["rs1a_send"] == round(us(lane[2]) - us(lane[1]), 2)
    with open(os.path.join(os.path.dirname(SP.KDIR), "mk_mla.py")) as fh:  # (mk_mla imports ttnn: read its text)
        mk = fh.read()
    rows = int(re.search(r"^PROBE_ROWS = (\d+)", mk, re.M).group(1))
    assert SP.PROBE_LANE_ROW[SP.RS1S_NAME] < rows <= 256  # inside the MkMla probe tensor and its layer block
    # rev 83: AG2's link-1 lane (ag2a) on row 241 -- past the knob-off tensor (its decode: no ag2a), inside the knob-on
    # one (mk_mla.py probe_rows: PROBE_ROWS_AG2S) and the layer block; one row per lane (fabric_stream.py parts)
    rows2 = int(re.search(r"^PROBE_ROWS_AG2S = (\d+)", mk, re.M).group(1))
    assert SP.PROBE_AG2S_ROW == rows < rows2 <= 256 and SP.AG2S_NAME not in out["lanes"]
    assert SP.probe_lane_rows("ag2", 1) == (237,) and SP.probe_lane_rows("ag2", 2) == (237, SP.PROBE_AG2S_ROW)
    assert SP.probe_lane_rows(SP.RS1S_NAME, 1) == (240,)
    p = torch.cat([p, torch.zeros(rows2 - p.shape[0], 16, dtype=torch.int64)])
    lane2 = [2100 + 270 * k for k in range(5)]
    p[SP.PROBE_AG2S_ROW, :5] = torch.tensor(lane2)
    out = SP.decode_probe(p, line=4)
    assert list(out["lanes"][SP.AG2S_NAME].values()) == [us(v) for v in lane2]
    assert out["span"][f"{SP.AG2S_NAME}_send"] == round(us(lane2[2]) - us(lane2[1]), 2)
    with open(os.path.join(os.path.dirname(SP.KDIR), "fabric_stream.py")) as fh:
        fsp = fh.read()
    assert "pr = [[int(probe[0]), int(row)] for row in probe[1:]]" in fsp and "args + (pr[h] if pr else [])" in fsp


def test_8x4_byte_formats_round_trip():
    """The 8x4 compact formats mirrored from kernels/mla/dsa_shard.hpp: the 2-row q piece (lat_dm1.cpp's write ->
    ix_dm1.cpp's 16-piece assembly = the whole tile, one page of 16 x 128 B), the round-1 8-row and round-2 2-row slice
    ship -> land round trips (att_dsa_shard_dm1.cpp), the page / offset helpers and the slice chunk layouts. The
    speculative verify's kda_rec v2 value-column split (_kda_rec_v2_split_maps at spread 1 / 2: the page / CB-tile / DST
    maps and the o exchange's bytes; _kda_rec_v2_split_cores_and_cbs: its cores and exchange CBs)."""
    geo = SP.Geometry(8, 4)
    assert (geo.piece_rows, geo.rs1_rows, geo.rs2_rows) == (2, 8, 2)
    assert SP.piece_bytes(2) == 128 and SP.pieces_per_page(2) == 16  # "128 B x 16 tiles = ONE page"
    assert SP.piece_bytes(8) == 512 and SP.pieces_per_page(8) == 4
    assert SP.ag_pages(geo) == (SP.AG32_PPC, SP.AG32_QPAGES) == (6, 1)
    T = 4
    for d in range(16):
        assert SP.agx_q_page(geo, T, 1, 2, d) == ((1 * T + 2) * 6 + d // 16, (d % 16) * 128)
    assert SP.agx_q_page(geo, T, 0, 0, 16) == (1, 0)  # a 17th tile would start the next page
    assert SP.agx_cand_page(geo, T, 1, 2, 5000) == ((1 * T + 2) * 6 + 1 + 5000 // SP.TB, 5000 % SP.TB)
    assert SP.rs1_page(T, 3, 1) == (3 * T + 1) * SP.RS2_PPC and SP.rs2b_page(T, 3, 1) == (3 * T + 1) * SP.RS2B_PPC
    # the 2-row q pieces of 16 chips assemble the tile: chip j's rows 0..1 land at rows 2 j, 2 j + 1
    chips = [torch.arange(1024, dtype=torch.int32) + 10000 * j for j in range(16)]
    pieces = [SP.q_piece_rows(SP.tile_to_faces(c.reshape(32, 32)), 2) for c in chips]
    assert all(p.numel() == 64 for p in pieces)  # 128 B of bf16
    got = SP.faces_to_tile(SP.assemble_q_tile_rows(pieces, 2))
    want = torch.cat([chips[j].reshape(32, 32)[0:2] for j in range(16)])
    assert torch.equal(got, want)
    # the slice ship -> land round trips: 8-row (round 1) and 2-row (round 2) slices of a face-major tile
    for rows in (8, 2):
        src = torch.randn(32, 32)
        faces = SP.tile_to_faces(src)
        dst = torch.zeros(1024)
        for j in range(32 // rows):
            runs = SP.slice_runs_rows(faces, rows, j)
            assert runs[0].numel() == runs[1].numel() == SP.slice_run(rows, 1024)
            SP.land_slice_rows(dst, rows, j, runs)
        assert torch.equal(SP.faces_to_tile(dst), src)
    # the slice chunk layouts fit their pages: round 2 = 16 x 256 B + 2 x 256 B with fp32 O tiles (3 pages + pad)
    lay = SP.rs_layout(2, otb=4096)
    assert lay[-1][2] + 4096 * 2 // 32 == 16 * 256 + 2 * 256 <= SP.RS2B_PPC * SP.TB
    assert SP.rs2_layout(4096) == SP.rs_layout(8, 4096)
    # the kda_rec v2 value-column split of the speculative verify (GLM53_REC_SPLIT_VERIFY)
    for spread in (1, 2):
        _kda_rec_v2_split_maps(spread)
    _kda_rec_v2_split_cores_and_cbs()


# ------------------------------------------------------------------ rev 64: KPH chips per merge helper (the 8x4)
def _lists(gen, case: str, n: int = 32) -> list:
    """32 chips' candidate lists [(key, core)] in (core, local) order (at most 512 records each), per case"""
    out = []
    for q in range(n):
        if case == "random":
            m = 512
        elif case == "ties":
            m = int(torch.randint(300, 513, (1,), generator=gen))
        elif case == "few":  # fewer than 512 candidates in the union: done after round 0, T_g = 0
            m = 15
        elif case == "empty":  # every other chip without candidates
            m = 0 if q % 2 else 512
        elif case == "one_chip":
            m = 512
        elif case == "all_empty":
            m = 0
        elif case == "lengths":  # R8 fuzz: every list length 0 .. 512
            m = int(torch.randint(0, 513, (1,), generator=gen))
        elif case in ("dups", "adversarial"):
            m = int(torch.randint(0, 513, (1,), generator=gen)) if q % 3 else 512
        elif case == "boundary":  # 513 candidates in the union: round 0 is not done, T_g = the smallest but one
            m = 32 if q < 16 else (1 if q == 16 else 0)
        else:
            raise ValueError(case)
        cores = torch.sort(torch.randint(0, 32, (m,), generator=gen)).values
        if case == "ties":
            keys = torch.randint(1, 40, (m,), generator=gen)
        elif case == "lengths":  # the full key range (positive and negative scores)
            keys = torch.randint(1, 1 << 32, (m,), generator=gen, dtype=torch.int64)
        elif case == "dups":  # 7 values on the 8-bit digits' edges: every level ties
            vals = torch.tensor([1, 0xFF, 0x100, 0x7FFFFFFF, 0x80000000, 0x800000FF, 0xFFFFFFFF])
            keys = vals[torch.randint(0, len(vals), (m,), generator=gen)]
        elif case == "adversarial":  # one shared top 24 bits (the coarse / fine picks of rounds 0-2 see one bin), the
            # low byte random or 0x00 / 0xFF / 0x0F / 0xF0 (the nibble edges of round 3)
            low = torch.randint(0, 256, (m,), generator=gen)
            edge = torch.tensor([0x00, 0xFF, 0x0F, 0xF0])[torch.randint(0, 4, (m,), generator=gen)]
            low = torch.where(torch.randint(0, 2, (m,), generator=gen) == 1, low, edge)
            keys = 0xBF8A5C00 + low + (low == 0).to(torch.int64) * (q % 2)
        elif case == "one_chip":  # chip 7 holds every winner
            keys = (
                torch.randint(1 << 30, 1 << 31, (m,), generator=gen)
                if q == 7
                else torch.randint(1, 1 << 20, (m,), generator=gen)
            )
        else:
            keys = torch.randint(1, 1 << 31, (m,), generator=gen)
        out.append([(int(k), int(c)) for k, c in zip(keys.tolist(), cores.tolist())])
    return out


def _topk_records(cores: list, k: int) -> list:
    """the reference local select: the k largest keys of the cores' lists, ties in (core, local) order, as records
    [(key, core)] in (core, local) order"""
    allk = [(kk, c, i) for c, v in enumerate(cores) for i, kk in enumerate(v)]
    sel = allk if len(allk) <= k else sorted(allk, key=lambda x: -x[0])[:k]
    return [(kk, c) for kk, c, _ in sorted(sel, key=lambda x: (x[1], x[2]))]


@pytest.mark.parametrize(
    "case",
    ["random", "ties", "few", "empty", "one_chip", "all_empty", "lengths", "dups", "adversarial", "boundary", "full"],
)
def test_helper_merge_prefilter(case):
    """rev 74 GLM53_DSA_SHARD_PREFILTER (dsa_shard.hpp PREFILTER): the pre-filtered merge (the min over the chips of
    their 16th-largest list key as L, the keys >= L kept before the rounds, round 0's done check on the union's total)
    == the unfiltered merge and the serial merge -- T_g, k_rem, done, the per-chip quotas, every chip's per-core quotas
    -- at kph 1 / 2 / 4, 4- and 8-bit digits; one message more; on full lists (the >= 64 K regime) the survivors stay
    near 512 instead of 32 x 512. Rev 77 MFAST (dsa_shard.hpp): pf_kth_fast's register merge (pf_kth_regs) == pf_kth on
    every list, pf_keep in place over a helper's KPH key pages == the survivors list by list, and r8_hist_lean's rounds
    (direct coarse counts, the fine bins cleared after each round's pull) == r8_hist's counts from a zero fine area.
    Rev 81 MSPLIT (dsa_shard.hpp): the kernels' two-RISC flow on a KPH >= 2 helper (msplit_helper_pass: the bound pass
    records every block's max, the keep passes skip the blocks below L, the BRISC compacts from list KPH / 2's base, the
    forward move, the count words) == the one-RISC array, counts and bound for any stale block-maxima words; two
    mutations (a max recorded only for blocks the bound test keeps; no forward move) must change the result. The
    exactness proof is the device gates (CI pins, 16 identical rows, 1 M spec ids with the split engaged)"""
    gen = torch.Generator().manual_seed(74 + len(case))
    if case == "full":  # every chip a full local top-512 of a different random population (the long-context regime)
        lists = []
        for q in range(32):
            keys = torch.randint(1 << 28, 1 << 31, (512,), generator=gen)
            cores = torch.randint(0, 64, (512,), generator=gen)
            lists.append([(int(kk), int(cc)) for kk, cc in zip(keys.tolist(), cores.tolist())])
    else:
        lists = _lists(gen, case)
    for rank in (0, 5, 18, 31):
        ref = SP.serial_merge(lists, rank)
        for kph in (1, 2, 4):
            for bits in (4, 8):
                base = SP.helper_merge(lists, rank, kph=kph, digit_bits=bits)
                got = SP.helper_merge(lists, rank, kph=kph, digit_bits=bits, prefilter=True)
                assert (got["T_g"], got["core_quota"]) == (ref["T_g"], ref["core_quota"]), (case, rank, kph, bits)
                for key in ("T_g", "k_rem", "done", "helper_quota", "core_quota"):
                    assert got[key] == base[key], (case, rank, kph, bits, key)
                assert got["messages"] == base["messages"] + 1, (case, rank, kph, bits)
                assert got["survivors"] <= base["survivors"]
                if not got["done"]:
                    assert got["prefilter_l"] <= got["T_g"]
                    assert got["survivors"] >= 512
    if case == "full":
        got = SP.helper_merge(lists, 0, kph=4, digit_bits=8, prefilter=True)
        logger.info(f"PREFILTER full lists: L {got['prefilter_l']:#x} survivors {got['survivors']} of {32 * 512}")
        assert got["survivors"] < 4 * 512, got["survivors"]
    # rev 77 MFAST: the helpers' new loops on these lists (+ short / all-equal / duplicate-heavy edge lists)
    keys = [[kk for kk, _ in v] for v in lists]
    for v in keys + [list(range(16)), [7] * 40, [0] * 20, [5, 9] * 9 + [1], list(range(40, 0, -1)), [3] * 15]:
        assert SP.pf_kth_regs(v) == SP.pf_kth(v, 16), (case, v[:8])
    got = SP.helper_merge(lists, 0, kph=4, digit_bits=8, prefilter=True)
    pf_l = 0 if got["done"] else got["prefilter_l"]
    caught = {"bmax_after_test": 0, "no_move": 0}  # rev 81 MSPLIT mutations seen to change a helper's array
    for kph in (1, 2, 4):
        for h in range(32 // kph):
            own = keys[h * kph : (h + 1) * kph]
            arr = [0] * (kph * 512)  # the helper's key pages (AGK: list i at i x CAND_MAX, zero-filled)
            for i, v in enumerate(own):
                arr[i * 512 : i * 512 + len(v)] = v
            m, lens = 0, []
            for i, v in enumerate(own):  # in place, list by list (the write index never passes an unread key)
                m0, m = m, SP.pf_keep(arr, m, i * 512, len(v), pf_l)
                lens.append(m - m0)
            want = [[kk for kk in v if kk >= pf_l] for v in own]
            assert arr[:m] == [kk for w in want for kk in w] and lens == [len(w) for w in want], (case, kph, h)
            if kph >= 2:  # rev 81 MSPLIT: the kernels' two-RISC flow (msplit_helper_pass) == one RISC's array, counts
                # and bound, whatever the staging pages held (the block maxima area's stale words)
                for stale in (0, 0xFFFFFFFF, 0x5A5A5A5A):
                    got_ms = SP.msplit_helper_pass(own, pf_l, stale=stale)
                    assert (got_ms["keys"], got_ms["lens"]) == (arr[:m], lens), (case, kph, h, stale)
                    assert got_ms["kmin"] == min(SP.pf_kth(v, 16) for v in own), (case, kph, h)
                for mut in caught:  # the regressions the emulation must expose (asserted on the full lists below)
                    bad = SP.msplit_helper_pass(own, pf_l, stale=0, mutate=mut)
                    caught[mut] += (bad["keys"], bad["lens"]) != (arr[:m], lens)
            fine, prefix, src = [0] * 256, 0, arr[:m]  # r8_hist_lean + r8_unbin along T_g's digits
            for r in range(4):
                shift = 24 - 8 * r
                if r > 0:
                    # (this model clears what it counted, so it cannot catch a kernel compaction that skips a key: the
                    # CI pins and the 16-identical-rows gate on the device are the coverage for that)
                    assert fine == [0] * 256, (case, kph, h, r)  # the previous round's compaction cleared its bins
                else:
                    fine = [0] * 256
                coarse = [0] * 16
                for kk in src:
                    fine[(kk >> shift) & 255] += 1
                    coarse[((kk >> shift) & 255) >> 4] += 1
                ref = [sum(1 for kk in src if (kk >> shift) & 255 == d) for d in range(256)]
                assert fine == ref and coarse == [sum(ref[16 * b : 16 * b + 16]) for b in range(16)], (case, kph, h, r)
                mask = (0xFFFFFFFF << shift) & 0xFFFFFFFF
                prefix = got["T_g"] & mask
                for kk in src:
                    fine[(kk >> shift) & 255] = 0
                src = [kk for kk in src if kk & mask == prefix]

    if case == "full":  # every mutation changes some helper's array on full lists (the emulation can fail)
        assert all(caught.values()), caught
        # deterministic: list 0's first 16 keys lift its running bound above a later block's max (500) whose key still
        # survives L = 400 (L below this list's bound, as when another chip's list sets it)
        lists2 = [[1000 + k for k in range(16)] + [500, 1, 2, 3] + [5] * 12, list(range(600, 632))]
        want2 = [k for v in lists2 for k in v if k >= 400]
        assert SP.msplit_helper_pass(lists2, 400)["keys"] == want2
        for mut in caught:
            assert SP.msplit_helper_pass(lists2, 400, mutate=mut)["keys"] != want2, mut


@pytest.mark.parametrize(
    "case", ["random", "ties", "few", "empty", "one_chip", "all_empty", "lengths", "dups", "adversarial", "boundary"]
)
def test_helper_merge_kph(case):
    """the KPH merge (helper h holds chips h kph .. : one histogram over the union, in-place compaction per list,
    per-list tie counts) == the serial merge, and == kph 1 bitwise: the coordinator's round sums, T_g, the per-chip
    quotas, every chip's per-core quotas. GLM53_DSA_SHARD_R8 (8-bit digits: each round's coarse report + the pulled
    bucket) == the 4-bit merge bitwise at every kph -- its per-level sums are the 4-bit rounds' sums, 4 messages fewer;
    the local select (the 32 lists as one lane's 32 chunk cores, k 512 / 37) the same in 4 / 8-bit digits and == the
    sorted top-k"""
    gen = torch.Generator().manual_seed(64 + len(case))
    lists = _lists(gen, case)
    for rank in (0, 5, 7, 18, 31):
        ref = SP.serial_merge(lists, rank)
        base = SP.helper_merge(lists, rank, kph=1)
        for kph in (1, 2, 4):
            got = SP.helper_merge(lists, rank, kph=kph)
            assert (got["T_g"], got["core_quota"]) == (ref["T_g"], ref["core_quota"]), (case, rank, kph)
            for key in ("T_g", "k_rem", "done", "helper_quota", "core_quota", "messages", "hists"):
                assert got[key] == base[key], (case, rank, kph, key)
            r8 = SP.helper_merge(lists, rank, kph=kph, digit_bits=8)
            assert {k: v for k, v in r8.items() if k != "messages"} == {
                k: v for k, v in base.items() if k != "messages"
            }
            assert r8["messages"] == base["messages"] - (0 if base["done"] else 4), (case, rank, kph)
    cores = [[kk for kk, _ in lst] for lst in lists]
    for k in (512, 37):
        sel = {bits: SP.local_select(cores, k, bits) for bits in (4, 8)}
        assert {key: v for key, v in sel[4].items() if key != "messages"} == {
            key: v for key, v in sel[8].items() if key != "messages"
        }, (case, k)
        assert (sel[4]["messages"], sel[8]["messages"]) == (9, 5)
        assert sel[4]["records"] == _topk_records(cores, k) and sel[4]["n_rec"] == min(k, sum(map(len, cores)))
    if case in ("few", "all_empty"):
        assert base["done"] and base["T_g"] == 0
    if case == "ties":
        assert not base["done"] and sum(base["helper_quota"]) == base["k_rem"] > 0  # a real tie round
    if case == "one_chip":
        assert sum(base["helper_quota"][q] for q in range(32) if q != 7) == 0
    if case in ("dups", "adversarial", "boundary"):
        assert not base["done"] and base["k_rem"] > 0 and len(base["hists"]) == 8  # every round + a real tie round


@pytest.mark.parametrize("distinct", [True, False])
def test_lane_merge_kph_lanes(distinct):
    """one token at 1 / 2 / 4 / 8 token lanes with the auto KPH (1 / 1 / 2 / 4): the helpers' merge == the serial
    reference on every chip; with distinct keys the selected pool set is the global top-512 at every lane count"""
    gen = torch.Generator().manual_seed(11)
    n_pools = 32 * 32 * 24  # 24 pool pages per chip: 768 local pools (> 512) -> full local lists
    if distinct:
        keys = torch.randperm(n_pools, generator=gen).to(torch.int64) * 7919 + 13
    else:
        keys = torch.randint(1, 60, (n_pools,), generator=gen, dtype=torch.int64)
    sets = []
    for lanes in (1, 2, 4, 8):
        kph = SP.shard_kph(32, 64, lanes, 8, "auto")
        assert kph == {1: 1, 2: 1, 4: 2, 8: 4}[lanes]
        assert SP.lanes_reasons(min(32, 8 * lanes), lanes, 64, 4, 1, nchips=32, kph=kph) == []
        res = SP.emulate_lane_merge(keys, 32, chunks=64, lanes=lanes, k=512, kph=kph)
        base = SP.emulate_lane_merge(keys, 32, chunks=64, lanes=lanes, k=512, kph=1)
        assert (res["T_g"], res["helper_quota"], res["core_quota"]) == (
            base["T_g"],
            base["helper_quota"],
            base["core_quota"],
        )
        for r in range(32):
            ref = SP.serial_merge(res["lists"], r, k=512)
            assert res["T_g"] == ref["T_g"] and res["core_quota"][r] == ref["core_quota"], (lanes, r)
        r8 = SP.helper_merge(res["lists"], 0, k=512, kph=kph, digit_bits=8)  # GLM53_DSA_SHARD_R8
        assert (r8["T_g"], r8["helper_quota"], r8["core_quota"]) == (
            res["T_g"],
            res["helper_quota"],
            res["core_quota"][0],
        )
        if distinct:  # keys > T_g + the one key == T_g (quota 1): the selected keys = their pools
            sel = {kk for lst in res["lists"] for kk, _ in lst if kk >= res["T_g"]}
            assert len(sel) == 512
            sets.append(sel)
    if distinct:
        top = set(torch.topk(keys, 512).values.tolist())
        assert all(s_ == top for s_ in sets)


def test_kph_lane_rules():
    """8 lanes at t = 16 need KPH 4 (8 helpers in 8 chunk cores); the TL rule (<= 4 tokens per lane -> 4 slots);
    the AG producer count; the knob's values"""
    assert SP.lanes_reasons(16, 8, 64, 4, 1, nchips=32, kph=4) == []
    assert SP.lanes_reasons(16, 8, 64, 4, 1, nchips=32, kph=1) == ["32 merge helpers among 8 lane chunk cores"]
    assert SP.lanes_reasons(16, 4, 64, 4, 1, nchips=32, kph=2) == []
    assert SP.lanes_reasons(16, 8, 64, 4, 1, nchips=32, kph=2) == ["16 merge helpers among 8 lane chunk cores"]
    assert SP.lanes_reasons(32, 8, 64, 4, 1, nchips=32, kph=4) == []  # 4 tokens per lane
    assert SP.lanes_reasons(16, 8, 64, 4, 1, nchips=32, kph=3) == ["kph: a divisor of the 32 chips <= 16"]
    assert SP.shard_tl(32, 8, 4) == 4 and SP.shard_tl(16, 8, 4) == 4 and SP.shard_tl(8, 8, 4) == 4
    assert SP.shard_tl(32, 4, 2) == 8 and SP.shard_tl(16, 2, 1) == 8 and SP.shard_tl(8, 2, 1) == 8  # KPH 1: rev 60's
    assert SP.shard_tl(4, 4, 2) == SP.shard_tl(1, 1, 1) == 4
    assert SP.ag_producers(16, 64, 8) == 16 * (8 + 1) + 1 == 145
    assert SP.mailbox_slots(32, 8) == {lane: [0, 1, 2, 3] for lane in range(8)}
    assert [SP.shard_kph(32, 64, lanes, 8, "auto") for lanes in (1, 2, 4, 8, 16)] == [1, 1, 2, 4, 8]
    assert [SP.shard_kph(32, 64, 8, 8, k) for k in ("1", "2", "4", "16")] == [1, 2, 4, 16]
    assert SP.shard_kph_reserve(32, 8, "auto") == 16 and SP.shard_kph_reserve(32, 8, "4") == 4
    assert SP.shard_kph_reserve(32, 8, "1") == 1
    for bad in ("3", "32", "0"):
        with pytest.raises(ValueError):  # allow-pytest.raises: the unit leg runs --noconftest (no expect_error)
            SP.shard_kph(32, 64, 8, 8, bad)


def _tp_tiles(seq: int, n: int = 32) -> int:
    """a slot's local pooled-key tiles on every chip (tt/dsa_shard.py ShardMap.local_cap -> DsaIndexer.pool_rows)"""
    units = -(-seq // SP.UNIT)
    return -(-units // n) * SP.UNIT // 4 // 32


def test_owner_l1_kph():
    """the owners' CB_AKEY / CB_ASEL / mailbox (tt/shard_plan.py owner_l1: the bytes tt/mk_mla.py allocates) of the
    auto KPH / lanes builds vs today's (KPH 1, 2 lane cores: t = 1 one lane, t >= 2 two), per CB at every t <= 16; t = 32
    has no today build (16 tokens per lane > 8): its total stays under today's t = 16 total"""
    assert SP.HDR["MSTG_PAGES"] == 2 and SP.HDR["KPH"] == 1  # (the header's default)
    assert [SP.merge_scr_bytes(k) for k in (1, 2, 4)] == [14592, 8448, 12544]
    assert SP.merge_scr_bytes(4) + 64 <= SP.merge_scr_bytes(1) + 64  # region U never grows with KPH <= 4
    lanes_new = {1: 1, 2: 2, 4: 4, 8: 8, 16: 8, 32: 8}  # att_lanes with 8 lane cores (LANES_T4 = 4 at t <= 4)
    lanes_old = {1: 1, 2: 2, 4: 2, 8: 2, 16: 2}
    for seq in (32768, 131072, 1048576):
        tp = _tp_tiles(seq)
        old = {t: SP.owner_l1(tp, t, lanes_old[t]) for t in lanes_old}
        top = max(sum(d[k] for k in ("akey", "asel", "mbox")) for d in old.values())
        for t, lanes in lanes_new.items():
            kph = SP.shard_kph(32, 64, lanes, 8, "auto")
            new = SP.owner_l1(tp, t, lanes, kph)
            ref = old[min(t, 16)]
            total = sum(new[k] for k in ("akey", "asel", "mbox"))
            assert total <= top, (seq, t, new, top)
            if t == 32:  # (more CB_ASEL pages, a 4-slot mailbox: 26.2 vs 30.3 KB at 128 K, 44.7 vs 51.8 KB at 1 M)
                assert total <= sum(ref[k] for k in ("akey", "asel", "mbox")), (seq, new, ref)
                continue
            if (seq, t) == (1048576, 4):
                # the one growth: 4 lanes at t = 4 (LANES_T4) halve the lane's chunk cores -> 512 keys per core, the 4
                # kept blocks 2 KB -> 4 KB each (+2 KB CB_AKEY vs today's t = 4; under today's t = 8 / 16 builds)
                assert new["akey"] - ref["akey"] == 2048 and new["asel"] <= ref["asel"] and new["mbox"] == ref["mbox"]
                continue
            for k in ("akey", "asel", "mbox"):
                assert new[k] <= ref[k], (seq, t, k, new, ref)
            if t <= 2:
                assert new == ref  # KPH 1, the same lanes: the same bytes
        for t, lanes in lanes_new.items():  # GLM53_DSA_SHARD_R8: the fine counts in the dropped rounds' mailbox bytes
            kph = SP.shard_kph(32, 64, lanes, 8, "auto")
            off, on = SP.owner_l1(tp, t, lanes, kph), SP.owner_l1(tp, t, lanes, kph, r8=True)
            assert {k: v for k, v in on.items() if k != "mbox"} == {k: v for k, v in off.items() if k != "mbox"}
            assert on["mbox"] == off["mbox"] - (0 if on["tl"] == 4 else 512), (seq, t, on, off)


def test_kph_stays_1_on_the_2x4():
    """the 2x4 (and the pair) keep one chip per helper whatever the knob: their builds are unchanged"""
    assert SP.Geometry(2, 4).P == 2
    for lanes in (1, 2, 4, 8):
        for knob in ("1", "2", "4", "auto"):
            assert SP.shard_kph(8, 64, lanes, SP.Geometry(2, 4).P, knob) == 1
            assert SP.shard_kph(2, 64, lanes, 2, knob) == 1
        t = min(32, 8 * lanes)
        assert SP.lanes_reasons(t, lanes, 64, 4, 1, nchips=8, kph=1) == []
        assert SP.lanes_reasons(t, lanes, 64, 4, 1, nchips=8, kph=2) == ["kph > 1: the 8x4 only"]
        assert SP.shard_tl(t, lanes, 1) == 8  # rev 60's slots
    assert SP.shard_kph_reserve(8, 2, "auto") == 1


# ------------------------------------------------------------------ rev 65: the fold combine + RS1 early (the 8x4)
@contextlib.contextmanager
def expect_error(error, message):
    """The root conftest's ``expect_error`` fixture (the CI triager's [EXPECTED_ERROR] markers), local to this module:
    the host suite runs with ``--noconftest`` because the root conftest imports ttnn at collection."""
    logger.info(f'[EXPECTED_ERROR BEGIN] {error.__name__} message="{message}"')
    try:
        with pytest.raises(error, match=message) as exc_info:  # allow-pytest.raises: the fixture body, no conftest here
            yield exc_info
    finally:
        logger.info(f'[EXPECTED_ERROR END] {error.__name__} message="{message}"')


NEG = -1.0e30  # att_c.cpp partial(): an empty partial's m (l = 0, O = 0)


def _slices(gen, n: int, rows: int, *, empty=(), neg_inf=(), d: int = D) -> list:
    """n random partials of `rows` heads (m, l > 0, O); sources in `empty` are the device's empty partial, in
    `neg_inf` the -inf form (torch only: the device never produces it)"""
    out = []
    for s in range(n):
        m = torch.randn(rows, generator=gen) * 4.0
        l_ = torch.rand(rows, generator=gen) * 30.0 + 0.5
        O = torch.randn(rows, d, generator=gen) * l_[:, None]
        if s in empty:
            m, l_, O = torch.full((rows,), NEG), torch.zeros(rows), torch.zeros(rows, d)
        if s in neg_inf:
            m, l_, O = torch.full((rows,), float("-inf")), torch.zeros(rows), torch.zeros(rows, d)
        out.append((m, l_, O))
    return out


@pytest.mark.parametrize("n,rows", [(8, 8), (4, 2), (2, 8)])
@pytest.mark.parametrize("case", ["random", "empty", "neg_inf"])
def test_fold_combine_matches_pairwise(n, rows, case):
    """the fold combine (one joint max, one pass) vs rev 64's pairwise chain (take + n - 1 combines): M bit-equal (max
    is order-free), L / O within fp32 rounding; n = 2 is the same expression -> bit-equal throughout"""
    gen = torch.Generator().manual_seed(65 + n + rows)
    kw = dict(empty=(1, n - 1)) if case == "empty" else dict(neg_inf=(0,)) if case == "neg_inf" else {}
    parts = _slices(gen, n, rows, **kw)
    M, L, O = SP.fold_combine(parts)
    Mc, Lc, Oc = SP.combine_chain(parts)
    assert torch.equal(M, Mc)
    if n == 2:
        assert torch.equal(L, Lc) and torch.equal(O, Oc)
    torch.testing.assert_close(L, Lc, rtol=2e-6, atol=0)
    torch.testing.assert_close(O, Oc, rtol=2e-6, atol=2e-6 * float(Oc.abs().max()))
    assert torch.isfinite(L).all() and torch.isfinite(O).all()
    if case != "random":  # an empty / -inf source contributes exactly nothing
        live = [p for i, p in enumerate(parts) if i not in kw.get("empty", ()) + kw.get("neg_inf", ())]
        M2, L2, O2 = SP.fold_combine(live)
        assert torch.equal(M, M2)
        torch.testing.assert_close(L, L2, rtol=2e-6, atol=0)
    # the kernel's l order (any permutation) keeps L within fp32 rounding
    Lp = SP.fold_combine(parts, l_order=list(reversed(range(n))))[1]
    torch.testing.assert_close(Lp, L, rtol=2e-6, atol=0)


def _rel_err(O, L, o_ref) -> float:
    """mean |O / L - o_ref| / mean |o_ref| (f64)"""
    return float(((O.double() / L.double()[:, None]) - o_ref).abs().mean() / o_ref.abs().mean())


def test_fold_combine_tf32_error_vs_chain():
    """with the FPU's tf32 operands the fold rounds every operand once; the chain re-rounds its accumulator at every
    step: against the f64 reference the fold's error is no larger than the chain's (both well inside bf16's o)"""
    gen = torch.Generator().manual_seed(6565)
    for n, rows in ((8, 8), (4, 2)):
        parts = _slices(gen, n, rows, empty=(3,))
        ref = SP.fold_combine([tuple(v.double() for v in p) for p in parts])
        o_ref = ref[2] / ref[1][:, None]
        M, L, O = SP.fold_combine(parts, tf32_ops=True)
        Mc, Lc, Oc = SP.combine_chain(parts, tf32_ops=True)
        e_fold, e_chain = _rel_err(O, L, o_ref), _rel_err(Oc, Lc, o_ref)
        assert e_fold < 1e-3 and e_chain < 1e-3, (n, e_fold, e_chain)
        assert e_fold <= e_chain * 1.05, (n, e_fold, e_chain)


def _send_tiles(gen, rows_fill=None):
    """a source's send CBs as whole tiles: m, l [32, 32] (column 0 the stats, the other columns finite junk), O
    [16, 32, 32] -- every row finite (the device's send CBs hold whole partials)"""
    m = torch.randn(32, 32, generator=gen) * 4.0
    l_ = torch.rand(32, 32, generator=gen) * 30.0 + 0.5
    O = torch.randn(16, 32, 32, generator=gen) * 50.0
    if rows_fill == "empty":
        m, l_, O = torch.full((32, 32), NEG), torch.zeros(32, 32), torch.zeros(16, 32, 32)
    return m, l_, O


def _junk(gen):
    return lambda: torch.randn(32, 32, generator=gen) * 1e3  # noqa: E731  (the receive CB's stale, finite content)


def _rows_of(tiles_O, r0: int, rows: int):
    """rows r0 .. r0 + rows of the 16 O tiles -> [rows, 512]"""
    return torch.cat([tiles_O[d][r0 : r0 + rows] for d in range(16)], dim=1)


@pytest.mark.parametrize("j1", [0, 1, 2, 3])
def test_fold1_tiles_layout(j1):
    """att_dsa_shard_dm1.cpp land_fold1 + att_c.cpp fold1 (rev 66), emulated on whole face-major tiles (the m rotations,
    the packed l, the row-packed O pages, FOLD1): rows 8 j1 .. of the send CBs = the fold combine of the 8 sources'
    slices (M bit-equal; L / O within fp32 rounding: L is FOLD1's matmul sum now); L's / O's other rows exactly 0 (the RS2
    ship never reads them)"""
    gen = torch.Generator().manual_seed(100 + j1)
    src = [_send_tiles(gen, "empty" if s == 5 else None) for s in range(8)]
    M, L, O = SP.fold1_tiles(src, j1, _junk(gen))
    rows = slice(8 * j1, 8 * j1 + 8)
    parts = [(m[rows, 0], l_[rows, 0], _rows_of(o, 8 * j1, 8)) for m, l_, o in src]
    Mf, Lf, Of = SP.fold_combine(parts, l_order=SP.fold1_l_order(j1))
    assert torch.equal(M[rows, 0], Mf)
    torch.testing.assert_close(L[rows, 0], Lf, rtol=2e-6, atol=0)
    torch.testing.assert_close(_rows_of(O, 8 * j1, 8), Of, rtol=1e-5, atol=1e-5 * float(Of.abs().max()))
    other = torch.ones(32, dtype=torch.bool)
    other[rows] = False
    assert torch.equal(O[:, other], torch.zeros_like(O[:, other])) and torch.equal(L[other], torch.zeros_like(L[other]))
    assert torch.isfinite(M).all() and torch.isfinite(L).all()  # every column: both runs of the stats land
    # the pairwise chain of rev 64 (own slice first, then the column peers in position order) agrees within fp32
    for own in (j1, 4 + j1):
        order = [own] + [s for s in range(8) if s != own]
        Mc, Lc, Oc = SP.combine_chain([parts[s] for s in order])
        assert torch.equal(Mc, Mf)
        torch.testing.assert_close(Lf, Lc, rtol=2e-6, atol=0)
        torch.testing.assert_close(Of, Oc, rtol=1e-5, atol=1e-5 * float(Oc.abs().max()))


@pytest.mark.parametrize("j1,lpos", [(0, 0), (1, 3), (2, 1), (3, 2)])
@pytest.mark.parametrize("stale", ["random", "huge", "empty_stats"])
def test_fold2_tiles_layout(j1, lpos, stale):
    """att_dsa_shard_dm1.cpp land_fold2 + att_c.cpp fold2 (round 2 + the finalise): rows 2 j2 .. of the bf16-bound o
    tiles = the fold of the 4 row sources' 2-row slices / L, against rev 64's chain + finalise within fp32 rounding --
    whatever the stale rows of the landed pages hold (finite: large O values, the -1e30 of an empty partial's m)"""
    gen = torch.Generator().manual_seed(200 + 4 * j1 + lpos)
    src = [_send_tiles(gen) for _ in range(4)]
    junk = {
        "random": _junk(gen),
        "huge": lambda: torch.randn(32, 32, generator=gen) * 3e4,  # noqa: E731
        "empty_stats": lambda: torch.where(torch.rand(32, 32, generator=gen) < 0.5, NEG, 0.0),  # noqa: E731
    }[stale]
    o = SP.fold2_tiles(src, j1, lpos, junk)
    j2 = 4 * j1 + lpos
    rows = slice(2 * j2, 2 * j2 + 2)
    parts = [(m[rows, 0], l_[rows, 0], _rows_of(O, 2 * j2, 2)) for m, l_, O in src]
    Mf, Lf, Of = SP.fold_combine(parts, l_order=SP.fold2_l_order(lpos))
    want = Of / Lf[:, None]
    got = _rows_of(o, 2 * j2, 2)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5 * float(want.abs().max()))
    order = [lpos] + [s for s in range(4) if s != lpos]
    Mc, Lc, Oc = SP.combine_chain([parts[s] for s in order])
    torch.testing.assert_close(got, Oc / Lc[:, None], rtol=1e-5, atol=1e-5 * float(want.abs().max()))


def test_fold_tiles_tf32_close():
    """the whole-tile emulation with tf32 matmul operands (FOLD / diag coefficients exact in tf32, O and c l rounded
    once) stays within tf32 rounding of the fp32 fold; M never passes the FPU. Both rounds (fold1 on 4 column groups of
    8 sources, then fold2 over their send tiles: c l, L and G' = diag(1 / L) G also tf32 operands) on a real cache's
    stats, a few seeds: within the tf32 floor of the f64 combine of all 32 sources and of rev 64's pairwise chains +
    finalise (each round's chain with tf32 O operands, l exact fp32), never more than 2.5x the chain's error"""
    gen = torch.Generator().manual_seed(303)
    src = [_send_tiles(gen) for _ in range(8)]
    M, L, O = SP.fold1_tiles(src, 2, _junk(gen))
    gen = torch.Generator().manual_seed(303)
    src = [_send_tiles(gen) for _ in range(8)]
    Mt, Lt, Ot = SP.fold1_tiles(src, 2, _junk(gen), tf32_ops=True)
    assert torch.equal(M, Mt)
    torch.testing.assert_close(Lt, L, rtol=1e-3, atol=0)
    torch.testing.assert_close(Ot, O, rtol=3e-3, atol=3e-3 * float(O.abs().max()))
    rel = lambda a, b: float((a.double() - b.double()).abs().mean() / b.double().abs().mean())  # noqa: E731
    for seed in range(4):
        gen = torch.Generator().manual_seed(7000 + seed)
        j1, lpos = seed, (3 * seed + 1) % 4
        j2 = 4 * j1 + lpos
        rows = slice(2 * j2, 2 * j2 + 2)
        groups = [_real_send(gen, 8, empty=(seed + 2,) if g == 1 else ()) for g in range(4)]
        sent = [SP.fold1_tiles(s_, j1, _junk(gen), tf32_ops=True) for s_ in groups]
        o = _rows_of(SP.fold2_tiles(sent, j1, lpos, _junk(gen), tf32_ops=True), 2 * j2, 2)
        parts = [[(m[rows, 0], l_[rows, 0], _rows_of(O_, 2 * j2, 2)) for m, l_, O_ in s_] for s_ in groups]
        ref = SP.fold_combine([tuple(v.double() for v in p) for g in parts for p in g])
        o_ref = ref[2] / ref[1][:, None]
        cols = [SP.combine_chain(g, tf32_ops=True) for g in parts]
        _Mc, Lc, Oc = SP.combine_chain([cols[s] for s in [lpos] + [s for s in range(4) if s != lpos]], tf32_ops=True)
        o_chain = Oc / Lc[:, None]
        e_fold, e_chain = rel(o, o_ref), rel(o_chain, o_ref)
        assert torch.isfinite(o).all() and e_fold < 1e-3 and rel(o, o_chain) < 1e-3, (seed, e_fold, e_chain)
        assert float((o.double() - o_ref).abs().max() / o_ref.abs().max()) < 2e-3, seed
        assert e_fold < 2.5 * e_chain, (seed, e_fold, e_chain)


def _real_send(gen, src_count: int, empty=()) -> list:
    """send tiles with a real cache's stats: m ~ the scaled logits' row max (around 20, spread 5 between chips), l in
    [1, 500), O = l-weighted values; `empty` sources are the device's empty partial"""
    out = []
    for s in range(src_count):
        m = 20.0 + 5.0 * torch.randn(32, 1, generator=gen) + 0.01 * torch.randn(32, 32, generator=gen)
        l_ = 1.0 + 499.0 * torch.rand(32, 1, generator=gen) + torch.zeros(32, 32)
        O = torch.randn(16, 32, 32, generator=gen) * l_[None, :, :1]
        if s in empty:
            m, l_, O = torch.full((32, 32), NEG), torch.zeros(32, 32), torch.zeros(16, 32, 32)
        out.append((m, l_, O))
    return out


def test_fold_real_stats_need_exact_fp32():
    """the rev-65 failure class on the host: with a real cache's stats (m ~ 20) a stats path through Tf32-dest CBs
    (rev 65: the m / l / c tiles loaded from CB_ARXO / CB_APAO) weighs each source by exp(m - tf32(m)) -- percent-level
    errors in the column-combined slice; rev 66's exact stats (CB_ARX / CB_APB / CB_ACOEF) with the FPU's tf32 matmul
    operands stay at the tf32 floor (and below rev 64's chain). A zero cache (m = 0 everywhere) hides both."""
    gen = torch.Generator().manual_seed(6666)
    src = _real_send(gen, 8, empty=(6,))
    j1 = 1
    rows = slice(8 * j1, 8 * j1 + 8)
    parts = [(m[rows, 0], l_[rows, 0], _rows_of(o, 8 * j1, 8)) for m, l_, o in src]
    ref = SP.fold_combine([tuple(v.double() for v in p) for p in parts])
    o_ref = ref[2] / ref[1][:, None]

    def err(stats_tf32):
        g2 = torch.Generator().manual_seed(1)
        M, L, O = SP.fold1_tiles(src, j1, _junk(g2), tf32_ops=True, stats_tf32=stats_tf32)
        return _rel_err(_rows_of(O, 8 * j1, 8), L[rows, 0], o_ref)

    e_v66, e_v65 = err(False), err(True)
    Mc, Lc, Oc = SP.combine_chain(parts, tf32_ops=True)
    e_chain = _rel_err(Oc, Lc, o_ref)
    assert e_v66 < 1e-3 and e_v66 <= e_chain * 1.05, (e_v66, e_chain)
    assert e_v65 > 4 * e_v66, (e_v65, e_v66)  # the exp(m - M) amplification of tf32 stats


_REV65_FOLD_EXCERPT = """
#if defined(MLA_DSA_SHARD_COMB)
FORCE_INLINE void max_pages(uint32_t n) {
    load(CB_ARXO, 0, 0);
}
FORCE_INLINE void fold1(Part out) {
    matmul_init(CB_ARX, CB_ADIAG, 0);
    matmul_tiles(CB_ARX, CB_ADIAG, 0, 0, 0);
    matmul_tiles(CB_APB, CB_ARXO, 0, 2 * j, j);
    load(CB_APAO, q, 1);
}
#endif
"""


def test_att_c_format_rule():
    """THE FORMAT RULE (rev 66): att_c.cpp takes every matmul operand from a Tf32-dest CB and loads the fold combine's
    stats from Float32-dest CBs only -- rev 65's fold (excerpt) breaks both (its device run decoded token 0 every step)
    """
    assert SP.att_c_format_audit() == []
    bad = SP.att_c_format_audit(_REV65_FOLD_EXCERPT)
    assert [n for n, _ in bad] == [4, 7, 8, 9, 10], bad
    assert (
        "CB_ARXO" in bad[0][1] and "operand CB_ARX:" in bad[1][1] and "CB_APB" in bad[3][1] and "CB_APAO" in bad[4][1]
    )
    assert SP.att_c_format_audit("matmul_tiles(CB_ADIAG, a.s, 0, 0, 0);") != []  # a Part's stats CB


def test_exchange_fold_matches_direct_and_pairwise():
    """the whole 8x4 exchange with the fold combine in both rounds: = the direct 32-chip attention (the tolerance of
    test_exchange_matches_direct) and = rev 64's pairwise exchange within fp32 rounding"""
    gen = torch.Generator().manual_seed(1234 + 65)
    g = SP.Geometry(8, 4)
    parts, exact = _direct_parts(gen, g.n)
    q = torch.randn(64, D, generator=gen)
    fold = SP.emulate_exchange(g, q, parts, comb="fold")
    pair = SP.emulate_exchange(g, q, parts)
    ref = exact(q)
    for r in range(g.n):
        torch.testing.assert_close(fold[r], ref[g.hpc * r : g.hpc * (r + 1)], atol=2e-4, rtol=1e-4)
        torch.testing.assert_close(fold[r], pair[r], atol=1e-5, rtol=1e-5)
    with expect_error(AssertionError, "the fold combine: the 8x4"):
        SP.emulate_exchange(SP.Geometry(2, 4), q, parts, comb="fold")


@pytest.mark.parametrize("t", [1, 4, 16])
def test_rs1_early_plan(t):
    """RS1 early: every 8x4 chip's column scatter sends the other half first (pass 0's destinations: the tile pass 0
    attends with), then its own half -- the same destinations, hops and directions as rev 64's order. Rev 76 RS1 split:
    rs1 (link 1) and rs1a (link 0) partition every chip's destinations (each block once, in the unsplit order, with
    and without RS1 early and RSB; both halves non-empty and each with 2 of the 4 pass-0 destinations), a receiver's
    sources on each link are one parity (the waiter's stride args) and are exactly the chips that send it a block on
    that link, and the column's busiest link-direction carries 8 blocks instead of 16"""
    g = SP.Geometry(8, 4)
    for r in range(8):
        for c in range(4):
            rank = g.rank(r, c)
            base = g.block("rs1", t, r, c)
            early = g.block("rs1", t, r, c, rs1_early=True)
            assert sorted(early["dsts"]) == sorted(base["dsts"])
            first = SP.rs1_early_first(r, 8)
            assert [d[0] for d in early["dsts"][: len(first)]] == first and len(first) == 4
            assert all(q // 4 == g.pass_tile(rank, 0) for q in first)  # = pass 0's slices
            assert all(q // 4 == g.tile(rank) for q, _, _, _ in early["dsts"][4:])  # = pass 1's (own half, not self)
            assert {k: v for k, v in early.items() if k != "dsts"} == {k: v for k, v in base.items() if k != "dsts"}
            assert g.block("rs2", t, r, c, rs1_early=True) == g.block("rs2", t, r, c)
            for kw in (dict(), dict(rs1_early=True), dict(rsb=True), dict(rs1_early=True, rsb=True)):
                whole = g.block("rs1", t, r, c, **kw)
                h1, h0 = g.block("rs1", t, r, c, rs1s=True, **kw), g.block("rs1a", t, r, c, rs1s=True, **kw)
                assert h1["dsts"] and h0["dsts"] and sorted(h1["dsts"] + h0["dsts"]) == sorted(whole["dsts"])
                for h, link in ((h1, 1), (h0, 0)):
                    assert h["dsts"] == [d for d in whole["dsts"] if SP.rs1_split_link(r, d[0]) == link]
                    assert {k: v for k, v in h.items() if k != "dsts"} == {
                        k: v for k, v in whole.items() if k != "dsts"
                    }
                    if kw.get("rs1_early"):  # each half: its 2 pass-0 destinations first
                        assert [d[0] for d in h["dsts"][:2]] == [q for q in first if SP.rs1_split_link(r, q) == link]
                assert g.block("rs2", t, r, c, rs1s=True, **kw) == g.block("rs2", t, r, c, **kw)
            for link in (0, 1):  # receiver r's waiter on each link: the sources sending it a block there
                f0, n_src, stride = SP.rs1_split_srcs(r, 8, link)
                assert [q for q in range(f0, f0 + n_src, stride) if q != r] == [
                    q for q in range(8) if q != r and r in SP.rs1_split_dsts(q, 8, link)]  # fmt: skip
    load, load0 = SP.rs1_split_link_load(8), SP.rs1_split_link_load(8, split=False)
    assert max(load0.values()) == 16 and max(load.values()) == 8  # the middle segment, per direction
    for (i, d, _), v in load0.items():  # every segment: half its blocks per link, rounded up
        assert max(load.get((i, d, k), 0) for k in (0, 1)) == -(-v // 2), (i, d, v)
    with expect_error(AssertionError, "RS1 early: the 8x4 column scatter"):
        SP.Geometry(2, 4).block("rs1", 4, 0, 0, rs1_early=True)
    with expect_error(AssertionError, "RS1 split: the 8x4 column scatter"):
        SP.Geometry(2, 4).streams(t, rs1s=True)


def test_rs1_early_gates_two_fields():
    """rev 67, the RS1-early race (B 16 distinct users, 8 lanes x 2 tokens: user 0 moved at decode id 8): with one count
    of every root signal (rev 65 / 66) the first gate opens at t signals in total -- the fast lanes' pass-1 signals open
    it while a slow lane's pass-0 slices are unwritten; with two fields (rev 67) it opens exactly at the last pass-0
    signal. Balanced lanes (B 4: 4 identical users x 1 token) never expose it, which is why B 4 stayed bit-identical.
    Rev 82 RS1_PIPE: the per-half gates at 8 lanes x 2 tokens, and the roots' SEM_RSC waits (rs1 weight 2) against
    every arrival order -- with the regressions they exist to prevent (unit weights, a stale round-2 wait, a hang)."""
    # 8 lanes x 2 tokens, lane 7 (more selected pools) slow in pass 0
    pass_us = [([40.0, 40.0], [50.0, 50.0])] * 7 + [([200.0, 200.0], [50.0, 50.0])]
    done0, done1 = SP.rs1_lane_ships(pass_us)
    need1, need2 = max(max(d) for d in done0), max(max(d) for d in done1)
    g1_old, g2_old = SP.rs1_early_gates(done0, done1, 16, fields=False)
    g1, g2 = SP.rs1_early_gates(done0, done1, 16)
    assert g1_old == 130.0 < need1 == 400.0  # lanes 0..6 through both passes: 7 x 2 + 7 > 16 signals
    assert (g1, g2) == (need1, need2)
    # B 4: 4 lanes x 1 token, identical users -> the one-count gate happens to be sound
    done0, done1 = SP.rs1_lane_ships([([60.0], [55.0])] * 4)
    assert SP.rs1_early_gates(done0, done1, 4, fields=False) == SP.rs1_early_gates(done0, done1, 4) == (60.0, 115.0)
    # ... but one token per lane races too once the lanes skew (2 lanes through both passes = t = 4 signals)
    done0, done1 = SP.rs1_lane_ships([([30.0], [30.0])] * 2 + [([100.0], [30.0])] * 2)
    assert (
        SP.rs1_early_gates(done0, done1, 4, fields=False)[0] == 60.0 < 100.0 == SP.rs1_early_gates(done0, done1, 4)[0]
    )
    # rev 82 GLM53_DSA_SHARD_RS1_PIPE (8 lanes x 2 tokens, ~31 us per token pass): rs1 carries every lane's first token
    # (t 0..7) and opens at their last pass-0 ship, a token pass before rs1a and the knob-off gate; each gate = its
    # half's last ship (sound). The knob-off increments (every signal to both lanes) with the halved waits open rs1a
    # on half 0's signals while its own slices are unwritten (the regression the per-half signal prevents)
    done0, done1 = SP.rs1_lane_ships([([28.0, 31.0], [31.0, 31.0])] * 8)
    assert SP.rs1_early_gates(done0, done1, 16) == (59.0, 121.0)  # knob off: both lanes
    assert SP.rs1_pipe_gates(done0, done1, 16) == {1: (28.0, 90.0, 28.0, 90.0), 0: (59.0, 121.0, 59.0, 121.0)}
    bad = SP.rs1_pipe_gates(done0, done1, 16, mutate="both")
    assert bad[0][0] == 28.0 < bad[0][2] == 59.0 and bad[0][1] == 90.0 < bad[0][3] == 121.0
    # the roots' landing waits: every arrival order of rs1's two increments and rs1a's one -- half 0 only past rs1,
    # half 1 past both, round 2 past rs2 too (rs2 sends only after every root's half-1 scatter)
    for o in (["rs1", "rs1", "rs1a"], ["rs1", "rs1a", "rs1"], ["rs1a", "rs1", "rs1"]):
        st = SP.rs1_pipe_root(o)
        assert [s for s, _ in st] == ["half0", "half1", "round2"], st
        assert "rs1" in st[0][1] and st[1][1] == ("rs1", "rs1a") and st[2][1] == ("rs1", "rs1a", "rs2"), (o, st)
    # regressions: the knob-off unit weights with the ordinal waits let rs1a's landing release half 0; a round-2 wait
    # left at 3 passes before rs2 landed; a half-1 wait at 4 waits for rs2, which waits for the half-1 scatters: a hang
    unit = {"rs1": 1, "rs1a": 1, "rs2": 1}
    st = SP.rs1_pipe_root(["rs1a", "rs1"], weights=unit, waits=(1, 2, 3))
    assert st[0] == ("half0", ("rs1a",)), st
    st = SP.rs1_pipe_root(["rs1", "rs1", "rs1a"], waits=(2, 3, 3))
    assert st[2] == ("round2", ("rs1", "rs1a")), st
    assert SP.rs1_pipe_root(["rs1", "rs1", "rs1a"], waits=(2, 4, 4))[1] == ("hang", ("rs1", "rs1a"))


def test_rs1_early_gates_sound_random():
    """rev 67's two-field gates are sound for any lane skew (gate 1 at the last pass-0 signal, gate 2 at the last
    pass-1 signal); the one-count gates of rev 65 / 66 are not. Rev 82 RS1_PIPE (whole-token halves): each RS1 lane's
    gates open exactly at its own half's last pass-0 / pass-1 ship; with every signal sent to both lanes (the knob-off
    increments) and the halved waits they open early"""
    gen = torch.Generator().manual_seed(67)
    unsound_old = checked = unsound_both = 0
    for _ in range(200):
        lanes = int(torch.randint(1, 9, (1,), generator=gen))
        per = int(torch.randint(1, 5, (1,), generator=gen))
        pass_us = [
            ((torch.rand(per, generator=gen) * 100 + 1).tolist(), (torch.rand(per, generator=gen) * 100 + 1).tolist())
            for _ in range(lanes)
        ]
        done0, done1 = SP.rs1_lane_ships(pass_us)
        t = lanes * per
        need1, need2 = max(max(d) for d in done0), max(max(d) for d in done1)
        assert SP.rs1_early_gates(done0, done1, t) == (need1, need2)
        g1_old, _ = SP.rs1_early_gates(done0, done1, t, fields=False)
        unsound_old += g1_old < need1
        if SP.rs1_pipe_halves(t) is not None:  # rev 82 RS1_PIPE: each half's lane opens at its own last ship
            checked += 1
            for link, (g1, g2, n0, n1) in SP.rs1_pipe_gates(done0, done1, t).items():
                assert (g1, g2) == (n0, n1), (lanes, per, link)
            bad = SP.rs1_pipe_gates(done0, done1, t, mutate="both")  # (the knob-off increments, halved waits)
            unsound_both += any(g1 < n0 or g2 < n1 for g1, g2, n0, n1 in bad.values())
    assert unsound_old > 20, unsound_old
    assert checked > 50 and unsound_both > checked // 2, (checked, unsound_both)


def test_rev65_knobs(monkeypatch):
    """GLM53_DSA_SHARD_COMB / GLM53_DSA_SHARD_RS1_EARLY / GLM53_DSA_SHARD_RSB / GLM53_DSA_SHARD_R8 /
    GLM53_DSA_SHARD_RSNP: default off, the 8x4 only, 0 / 1 only (RSB / R8 need no other knob, RSNP needs RSB); the fold's
    message size is the header's; R8's rounds, mailbox layout (the fine counts after the 4-round messages: 16-B aligned,
    never more bytes than the 4-bit mailbox) and the merge message count are the kernels'; RSNP's data pages per slice
    (9 of 10 / 3 of 4) are the bytes the roots write and land (checked on the kernels' text)"""
    for k in ("GLM53_DSA_SHARD_COMB", "GLM53_DSA_SHARD_RS1_EARLY", "GLM53_DSA_SHARD_RSB", "GLM53_DSA_SHARD_R8",
              "GLM53_DSA_SHARD_RSNP", "GLM53_DSA_SHARD_RS1_SPLIT"):  # fmt: skip
        monkeypatch.delenv(k, raising=False)
    assert not SP.shard_comb(8) and not SP.shard_rs1_early(8) and not SP.shard_rsb(8) and not SP.shard_r8(8)
    assert not SP.shard_rsnp(8) and not SP.shard_rs1_split(8)
    # rev 76 GLM53_DSA_SHARD_RS1_SPLIT: on its own (no other knob), the 8x4 only, 0 / 1 only; the roots' / fs_send's /
    # mk_mla's text agrees with the plan (rs1a args at sh + 20 .. 22, waits 2 / 3, the waiter's stride)
    monkeypatch.setenv("GLM53_DSA_SHARD_RS1_SPLIT", "1")
    assert SP.shard_rs1_split(8) and not SP.shard_rs1_split(2)
    assert not (SP.shard_comb(8) or SP.shard_rs1_early(8) or SP.shard_rsb(8) or SP.shard_r8(8))
    SP.rs1_split_header_check()
    monkeypatch.setenv("GLM53_DSA_SHARD_RS1_SPLIT", "2")
    with expect_error(ValueError, "GLM53_DSA_SHARD_RS1_SPLIT=2: 0 or 1"):
        SP.shard_rs1_split(8)
    monkeypatch.delenv("GLM53_DSA_SHARD_RS1_SPLIT")
    monkeypatch.setenv("GLM53_DSA_SHARD_R8", "1")
    assert SP.shard_r8(8) and not SP.shard_r8(2)  # on its own (the select / merge kernels and the mailbox only)
    assert not (SP.shard_comb(8) or SP.shard_rs1_early(8) or SP.shard_rsb(8) or SP.shard_agk(8))
    SP.r8_header_check()
    assert (SP.radix_rounds(), SP.radix_rounds(True), SP.merge_msgs(32), SP.merge_msgs(32, r8=True)) == (8, 4, 17, 13)
    assert [(SP.mbox_bytes(tl, 32), SP.mbox_bytes(tl, 32, r8=True), SP.r8_fine_off(tl, 32)) for tl in (4, 8)] == [
        (4800, 4800, 4288),
        (9600, 9088, 8576),
    ]
    monkeypatch.setenv("GLM53_DSA_SHARD_R8", "yes")
    with expect_error(ValueError, "GLM53_DSA_SHARD_R8=yes: 0 or 1"):
        SP.shard_r8(8)
    monkeypatch.delenv("GLM53_DSA_SHARD_R8")
    monkeypatch.setenv("GLM53_DSA_SHARD_RSNP", "1")
    with expect_error(ValueError, "GLM53_DSA_SHARD_RSNP=1 needs GLM53_DSA_SHARD_RSB=1"):
        SP.shard_rsnp(8)
    assert not SP.shard_rsnp(2)  # the pair / the 2x4: never (no RSB there either)
    monkeypatch.setenv("GLM53_DSA_SHARD_RSB", "1")
    assert SP.shard_rsb(8) and not SP.shard_rsb(2)  # on its own (the scatters only)
    assert SP.shard_rsnp(8) and not SP.shard_rsnp(2)
    monkeypatch.setenv("GLM53_DSA_SHARD_RSNP", "yes")
    with expect_error(ValueError, "GLM53_DSA_SHARD_RSNP=yes: 0 or 1"):
        SP.shard_rsnp(8)
    monkeypatch.delenv("GLM53_DSA_SHARD_RSNP")
    SP.rsnp_header_check()
    assert (SP.RS1_DATA_PAGES, SP.RS2B_DATA_PAGES) == (9, 3)  # + one pad page each: RS2_PPC = 10, RS2B_PPC = 4
    assert [SP.rs_slice_bytes(r, otb) for r in (8, 2) for otb in (4096, 2048)] == [18432, 10240, 4608, 2560]
    with expect_error(AssertionError, "RSNP: on RSB's block chunks"):
        SP.rs_stream_args(4, rsnp=True)
    monkeypatch.setenv("GLM53_DSA_SHARD_COMB", "1")
    monkeypatch.setenv("GLM53_DSA_SHARD_RS1_EARLY", "1")
    assert SP.shard_comb(8) and SP.shard_rs1_early(8)
    assert not SP.shard_comb(2) and not SP.shard_rs1_early(2)  # the pair / the 2x4 keep rev 64's kernels
    monkeypatch.setenv("GLM53_DSA_SHARD_COMB", "2")
    with expect_error(ValueError, "GLM53_DSA_SHARD_COMB=2: 0 or 1"):
        SP.shard_comb(8)
    monkeypatch.setenv("GLM53_DSA_SHARD_RSB", "on")
    with expect_error(ValueError, "GLM53_DSA_SHARD_RSB=on: 0 or 1"):
        SP.shard_rsb(8)
    assert SP.HDR["COMB_MSG"] == 8


# ------------------------------------------------------------------ rev 68: the key-packed all-gather (AGK)
def _stale(rnd) -> list:
    """an earlier launch's leftovers in an x_ag chunk (nonzero words everywhere)"""
    return [rnd.randrange(1, 1 << 32) for _ in range(SP.AG32_PPC * SP.WORDS)]


@pytest.mark.parametrize("case", ["random", "ties", "few", "empty", "one_chip", "all_empty"])
def test_keypack_merge_matches_records(case):
    """fs_read.cpp FS_KEYPACK's in-place pack of each chip's AG32 chunk (stale words past its records) -> its key page
    (the keys in record order, zeros after; the q page verbatim); the AGK merge (every list from its key page with its
    count, this chip's tie order from its own x_ag records) == rev 65's helper_merge over the record lists bitwise (round
    sums, T_g, k_rem, done, per-chip / per-core quotas, messages) and == the serial merge, at kph 1 / 2 / 4"""
    gen = torch.Generator().manual_seed(660 + len(case))
    rnd = random.Random(len(case))
    lists = _lists(gen, case)
    chunks = [SP.x_ag_chunk(lst, q_words=[rnd.randrange(1 << 32) for _ in range(SP.WORDS)], stale=_stale(rnd))
              for lst in lists]  # fmt: skip
    packed = [SP.keypack_chunk(ch) for ch in chunks]
    kp = slice(SP.AG32_QPAGES * SP.WORDS, SP.AGK_PPC * SP.WORDS)
    for lst, pk, ch in zip(lists, packed, chunks):
        page = pk[kp]
        assert page[: len(lst)] == [kk for kk, _ in lst] and not any(page[len(lst) :])
        assert pk[: SP.WORDS] == ch[: SP.WORDS]  # the q page travels verbatim
        assert SP.agk_records(ch) == [tuple(r) for r in lst]
        # rev 84 GLM53_DSA_SHARD_AG1_OWNERPACK: the owners' writes give the same key page -- core c's kept keys at its
        # record offset (the prefix sums), the last of the 32 cores through 512 with zeros -- in any core order over a
        # stale page; no tail / a tail one word short / every run one word late / the tail on core 0 (in some order)
        # differ wherever they can
        kept = [[kk for kk, cc in lst if cc == c] for c in range(32)]
        offs = [sum(len(v) for v in kept[:c]) for c in range(32)]
        stale_k = [rnd.randrange(1, 1 << 32) for _ in range(SP.WORDS)]
        for _ in range(3):
            assert SP.ag1_ownerpack_page(kept, offs, stale_k, rnd.sample(range(32), 32)) == pk[kp], case
        if len(lst) < SP.CAND_MAX:
            for m in ("no_tail", "tail_short"):
                assert SP.ag1_ownerpack_page(kept, offs, stale_k, mutate=m) != pk[kp], (case, m)
            if any(kept[1:]):
                assert any(SP.ag1_ownerpack_page(kept, offs, stale_k, rnd.sample(range(32), 32), mutate="tail_core0")
                           != pk[kp] for _ in range(20)), case  # fmt: skip
        if lst:
            assert SP.ag1_ownerpack_page(kept, offs, stale_k, mutate="off_plus1") != pk[kp], case
    pages, counts = [pk[kp] for pk in packed], [len(lst) for lst in lists]
    for rank in (0, 5, 7, 18, 31):
        ref = SP.serial_merge(lists, rank)
        for kph in (1, 2, 4):
            base = SP.helper_merge(lists, rank, kph=kph)
            got = SP.agk_merge(pages, counts, chunks[rank], rank, kph=kph)
            assert got == base, (case, rank, kph)
            r8 = SP.agk_merge(pages, counts, chunks[rank], rank, kph=kph, digit_bits=8)  # GLM53_DSA_SHARD_R8
            assert {k: v for k, v in r8.items() if k != "messages"} == {
                k: v for k, v in base.items() if k != "messages"
            }
            assert (got["T_g"], got["core_quota"]) == (ref["T_g"], ref["core_quota"]), (case, rank, kph)
    # a wrong count is caught by the helpers' checks (the kernel's watcher ASSERTs)
    if case == "random":
        with expect_error(AssertionError, "the count runs short of the keys"):
            SP.agk_keys(pages[0], counts[0] - 1)
        with expect_error(AssertionError, "a zero key inside the list"):
            SP.agk_keys(packed[1][kp][:-1] + [0], SP.CAND_MAX)


def _launch(gen, case: str, T: int) -> tuple:
    """positions + order keys of T sparse tokens: "sparse" (16 .. 32 local pools per chip), "random" / "ties" (mixed
    lengths up to 192 per chip, at T <= 2 token 0 with full 512-record lists on every chip; ties: 40 key values)"""
    pos, keys = [], []
    for t in range(T):
        if case == "sparse":
            p = int(torch.randint(2051, 4096, (1,), generator=gen))
        elif t == 0 and T <= 2:
            p = 65535 + 4096 * int(torch.randint(0, 3, (1,), generator=gen))  # >= 512 local pools on every chip
        else:
            p = int(torch.randint(2051, 24576 if T <= 8 else 8192, (1,), generator=gen))
        hi = 40 if case == "ties" else 1 << 31
        keys.append(torch.randint(1, hi, ((p + 1) // 4,), generator=gen, dtype=torch.int64))
        pos.append(p)
    return pos, keys


@pytest.mark.parametrize("case", ["random", "ties", "sparse"])
@pytest.mark.parametrize("tl", [1, 2, 4])
@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
def test_agk_launch_matches_rev65(lanes, tl, case):
    """one launch of t = lanes x TL tokens under AGK (auto KPH 1 / 1 / 2 / 4): every chip's local top-512 records ->
    x_ag (stale words past them) -> the key pack + both AG rounds -> y_ag (32 blocks x t x 2 pages, each written once)
    -> ix_dm1's q pieces where x_ag had them, and on chips 0 / 13 / 31 the AGK merge == rev 65's helper merge over the
    records bitwise (T_g, per-chip / per-core quotas, the tie order) == the serial merge, per token, in 4-bit and in
    R8's 8-bit digits; the count derived from the position = the local select's record count on every chip"""
    t = lanes * tl
    kph = SP.shard_kph(32, 64, lanes, 8, "auto")
    gen = torch.Generator().manual_seed(1000 * lanes + 10 * tl + len(case))
    pos, keys = _launch(gen, case, t)
    ranks = (0, 13, 31) if t <= 8 else (0, 31)
    res = SP.emulate_agk_launch(keys, pos, lanes, kph, ranks=ranks, seed=t, r8=True)
    assert [r["lane"] for r in res] == [i % lanes for i in range(t)]
    for i, r in enumerate(res):
        for rank in ranks:
            assert r["got"][rank] == r["ref"][rank], (lanes, tl, case, i, rank)
            g8, g4 = r["r8"][rank], r["got"][rank]  # GLM53_DSA_SHARD_R8: the same merge in 8-bit digits
            assert {k: v for k, v in g8.items() if k != "messages"} == {k: v for k, v in g4.items() if k != "messages"}
            assert g8["messages"] == g4["messages"] - (0 if g4["done"] else 4)
            ser = r["serial"][rank]
            assert (r["got"][rank]["T_g"], r["got"][rank]["core_quota"]) == (ser["T_g"], ser["core_quota"])
        assert sum(r["got"][0]["helper_quota"]) == r["got"][0]["k_rem"]  # the tie quotas cover k_rem exactly
        if case == "ties":
            assert r["got"][0]["k_rem"] > 0 and not r["got"][0]["done"]  # a real tie round on every token


def test_agk_count_is_the_local_select_count(monkeypatch):
    """the AGK count (min(512, n_closed_local(p, q))) = the local top-512's record count on every chip at every lane
    count, across pool-page / unit boundaries, below / at / above 512 local pools (the key page carries no count); and
    the same DSA state under speculative verify + rollback (SP.spec_ring_emulate: ix_dm1.cpp MLA_DSA_ONE_SLOT /
    MLA_DSA_GROUP_ROWS ring rows + pooled keys, spec_ctl.cpp ACCEPT's per-group ring move, plain steps between verifies)
    == sequential decode of the committed tokens; Zoe Carver's regen trap (a rejected row closing a pool reused a stale
    open-pool record) is the "save_if_open" control, ACCEPT without the move the "no_move" one -- both must fail.
    GLM53_ACCEPT_BATCH (spec_ctl.cpp SPEC_ACCEPT_BATCH: every read of a batch before its first write) moves the same
    rows: no ring piece's source overlaps a destination at any base / accepted count (K <= 7); the knob, SpecCtl's
    scratch and the kernel's offsets agree"""
    for K, G in ((1, 1), (1, 4), (1, 8), (2, 1), (3, 1), (3, 4)):
        r = SP.spec_ring_emulate(K, G, 300, seed=10 * K + G, plain_p=0.05)
        assert r["checks"] > 1500 and not r["mismatches"], (K, G, r["mismatches"][:5])
        for variant in ("save_if_open", "no_move"):
            bad = SP.spec_ring_emulate(K, G, 300, seed=10 * K + G, plain_p=0.05, variant=variant)["mismatches"]
            assert bad, (K, G, variant)
    # the trap's exact case: prompt 6 -> verify base 6 (= 2 mod 4), K 1: row 7 (= 3 mod 4) closes pool 1, draft rejected
    trap = dict(starts=[6], forced={(0, 0): 0, (1, 0): 1, (2, 0): 1})
    assert not SP.spec_ring_emulate(1, 1, 3, **trap)["mismatches"]
    bad = SP.spec_ring_emulate(1, 1, 3, variant="save_if_open", **trap)["mismatches"]
    assert (0, 0, "open_row", 6) in bad and (1, 0, "scored_pool", 1) in bad, bad
    disjoint = lambda ps: all(s + b <= d or d + bd <= s for s, _, b in ps for _, d, bd in ps)  # noqa: E731
    for c in range(-1, 64):
        for n in range(8):
            pieces = SP.accept_ring_pieces(c, n)
            assert (pieces == []) == (c < 0 or c % 4 + n + 1 < 4) and len(pieces) in (0, 2), (c, n)
            assert disjoint(pieces), (c, n, pieces)
            assert all(s % 64 == 0 and s + b <= 1024 and d in (0, 512) for s, d, b in pieces), (c, n, pieces)
    # RING (SPEC_MODE 4): the move rows 4 grp -> 0..3, the save 0..3 -> 8..11, the restore 8..11 -> 0..3, each batched
    # over the 8 tiles; the save reads the move's rows, so ring_rows ends with a write barrier
    for src, dst in [(4, 0), (8, 0), (0, SP.SPEC_RING_SAVE_ROW), (SP.SPEC_RING_SAVE_ROW, 0)]:
        assert disjoint(SP.ring_row_pieces(src, dst)), (src, dst)
    assert SP.spec_ctl_scratch("accept", 8, 11, False) == (2048, None)
    assert SP.spec_ctl_scratch("gather", 0, 0, True) == (1024, None)  # BOOT / GATHER never take the define
    assert SP.spec_ctl_scratch("accept", 8, 11, True) == (2048 + 1024 + 11 * 2048, 11)
    assert SP.spec_ctl_scratch("ring", 0, 1, True) == (1024 + 2048, 1)
    with open(os.path.join(SP.KDIR, "spec", "spec_ctl.cpp")) as f:
        src = f.read()
    for line in ("constexpr uint32_t BATCH_OFF = 2048;", "constexpr uint32_t BATCH_OFF = 1024;",
                 "constexpr uint32_t TB_BYTES = 1024;", "s_tb = scr + BATCH_OFF, s_rb = scr + BATCH_OFF + TB_BYTES;",
                 "static_assert(2 * K + 1 <= 16,", "const uint32_t b = buf + (l * RING_TILES + i) * 256;",
                 "noc_async_write(b, a, 128);", "noc_async_write(b + 128, a + 512, 128);",
                 f"constexpr uint32_t RING_SAVE_ROW = {SP.SPEC_RING_SAVE_ROW};"):  # fmt: skip
        assert line in src, line
    monkeypatch.delenv("GLM53_ACCEPT_BATCH", raising=False)
    assert not SP.accept_batch()
    monkeypatch.setenv("GLM53_ACCEPT_BATCH", "0")
    assert not SP.accept_batch()
    monkeypatch.setenv("GLM53_ACCEPT_BATCH", "1")
    assert SP.accept_batch()
    monkeypatch.setenv("GLM53_ACCEPT_BATCH", "2")
    with expect_error(ValueError, "GLM53_ACCEPT_BATCH=2: 0 or 1"):
        SP.accept_batch()
    # GLM53_HEAD_SELECT_FAST (topk_select.cpp TOPK_SEL_FAST): the kernel's heap merge (SP.topk_chip_merge mirrors it line
    # for line: array heap, sift, ids decoded on demand) takes the linear scan's sequence (unique ids across the chips;
    # key ties across chips included), and a load that keeps the previous head's id (the negative control) does not;
    # the knob parses 0 / 1
    rng, stale = random.Random(7), 0
    for trial in range(200):
        nchip, k = rng.choice([(32, 1), (32, 32), (8, 4), (32, 8)])
        vocab = rng.sample(range(1 << 18), nchip * k)
        lists = []
        for q in range(nchip):
            keys = [rng.randint(0, 3 if trial % 2 else 1 << 16) for _ in range(rng.randint(0, k))]
            lists.append(sorted(((kk, vocab[q * k + j]) for j, kk in enumerate(keys)), key=lambda x: (-x[0], x[1])))
        want = SP.topk_chip_merge(lists, k, heap=False)
        assert SP.topk_chip_merge(lists, k, heap=True) == want, trial
        stale += SP.topk_chip_merge(lists, k, heap=True, stale_id=True) != want
    assert stale > 50, stale
    monkeypatch.delenv("GLM53_HEAD_SELECT_FAST", raising=False)
    assert not SP.head_select_fast()
    monkeypatch.setenv("GLM53_HEAD_SELECT_FAST", "0")  # (an explicit 0: off)
    assert not SP.head_select_fast()
    monkeypatch.setenv("GLM53_HEAD_SELECT_FAST", "1")
    assert SP.head_select_fast()
    monkeypatch.setenv("GLM53_HEAD_SELECT_FAST", "2")
    with expect_error(ValueError, "GLM53_HEAD_SELECT_FAST=2: 0 or 1"):
        SP.head_select_fast()
    # GLM53_KDA_VERIFY_FLAT (kda_pre reader.cpp KDA_VERIFY_FLAT, on PIPE): the readers' schedules over the DRAM history
    # (SP.kda_verify_schedule) -- the knob-off GROUPS reader, PIPE and FLAT build the same windows and leave the same
    # history for any selector (cross-group slots and inactive groups included); PIPE without its `late` deferral (the
    # negative control) does not; the knob parses 0 / 1
    rng, broken = random.Random(11), 0
    for trial in range(400):
        G, gp = rng.choice([(8, 1), (4, 1), (4, 2), (2, 2), (3, 2), (8, 2)])
        rows = 2 * G * gp
        selw = [rng.randrange(rows) if trial % 2 else 2 * gp * g + rng.randrange(2 * gp) for g in range(G)]
        dead = {g for g in range(G) if rng.random() < 0.2}
        active = [r // (2 * gp) not in dead for r in range(rows)]
        ref = SP.kda_verify_schedule(G, gp, selw, "groups", active)
        assert SP.kda_verify_schedule(G, gp, selw, "pipe", active) == ref, (G, gp, selw)
        assert SP.kda_verify_schedule(G, gp, selw, "flat", active) == ref, (G, gp, selw)
        broken += SP.kda_verify_schedule(G, gp, selw, "pipe_no_late", active) != ref
    assert broken > 20, broken
    monkeypatch.delenv("GLM53_KDA_VERIFY_FLAT", raising=False)
    assert not SP.kda_verify_flat()
    monkeypatch.setenv("GLM53_KDA_VERIFY_FLAT", "0")
    assert not SP.kda_verify_flat()
    monkeypatch.setenv("GLM53_KDA_VERIFY_FLAT", "1")
    assert SP.kda_verify_flat()
    monkeypatch.setenv("GLM53_KDA_VERIFY_FLAT", "2")
    with expect_error(ValueError, "GLM53_KDA_VERIFY_FLAT=2: 0 or 1"):
        SP.kda_verify_flat()
    # GLM53_KDA_VERIFY_RSPLIT (kda_pre reader.cpp KDA_VERIFY_RSPLIT, on FLAT): the G groups on G row-group cores
    # (SP.kda_verify_schedule "rsplit": each core's reads and builds on its local pages, every core's write-back after
    # every core's reads -- the owner's P6) build the same windows and leave the same history as the knob-off GROUPS
    # reader for any selector and any core order; a core writing back right after its own build ("rsplit_eager", the
    # negative control) does not once a selector names an earlier core's rows, and never with own-group selectors.
    # The pages: every pair on exactly one core, one whole group per core, its slot on the group's last page, selector
    # word = the global group. The knob parses 0 / 1; kda_verify_rsplit_rows engages only verify-groups widths (G > 1)
    rng, eager = random.Random(13), 0
    for trial in range(400):
        G, gp = rng.choice([(8, 1), (4, 2), (4, 1), (2, 2), (8, 2)])
        rows = 2 * G * gp
        selw = [rng.randrange(rows) if trial % 2 else 2 * gp * g + rng.randrange(2 * gp) for g in range(G)]
        dead = {g for g in range(G) if rng.random() < 0.2}
        active = [r // (2 * gp) not in dead for r in range(rows)]
        ref = SP.kda_verify_schedule(G, gp, selw, "groups", active)
        order = rng.sample(range(G), G)
        assert SP.kda_verify_schedule(G, gp, selw, "rsplit", active, R=G, order=order) == ref, (G, gp, selw, order)
        bad = SP.kda_verify_schedule(G, gp, selw, "rsplit_eager", active, R=G) != ref
        assert not bad or trial % 2, (G, gp, selw)  # own-group selectors (the steady 8 x 1): no cross-core slot
        eager += bad
    assert eager > 20, eager
    for G, gp in ((8, 1), (4, 2), (4, 1), (2, 2), (8, 2)):
        seen = []
        for rg in range(G):
            pg = SP.kda_verify_rsplit_pages(G, gp, G, rg)
            assert pg["ng"] == 1 and pg["p1"] - pg["p0"] == gp and pg["g0"] == rg, (G, gp, rg, pg)
            assert [x[0] for x in pg["pages"]] == list(range(gp)), pg
            assert all(u == pg["p0"] + lp and g == rg and land == gp - 1 for lp, u, g, land in pg["pages"]), pg
            seen += [x[1] for x in pg["pages"]]
        assert sorted(seen) == list(range(G * gp)), (G, gp)
    monkeypatch.delenv("GLM53_KDA_VERIFY_RSPLIT", raising=False)
    assert not SP.kda_verify_rsplit() and SP.kda_verify_rsplit_rows(8, 8, 64, pipe=True, flat=True) == 1
    monkeypatch.setenv("GLM53_KDA_VERIFY_RSPLIT", "0")
    assert not SP.kda_verify_rsplit()
    monkeypatch.setenv("GLM53_KDA_VERIFY_RSPLIT", "1")
    assert SP.kda_verify_rsplit()
    on = dict(pipe=True, flat=True)
    assert SP.kda_verify_rsplit_rows(8, 8, 64, **on) == 8  # the served 8 x 1 at TP 32: 8 groups x 8 column cores
    assert SP.kda_verify_rsplit_rows(4, 8, 64, **on) == 4  # the 4 x 3
    assert SP.kda_verify_rsplit_rows(1, 8, 64, **on) == SP.kda_verify_rsplit_rows(0, 8, 64, **on) == 1  # lone / plain
    for kw, msg in ((dict(pipe=True), "needs GLM53_KDA_VERIFY_PIPE=1 and GLM53_KDA_VERIFY_FLAT=1"),
                    (dict(rsplit=2, **on), "with GLM53_KDA_RSPLIT=2"),
                    (dict(prefetch=True, **on), "with GLM53_KDA_PREFETCH=1"),
                    (dict(n_cols=16, **on), "8 row groups x 16 column cores > 64 owner cores")):  # fmt: skip
        args = dict(kw)
        with expect_error(ValueError, msg):
            SP.kda_verify_rsplit_rows(8, args.pop("n_cols", 8), 64, **args)
    # KdaPre asks kda_verify_rsplit_rows before its verify's one-row-group assert: the knob with GLM53_KDA_RSPLIT > 1
    # is the ValueError above, not that AssertionError (kda_pre.py imports ttnn: read its text)
    with open(os.path.join(os.path.dirname(SP.KDIR), "kda_pre.py")) as fh:
        src = fh.read()
    assert src.index("self.vrsplit = kda_verify_rsplit_rows(") < src.index('"KDA_VERIFY: one row group"')
    # the hand-off chain the deferred write-backs rely on (kernels/mk/owner_dm0.cpp), asserted where MkLayer /
    # MkSparseLayer / MkStepB build it (kda_verify_rsplit_order_check) and where the TP wrappers route P6 through the
    # all-reduce lanes (kda_verify_rsplit_lanes_check, through tp8_layer._hooked_rsplit_check in all four owner
    # rewrites: the per-layer TP launches and tp_stack's layer_hooks, the stacks the served widths build), on the plans
    # of the served shapes: KdaPre.consumers() (its body from kda_pre.py; TP 32 = 2 heads x kda_pre spread 4 = 8 column
    # cores x G row groups, kda_rec spread 2 x G user groups), the o_proj readers' SEM_ON count and P6's wait. A mutated
    # count, a quiet kda_pre core or a consumer past the kda_rec cores fails
    import ast
    import types

    for name, fn, n in (("mk_layer.py", "kda_verify_rsplit_order_check", 1),
                        ("mk_sparse.py", "kda_verify_rsplit_order_check", 1),
                        ("mk_dense.py", "kda_verify_rsplit_order_check", 1),
                        ("tp8_layer.py", "kda_verify_rsplit_lanes_check", 1),  # in _hooked_rsplit_check
                        ("tp8_layer.py", "_hooked_rsplit_check", 2),  # its def + TPDenseKDALayer._hooked
                        ("tp8_sparse.py", "_hooked_rsplit_check", 1),  # TPSparseKDALayer._hooked_sparse
                        ("tp8_sparse.py", "kda_verify_rsplit_lanes_check", 0),
                        ("tp_stack.py", "_hooked_rsplit_check", 2),  # TPStack / TPSparseStack.layer_hook
                        ("tp_stack.py", "kda_verify_rsplit_lanes_check", 0)):  # fmt: skip
        with open(os.path.join(os.path.dirname(SP.KDIR), name)) as fh:
            assert fh.read().count(f"{fn}(") == n, (name, fn, n)
    # MkStepB refuses kda_rec_ugroups > 1: its o_proj readers wait for one user group's kda_rec cores
    with open(os.path.join(os.path.dirname(SP.KDIR), "mk_dense.py")) as fh:
        assert "assert self.rec is None or self.rec.ug == 1" in fh.read()
    tree = ast.parse(src)
    kp = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KdaPre")
    body = [n for n in kp.body if isinstance(n, ast.FunctionDef) and n.name == "consumers"]
    names = ("CONV_PER_CORE", "G_PER_CORE")
    lit = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
           if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in names}  # fmt: skip
    ns = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), "kda_pre.py", "exec"), ns)
    s_on, s_a, nr = 5, 6, 48  # (any ids / reader count)

    def plan(G, ug):  # -> (consumers, active kda_pre cores, kda_rec cores)
        pre = types.SimpleNamespace(heads=2, core_list=[None] * 64, n_cols=8, n_active=8 * G, rec_spread=2, rec_ug=ug,
                                    conv=lit["CONV_PER_CORE"] // 4, gpc=lit["G_PER_CORE"] // 4)  # fmt: skip
        return ns["consumers"](pre), 8 * G, 2 * 2 * ug

    for G in (8, 4):  # the 8 x 1 and the 4 x 3
        assert SP.kda_verify_rsplit_rows(G, 8, 64, **on) == G
        cons, n_pre, n_rec = plan(G, G)
        ok = dict(o_wait=(s_on, n_rec), o_signal=s_a, post_wait=(s_a, nr), readers=nr, sem_on=s_on, sem_a=s_a)
        SP.kda_verify_rsplit_order_check(cons, n_pre, n_rec, **ok)
        for cons_, n_rec_, kw, msg in (
            (cons, n_rec, dict(ok, o_wait=(s_on, n_rec - 1)), "o_proj"),  # the o_proj readers one kda_rec core early
            (cons, n_rec, dict(ok, o_wait=(s_on, n_rec // G)), "o_proj"),  # the count without the user groups
            (cons, n_rec, dict(ok, o_signal=s_on), "o_proj"),
            (cons, n_rec, dict(ok, post_wait=(s_a, nr - 1)), "P6 waits"),  # P6 one o_proj reader early
            ({**cons, n_pre - 1: []}, n_rec, ok, "signal no kda_rec core"),  # the last row group's last core quiet
            (cons, n_rec // 2, dict(ok, o_wait=(s_on, n_rec // 2)), "outside the kda_rec cores"),  # half the groups
        ):
            with expect_error(AssertionError, msg):
                SP.kda_verify_rsplit_order_check(cons_, n_pre, n_rec_, **kw)
    for mask in ((1 << 2) | (1 << 4), 1 << 2):  # tp8_layer.run_layer's o_proj + down all-reduces, tp8_sparse's o_proj
        SP.kda_verify_rsplit_lanes_check((s_a, 2), s_a, 2, nr, nr, mask)
    # P6 behind one of the 2 lanes, the lanes signalling another semaphore, a lane one o_proj reader early, o_proj off
    # the all-reduce
    for args, msg in ((((s_a, 1), s_a, 2, nr, nr, 1 << 2), "P6 waits"),
                      (((s_a, 2), s_on, 2, nr, nr, 1 << 2), "P6 waits"),
                      (((s_a, 2), s_a, 2, nr - 1, nr, 1 << 2), "producers"),
                      (((s_a, 2), s_a, 2, nr, nr, 1 << 4), "all-reduce")):  # fmt: skip
        with expect_error(AssertionError, msg):
            SP.kda_verify_rsplit_lanes_check(*args)
    monkeypatch.setenv("GLM53_KDA_VERIFY_RSPLIT", "2")
    with expect_error(ValueError, "GLM53_KDA_VERIFY_RSPLIT=2: 0 or 1"):
        SP.kda_verify_rsplit()
    monkeypatch.delenv("GLM53_KDA_VERIFY_RSPLIT")
    gen = torch.Generator().manual_seed(66)
    for p in (2051, 2052, 4095, 4096 + 127, 4096 + 128 + 3, 32767, 65535 - 128, 65535, 65535 + 129, 262143):
        keys = torch.randint(1, 1 << 31, ((p + 1) // 4,), generator=gen, dtype=torch.int64)
        g = torch.arange(int(keys.numel()))
        for q in (0, 1, 15, 31):
            mine = torch.nonzero((g // SP.POOL_PAGE) % 32 == q).reshape(-1)
            assert int(mine.numel()) == SP.n_closed_local(p, q, 32), (p, q)
            lq = (mine // SP.POOL_PAGE // 32) * SP.POOL_PAGE + mine % SP.POOL_PAGE
            for lanes in (1, 8):
                assert len(SP.lane_records(keys[mine], lq, 64, lanes)) == SP.agk_count(p, q), (p, q, lanes)


def test_rev68_agk_knob_and_layout(monkeypatch):
    """GLM53_DSA_SHARD_AGK: default off, the 8x4 only, 0 / 1 only; the kernels' AGK layout / fs_read.cpp's record format
    = the host mirrors; the busiest link-0 hop of one launch carries 7 + 3 x 8 blocks of t chunks: 6 pages each -> 2"""
    monkeypatch.delenv("GLM53_DSA_SHARD_AGK", raising=False)
    assert not SP.shard_agk(8)
    monkeypatch.setenv("GLM53_DSA_SHARD_AGK", "1")
    assert SP.shard_agk(8) and not SP.shard_agk(2)  # the pair / the 2x4 keep their AG formats
    monkeypatch.setenv("GLM53_DSA_SHARD_AGK", "2")
    with expect_error(ValueError, "GLM53_DSA_SHARD_AGK=2: 0 or 1"):
        SP.shard_agk(8)
    SP.agk_header_check()
    assert SP.AGK_PPC == 2 and SP.FSR["KP_CAND_MAX"] * 4 == SP.TB
    geo, T = SP.Geometry(8, 4), 16
    assert SP.agy_q_page(T, 3, 5, 15) == ((3 * T + 5) * 2, 15 * 128) and SP.agk_key_page(T, 3, 5) == (3 * T + 5) * 2 + 1
    hop = (geo.P - 1) + (geo.L - 1) * geo.P  # AG1's last column hop + AG2's last row hop (multicast lines)
    assert hop == 31
    assert hop * T * SP.AG32_PPC * SP.TB == 3 * hop * T * SP.AGK_PPC * SP.TB == 6094848  # 5.8 MB -> 1.9 MB at t 16


@pytest.mark.parametrize("t", [1, 2, 3, 4, 8, 16, 32])
def test_block_chunks_keep_pages(t):
    """GLM53_DSA_SHARD_AGB: AG1's packed pages land on AGK's page ids (agy_q_page / agk_key_page: no consumer change),
    every y_ag page once, one signal per block (its last token's pair); AG2's 8-page batches of the block chunk cover
    the same pages with one signal per block; the batch / signal counts per launch. GLM53_DSA_SHARD_RSB: the 8x4
    scatters' block chunks send every chip's page pairs in the knob-off order (RS1 early's order too) from the roots'
    rs1_page / rs2b_page chunks to the landing roots' reads of source block p, each landed page once, the chunk-end
    signal on each destination's last pair only; the staging CBs keep their bytes. GLM53_DSA_SHARD_RSNP (on RSB): the
    same lanes stage / send only the slices' data pages (fs_scatter_packets: fs_read.cpp + fs_send.cpp FS_SUBPC /
    FS_SUBD) -- every page goes from RSB's x page to RSB's y page, in RSB's order, all data pages and no pad page (odd t:
    the last slice's first pad page closes the last pair, as in RSB), the signal on each destination's last pair; the
    landed y equals RSB's (x's pads zero) and the bytes the landing roots read are identical; 9 / 10 and 3 / 4 of the
    bytes and packets at even t, the staging CB within RSB's bytes"""
    T, seen = t, {}
    for blk in range(32):
        sends = SP.agb_ag1_sends(T, blk)
        assert [pg for pg, _ in sends] == [SP.agk_key_page(T, blk, c) - 1 for c in range(T)]  # the pair starts
        assert all(SP.agy_q_page(T, blk, c, d)[0] == sends[c][0] for c in range(T) for d in (0, 15))
        assert [sig for _, sig in sends] == [False] * (T - 1) + [True]
        for pg, _ in sends:
            for k in range(SP.AGK_PPC):
                assert pg + k not in seen
                seen[pg + k] = blk
        yp = SP.AGK_PPC * T
        nb = 8 if yp % 8 == 0 else (4 if yp % 4 == 0 else 2)
        ag2 = SP.agb_ag2_sends(T, blk, nb)
        assert [pg for pg, _ in ag2] == [pg for pg, _ in sends] and [s_ for _, s_ in ag2] == [s_ for _, s_ in sends]
    assert sorted(seen) == list(range(32 * T * SP.AGK_PPC))
    # rev 83 AG2 split: the two lanes (ag2_split_lanes' chunk ranges through fs_read / fs_send's loop, fs_ag_lane_sends)
    # send exactly the one lane's page pairs (x = y: the bundle), each once, to the same y pages; every chunk's last
    # pair signals (ag2_split_gates' arr per source and lane); a lane range one chunk off repeats / drops pairs
    for p in range(4):  # the row positions = the columns' bundles
        one = SP.fs_ag_lane_sends(yp, nb, 0, 8, 8 * p, 8 * p)
        two = [SP.fs_ag_lane_sends(yp, nb, lo, cn, 8 * p, 8 * p) for lo, cn in SP.ag2_split_lanes(8)]
        assert sorted(two[0] + two[1]) == sorted(one) and not set(two[0]) & set(two[1])
        assert [(ys[0], sig) for _, ys, sig in one] == [
            v for b in range(8 * p, 8 * p + 8) for v in SP.agb_ag2_sends(T, b, nb)
        ]
        assert all(xs == ys for xs, ys, _ in one) and [sum(sg for *_, sg in v) for v in two] == [4, 4]
        assert (
            sum(sg for *_, sg in one) == SP.ag2_split_gates(8, split=False)["arr"] == 2 * SP.ag2_split_gates(8)["arr"]
        )
    assert SP.ag2_split_lanes(8) == [(0, 4), (4, 4)]
    for lo in (3, 5):  # off by one
        bad = SP.fs_ag_lane_sends(yp, nb, 0, 4, 0, 0) + SP.fs_ag_lane_sends(yp, nb, lo, 4 if lo == 3 else 3, 0, 0)
        assert sorted(bad) != sorted(SP.fs_ag_lane_sends(yp, nb, 0, 8, 0, 0))
    base, agb = SP.ag_stream_counts(t, agk=True), SP.ag_stream_counts(t, agk=True, agb=True, nb2=nb)
    assert (base["ag1_signals"], base["ag2_signals"], agb["ag1_signals"], agb["ag2_signals"]) == (t, 8 * t, 1, 8)
    assert agb["ag2_batches"] == 8 * SP.AGK_PPC * t // nb
    if t == 16:
        assert (base["ag1_batches"] + base["ag2_batches"], agb["ag1_batches"] + agb["ag2_batches"]) == (144, 48)
    g = SP.Geometry(8, 4)
    for name, axis, ppc, page in (("rs1", g.pair_axis, SP.RS2_PPC, SP.rs1_page),
                                  ("rs2", g.line_axis, SP.RS2B_PPC, SP.rs2b_page)):  # fmt: skip
        n, arg = g.axis_len(axis), {rsb: SP.rs_stream_args(t, rsb=rsb)[name] for rsb in (False, True)}
        for p in range(n):
            for first in (None, SP.rs1_early_first(p, 8)) if name == "rs1" else (None,):
                sends = {}
                for rsb, a in arg.items():
                    *_, dsts = SP.fs_scatter_block(p, n, a["rows"] // 32, first)
                    sends[rsb] = SP.fs_scatter_sends(a["rows"], a["width"], a["extra"], p, dsts)
                order = [q for q, _, _, _ in dsts]
                want = [(q, page(t, q, tok) + c, page(t, p, tok) + c) for q in order for tok in range(t)
                        for c in range(0, ppc, 2)]  # fmt: skip
                assert [s_[:3] for s_ in sends[False]] == [s_[:3] for s_ in sends[True]] == want
                assert len({(q, y) for q, _, y in want}) == len(want)  # every landed pair once
                # the chunk-end signal: knob off on every token's last pair, RSB on each destination's last pair
                assert [s_[3] for s_ in sends[False]] == [x % ppc == ppc - 2 for _, x, _ in want]
                assert [s_[3] for s_ in sends[True]] == [x == page(t, q, t - 1) + ppc - 2 for q, x, _ in want]
        off, on = SP.rs_stream_counts(t)[name], SP.rs_stream_counts(t, rsb=True)[name]
        assert (off["signals"], on["signals"]) == ((n - 1) * t, n - 1)  # chunk-end signals per source
        assert (off["wait_per_source"], on["wait_per_source"]) == (t, 1)  # the waiter's count per source lane
        assert on["packets"] == off["packets"] == (n - 1) * t * ppc // 2 and on["cb_bytes"] == off["cb_bytes"]
        assert on["batches"] == (off["batches"] // 2 if (name == "rs2" and t % 2 == 0) else off["batches"])
        # RSNP: the RSB lanes without the pad pages
        data = SP.RS1_DATA_PAGES if name == "rs1" else SP.RS2B_DATA_PAGES
        a_b, a_n = SP.rs_stream_args(t, rsb=True)[name], SP.rs_stream_args(t, rsb=True, rsnp=True)[name]
        assert (a_n["rows"], a_n["width"]) == (a_b["rows"], a_b["width"]) and a_n["extra"]["sub"] == (ppc, data)
        st_b, st_n = (SP.fs_stage(a["rows"], a["width"], a["extra"]) for a in (a_b, a_n))
        assert (
            st_n["spc"] == SP.rs_sent_pages(t, data) == t * data + (t * data) % 2
            and st_n["cb_bytes"] <= st_b["cb_bytes"]
        )
        for p in range(n):
            for first in (None, SP.rs1_early_first(p, 8)) if name == "rs1" else (None,):
                *_, dsts = SP.fs_scatter_block(p, n, 1, first)
                pk_b = SP.fs_scatter_packets(a_b["rows"], a_b["width"], a_b["extra"], p, dsts)
                pk_n = SP.fs_scatter_packets(a_n["rows"], a_n["width"], a_n["extra"], p, dsts)
                sends_b = SP.fs_scatter_sends(a_b["rows"], a_b["width"], a_b["extra"], p, dsts)
                assert [(q, xs[0], ys[0], sig) for q, xs, ys, sig in pk_b] == sends_b  # the two RSB ports agree
                assert all(xs[1] == xs[0] + 1 and ys[1] == ys[0] + 1 for _, xs, ys, _ in pk_b)
                pg_b = [(q, xs[j], ys[j]) for q, xs, ys, _ in pk_b for j in (0, 1)]
                pg_n = [(q, xs[j], ys[j]) for q, xs, ys, _ in pk_n for j in (0, 1)]
                fill = page(t, p, t - 1) + data if (t * data) % 2 else None  # odd t: the pair filler
                assert pg_n == [e for e in pg_b if e[2] % ppc < data or e[2] == fill]
                assert all(x_ - page(t, q, 0) == y_ - page(t, p, 0) for q, x_, y_ in pg_n)  # x page -> its RSB y page
                lastq = {q: i for i, (q, _, _, _) in enumerate(pk_n)}
                assert [sig for *_, sig in pk_n] == [i == lastq[q] for i, (q, _, _, _) in enumerate(pk_n)]
                # landing: random x data pages, zero pads (ttnn.zeros, never written by the roots); y zeros
                gen = torch.Generator().manual_seed(1000 * p + t)
                xv = torch.randint(1, 1 << 30, (n * t * ppc,), generator=gen)
                xv[torch.arange(n * t * ppc) % ppc >= data] = 0
                y_b, y_n = {}, {}
                for pg_, yd in ((pg_b, y_b), (pg_n, y_n)):
                    for q, x_, y_ in pg_:
                        yd[(q, y_)] = int(xv[x_])
                assert {k: v for k, v in y_b.items() if v} == {k: v for k, v in y_n.items() if v}  # y bit-identical
                for q, _, _, _ in dsts:  # the landing root of q reads [0, DT ob + ST pb) of block p's slices
                    for otb in (4096, 2048):
                        nbytes = SP.rs_slice_bytes(8 if name == "rs1" else 2, otb)
                        for tok in range(t):
                            for b in range(0, nbytes, 256):
                                y_ = page(t, p, tok) + b // SP.TB
                                assert y_n[(q, y_)] == y_b[(q, y_)] == int(xv[page(t, q, tok) + b // SP.TB])
        if name == "rs1":  # GLM53_DSA_SHARD_RS1_TSPLIT: rs1 / rs1a = the two spans of every block's staged pages
            ts, sp_ = SP.rs1_tsplit_args(t), SP.rs1_tsplit_spans(t)
            assert sp_[1][0] == 0 and sp_[1][1] + sp_[0][1] == SP.rs_sent_pages(t, data) == sp_[0][0] + sp_[0][1]
            assert abs(sp_[1][1] - sp_[0][1]) <= 2 and all(v % 2 == 0 for v in sp_[0] + sp_[1])
            got = {}
            for link, a_ in ts.items():
                st_ = SP.fs_stage(a_["rows"], a_["width"], a_["extra"])
                assert (
                    st_["spc"] == sp_[link][1] and st_["spc"] % st_["nb"] == 0 and st_["cb_bytes"] <= st_b["cb_bytes"]
                )
            for p in range(n):
                for first in (None, SP.rs1_early_first(p, 8)):
                    *_, dsts = SP.fs_scatter_block(p, n, 1, first)
                    pk_n = SP.fs_scatter_packets(a_n["rows"], a_n["width"], a_n["extra"], p, dsts)
                    halves = {link: SP.fs_scatter_packets(a_["rows"], a_["width"], a_["extra"], p, dsts)
                              for link, a_ in ts.items()}  # fmt: skip
                    pages = {
                        link: [(q, xs[j], ys[j]) for q, xs, ys, _ in pk for j in (0, 1)] for link, pk in halves.items()
                    }
                    want = [(q, xs[j], ys[j]) for q, xs, ys, _ in pk_n for j in (0, 1)]
                    # every RSNP page exactly once over the two halves, each half in the RSNP order
                    assert sorted(pages[1] + pages[0]) == sorted(want) and len(set(pages[1]) & set(pages[0])) == 0
                    for link, pg in pages.items():
                        assert pg == [e for e in want if e in set(pg)], (t, p, link)
                    for link, pk in halves.items():  # one chunk-end signal per destination: the half's last pair
                        lastq = {q: i for i, (q, _, _, _) in enumerate(pk)}
                        assert [sig for *_, sig in pk] == [i == lastq[q] for i, (q, _, _, _) in enumerate(pk)]
                        assert sorted(lastq) == sorted(q for q, _, _, _ in dsts)  # every destination on both lanes
                        got.setdefault(link, {}).setdefault(p, sorted(lastq))
            for link in (0, 1):  # each receiver's waiter on each lane: one half-chunk from every other source
                for q in range(n):
                    assert sorted(p for p in range(n) if q in got[link][p]) == [p for p in range(n) if p != q]
        c_n = SP.rs_stream_counts(t, rsb=True, rsnp=True)[name]
        assert (c_n["signals"], c_n["wait_per_source"]) == (on["signals"], on["wait_per_source"]) == (n - 1, 1)
        assert c_n["packets"] * 2 == c_n["bytes"] // SP.TB == (n - 1) * SP.rs_sent_pages(t, data)
        if t % 2 == 0:  # 9 / 10 (RS1), 3 / 4 (RS2) of RSB's bytes, packets and middle-link bytes
            assert c_n["bytes"] * ppc == on["bytes"] * data and c_n["packets"] * ppc == on["packets"] * data
            assert c_n["mid_bytes"] * ppc == on["mid_bytes"] * data
    if t == 16:  # per source and launch: 112 + 48 chunk-end signals -> 7 + 3; RS2 48 -> 24 batches
        c0, c1 = SP.rs_stream_counts(16), SP.rs_stream_counts(16, rsb=True)
        assert [c0[k]["signals"] for k in c0] == [112, 48] and [c1[k]["signals"] for k in c1] == [7, 3]
        assert (c0["rs2"]["batches"], c1["rs2"]["batches"]) == (48, 24)
        assert [c1[k]["cb_bytes"] for k in c1] == [c0[k]["cb_bytes"] for k in c0] == [81920, 32768]
        # RSNP at t 16, per source and launch: RS1 560 -> 504 packets (84 batches of 12 in 3 slots), RS2 96 -> 72 (18
        # of 8); the column's middle link 5.0 -> 4.5 MiB per direction, the row's 512 -> 384 KiB; signals stay 7 + 3
        c2 = SP.rs_stream_counts(16, rsb=True, rsnp=True)
        assert [(c1[k]["packets"], c2[k]["packets"]) for k in c1] == [(560, 504), (96, 72)]
        assert [(c1[k]["batches"], c2[k]["batches"]) for k in c1] == [(112, 84), (24, 18)]
        assert [(c1[k]["mid_bytes"], c2[k]["mid_bytes"]) for k in c1] == [(5242880, 4718592), (524288, 393216)]
        assert [c2[k]["signals"] for k in c2] == [7, 3] and [c2[k]["cb_bytes"] for k in c2] == [73728, 32768]


@pytest.mark.parametrize("t", [1, 2, 3, 4, 8, 16, 32])
def test_block_audits(t):
    """tt/tp_dsa_shard.py's per-chip block audit for AG1 / AG2 (shard_plan.audit_ag_blocks: the streams' blocks from
    ag_stream_args via FabricStreamAG._block's arithmetic vs Geometry.block) passes for rev 65 / AGK / AGB on all 32
    chips; asking the plan without agb reproduces ad057da04d8's device-build failure (chip (0, 1) ag1 dst 8 vs 16 t).
    The same for RS1 / RS2 (audit_rs_blocks: FabricStreamScatter._block / _dsts from rs_stream_args) with RSB and RS1
    early on and off; a plan without rsb under RSB streams fails the audit (chip (0, 0) rs1's bases q vs q t)"""
    geo = SP.Geometry(8, 4)
    for agk, agb in ((False, False), (True, False), (True, True)):
        SP.audit_ag_blocks(geo, t, agk=agk, agb=agb)
        a = SP.ag_stream_args(t, agk=agk, agb=agb)
        st = geo.streams(t, agk=agk, agb=agb)
        assert (st["ag1"]["chunks"], st["ag2"]["chunks"]) == (a["ag1"]["rows"] // 32, a["ag2"]["rows"] // 32)
        assert st["ag2"]["chunks"] == geo.P * st["ag1"]["chunks"]
        # every block's pages: 32 blocks x (chunks x width / 32) = the format's pages per token x t
        assert st["ag1"]["chunks"] * st["ag1"]["width"] // 32 == (SP.AGK_PPC if agk else SP.AG32_PPC) * t
        assert geo.holders(0, 1, t) and geo.header_budget(0, 1, t)  # (links / headers: independent of the chunks)
    if t > 1:
        bad = f"chip (0, 1) stream ag1: blocks {{'p': 0, 'src': 0, 'dst': 8, 'local': True, 'up': 7, 'dn': 0, 'dsts': []}} differ from the plan {{'p': 0, 'src': 0, 'dst': {8 * t},"
        with expect_error(ValueError, re.escape(bad)):
            SP.audit_ag_blocks(geo, t, agk=True, agb=True, plan_knobs=dict(agk=True, agb=False))
    for rsb in (False, True):
        for early in (False, True):
            SP.audit_rs_blocks(geo, t, rsb=rsb, rs1_early=early)
            SP.audit_rs_blocks(geo, t, rsb=rsb, rs1_early=early, rs1s=True)  # rev 76: rs1 / rs1a halves
            SP.audit_rs_blocks(geo, t, rsb=rsb, rs1_early=early, rs1s=True, rs1t=True)  # RS1_TSPLIT: every destination
        a, st = SP.rs_stream_args(t, rsb=rsb), geo.streams(t, rsb=rsb)
        for name, ppc in (("rs1", SP.RS2_PPC), ("rs2", SP.RS2B_PPC)):
            assert (st[name]["chunks"], st[name]["width"]) == (a[name]["rows"] // 32, a[name]["width"])
            assert st[name]["chunks"] * st[name]["width"] // 32 == ppc * t  # a destination block: t slices
        assert geo.holders(0, 1, t) == geo.holders(0, 1, 1) and geo.header_budget(0, 1, t) == geo.header_budget(0, 1, 1)
    a, an = SP.rs_stream_args(t, rsb=True), SP.rs_stream_args(t, rsb=True, rsnp=True)  # RSNP: RSB's rows / width
    assert all((an[k]["rows"], an[k]["width"]) == (a[k]["rows"], a[k]["width"]) for k in a)  # -> RSB's blocks / audit
    if t > 1:
        bad = "chip (0, 0) stream rs1: blocks {'p': 0, 'src': None, 'dst': 0, 'local': False, 'up': 7, 'dn': 0, 'dsts': [(1, 1, 0, 1),"
        with expect_error(ValueError, re.escape(bad) + f".*'dsts': \\[\\(1, {t}, 0, 1\\),"):
            SP.audit_rs_blocks(geo, t, rsb=True, plan_knobs=dict(rsb=False))
    with expect_error(AssertionError, "RSB: the 8x4 scatters"):
        SP.Geometry(2, 4).streams(t, rsb=True)


def test_agb_knob(monkeypatch):
    """GLM53_DSA_SHARD_AGB: default off, the 8x4 only, only on top of GLM53_DSA_SHARD_AGK"""
    for k in ("GLM53_DSA_SHARD_AGK", "GLM53_DSA_SHARD_AGB"):
        monkeypatch.delenv(k, raising=False)
    assert not SP.shard_agb(8)
    monkeypatch.setenv("GLM53_DSA_SHARD_AGB", "1")
    with expect_error(ValueError, "GLM53_DSA_SHARD_AGB=1 needs GLM53_DSA_SHARD_AGK=1"):
        SP.shard_agb(8)
    monkeypatch.setenv("GLM53_DSA_SHARD_AGK", "1")
    assert SP.shard_agb(8) and not SP.shard_agb(2)


# ------------------------------------------------------------------ the shard tail knobs compose; the 8x4 defaults
KNOB_ENV = {
    "comb": "GLM53_DSA_SHARD_COMB",
    "rs1_early": "GLM53_DSA_SHARD_RS1_EARLY",
    "agk": "GLM53_DSA_SHARD_AGK",
    "agb": "GLM53_DSA_SHARD_AGB",
    "rsb": "GLM53_DSA_SHARD_RSB",
    "rsnp": "GLM53_DSA_SHARD_RSNP",
}


def _knob_env(monkeypatch, on: dict) -> None:
    """exactly the knobs of `on` set to 1, the others absent"""
    for k, var in KNOB_ENV.items():
        if on.get(k):
            monkeypatch.setenv(var, "1")
        else:
            monkeypatch.delenv(var, raising=False)


@pytest.mark.parametrize("t", [1, 4, 16])
@pytest.mark.parametrize("bits", range(1 << len(KNOB_ENV)))
def test_shard_knobs_compose(monkeypatch, bits, t):
    """every subset of COMB / RS1_EARLY / AGK / AGB / RSB / RSNP: each flag reads its own variable only (the 8x4 only;
    AGB without AGK and RSNP without RSB are refused), and every chip's stream plan takes RS1_EARLY's destination order,
    AGK / AGB's AG format and RSB's scatter chunks independently -- RS1 early reorders the column scatter's destinations
    and nothing else, the AG blocks follow the AG knobs only, the scatters' chunk bases follow RSB only (RSNP keeps
    RSB's rows / width: only the lanes' staged pages change), the streams' blocks == the plan's (audit_ag_blocks /
    audit_rs_blocks), link holders / packet headers are the knob-off plan's; AGK's key-packed y_ag keeps every page once
    and the q pieces where the merge / ix_dm1 read them"""
    on = {k: bool(bits >> i & 1) for i, k in enumerate(KNOB_ENV)}
    _knob_env(monkeypatch, on)
    if on["agb"] and not on["agk"]:
        with expect_error(ValueError, "GLM53_DSA_SHARD_AGB=1 needs GLM53_DSA_SHARD_AGK=1"):
            SP.shard_agb(8)
        return
    if on["rsnp"] and not on["rsb"]:
        with expect_error(ValueError, "GLM53_DSA_SHARD_RSNP=1 needs GLM53_DSA_SHARD_RSB=1"):
            SP.shard_rsnp(8)
        return
    got = dict(comb=SP.shard_comb(8), rs1_early=SP.shard_rs1_early(8), agk=SP.shard_agk(8), agb=SP.shard_agb(8),
               rsb=SP.shard_rsb(8), rsnp=SP.shard_rsnp(8))  # fmt: skip
    assert got == on
    assert not (SP.shard_comb(2) or SP.shard_rs1_early(2) or SP.shard_agk(2) or SP.shard_agb(2) or SP.shard_rsb(2))
    assert not SP.shard_rsnp(2)
    a, a0 = SP.rs_stream_args(t, rsb=on["rsb"], rsnp=on["rsnp"]), SP.rs_stream_args(t, rsb=on["rsb"])
    assert all((a[k]["rows"], a[k]["width"]) == (a0[k]["rows"], a0[k]["width"]) for k in a)
    assert all(("sub" in a[k]["extra"]) == on["rsnp"] for k in a)
    g, early, ag, rs = SP.Geometry(8, 4), on["rs1_early"], dict(agk=on["agk"], agb=on["agb"]), dict(rsb=on["rsb"])
    SP.audit_ag_blocks(g, t, **ag)
    SP.audit_rs_blocks(g, t, rs1_early=early, **rs)
    for r in range(8):
        for c in range(4):
            SP.audit_links(g.holders(r, c, t))
            SP.audit_headers(g.header_budget(r, c, t))
            for name in ("ag1", "ag2"):
                assert g.block(name, t, r, c, rs1_early=early, **ag, **rs) == g.block(name, t, r, c, **ag)
            assert g.block("rs2", t, r, c, rs1_early=early, **ag, **rs) == g.block("rs2", t, r, c, **rs)
            b, b0 = g.block("rs1", t, r, c, rs1_early=early, **ag, **rs), g.block("rs1", t, r, c, **rs)
            assert sorted(b["dsts"]) == sorted(b0["dsts"])
            assert {k: v for k, v in b.items() if k != "dsts"} == {k: v for k, v in b0.items() if k != "dsts"}
            assert [d[0] for d in b["dsts"][:4]] == SP.rs1_early_first(r, 8) if early else b["dsts"] == b0["dsts"]
            for name in ("rs1", "rs2"):  # RSB: the chunk bases count blocks (the knob-off's divided by t)
                k1, k0 = g.block(name, t, r, c, **rs), g.block(name, t, r, c)
                m = t if on["rsb"] else 1
                assert k1["dst"] * m == k0["dst"] and [(q, s_ * m, d, h) for q, s_, d, h in k1["dsts"]] == k0["dsts"]
    if on["agk"]:  # the packed y_ag: 32 blocks x t tokens x AGK_PPC pages, each page once; q pieces in page 0
        pages = {SP.agk_key_page(t, blk, tok) for blk in range(32) for tok in range(t)}
        pages |= {SP.agy_q_page(t, blk, tok, d)[0] for blk in range(32) for tok in range(t) for d in (0, 15)}
        assert sorted(pages) == list(range(32 * t * SP.AGK_PPC))


def _protect_env(monkeypatch, keys) -> None:
    """keys absent, and restored (absent or not) after the test: galaxy_defaults.apply writes os.environ directly"""
    for k in keys:
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)


def test_galaxy_defaults_shard_tail(monkeypatch):
    """tt/galaxy_defaults.py: the 8x4 default turns on AGK, AGB, RS1_EARLY, RSB, R8 and RSNP (validated: 4 K x 16
    bit-identical to knob-off over 3 runs; 32 K x 4 ids identical), the fused prefill mHC mix and COMB (2026-11-18:
    not bitwise -- ids move at near-ties -- gated on tau / coherence and the served 1 M / AgentX rows); an
    explicit environment value wins (an explicit AGK=0 drops the AGB default with it, an explicit RSB=0 the RSNP
    default, an explicit RS1_SPLIT=0 / RSB=0 / RSNP=0 the RS1_TSPLIT default, an explicit MFAST=0 (or R8 / AGK / PREFILTER
    = 0) the MSPLIT default, an explicit GLM53_MLA_ATT_OBF16=1 the COMB default, an explicit RS1_EARLY / RS1_SPLIT /
    RS1_TSPLIT = 0 (or RSB / RSNP = 0, through TSPLIT) the RS1_PIPE default, an explicit KDA_VERIFY_PIPE / FLAT = 0,
    GLM53_KDA_RSPLIT > 1 or GLM53_KDA_PREFETCH=1 (or any of them in a KDA kind's GLM53_STACK_KNOB_SET entry) the
    KDA_VERIFY_RSPLIT default, PIPE = 0 the FLAT one, an explicit AGK / AGB = 0, GLM53_FS_ROW_BARRIER != 1 or
    GLM53_DSA_DENSE_WINDOW=1 (also as a GLM53_STACK_KNOB_SET entry of any kind) the AG2_SPLIT default, an explicit
    AGK / AGB = 0 or an AG2_SPLIT that is not 1 (the same ways) the AG1_OWNERPACK default, an explicit SEL2 / R8 = 0
    the REXIT default); the speculative verify's
    step cuts and its kda_rec value split
    (GLM53_REC_SPLIT_VERIFY: no default is a GLM53_SPEC_* name, so apply_spec's speculative defaults still follow
    apply); the 1 M prefill window ladder; other meshes get nothing"""
    import os

    from models.autoports.zai_org_glm_5_3_flash.tt import galaxy_defaults as GD

    assert GD.KNOBS["GLM53_DSA_SHARD_AGK"] == "1"
    # rev 85: the verify's index lanes without the baton on by default; mk_mla.py swaps the define and the rev
    assert GD.KNOBS["GLM53_MLA_DSA_NOBATON"] == "1"
    assert GD.KNOBS["GLM53_MKX_XROWS_COAL"] == "1"
    assert GD.KNOBS["GLM53_DSA_SHARD_RS1_EARLY"] == "1" and GD.KNOBS["GLM53_DSA_SHARD_AGB"] == "1"
    assert GD.KNOBS["GLM53_DSA_SHARD_COMB"] == "1" and "GLM53_MLA_ATT_OBF16" not in GD.KNOBS
    assert GD.KNOBS["GLM53_DSA_SHARD_RSB"] == "1" and GD.KNOBS["GLM53_DSA_SHARD_R8"] == "1"
    assert GD.KNOBS["GLM53_DSA_SHARD_RSNP"] == "1"
    assert GD.KNOBS["GLM53_DSA_SHARD_LOCAL_ALL"] == "1"
    assert GD.KNOBS["GLM53_DSA_SHARD_SEL2"] == "1" and GD.KNOBS["GLM53_DSA_SHARD_REXIT"] == "1"  # (rev 86 on SEL2)
    # rev 75 / 76 (6e2be954194): the exact merge pre-filter and RS1 over both fabric links
    assert GD.KNOBS["GLM53_DSA_SHARD_PREFILTER"] == "1" and GD.KNOBS["GLM53_DSA_SHARD_RS1_SPLIT"] == "1"
    # the speculative verify's step cuts (abd539b80fc) and the 1 M window ladder (6c9e3c29f0b / 8bf49e5cddb)
    assert GD.KNOBS["GLM53_MLA_DSA_BATON_GROUPS"] == "1" and GD.KNOBS["GLM53_MK_READER_PLACE"] == "row"
    assert GD.KNOBS["GLM53_KDA_VERIFY_PIPE"] == "1" and GD.KNOBS["GLM53_REC_SPLIT_VERIFY"] == "2"
    assert not [k for k in GD.KNOBS if k.startswith("GLM53_SPEC_")]
    ladder_1m = "32768,65536,98304,131072,196608,262144,524288,786432,1048576"
    assert GD.SPARSE_T[1 << 20] == GD.sparse_t(1 << 20) == ladder_1m
    assert all(
        GD.KNOBS[k] == "1"
        for k in ("GLM53_DSA_POOL_BORROW", "GLM53_STACK_DEFER", "GLM53_MK_MOE_DEFER_INV", "GLM53_MHC_MS1")
    )
    assert GD.KNOBS["GLM53_PF_MHC_POST"] == "fused"
    assert GD.KNOBS["GLM53_PF_MOE_KB"] == "808" and "GLM53_PF_MOE_FID" not in GD.KNOBS
    assert all(
        GD.KNOBS[k] == "1"
        for k in (
            "GLM53_PF_MOE_XGATHER",
            "GLM53_PF_MOE_V2",
            "GLM53_PF_MOE_RM_SKIP",
            "GLM53_PF_MOE_PADMASK",
            "GLM53_PF_MOE_XFFN_VALID",
            "GLM53_PF_MOE_XFFN_SNAKE",
        )
    )
    keys = list(GD.KNOBS) + ["GLM53_MODEL_TRACE_MB", "GLM53_PF_SPARSE_T", "GLM53_PREFILL_BUCKETS"]
    keys += [v for v in KNOB_ENV.values() if v not in keys] + ["GLM53_DSA_SHARD_AGB", "GLM53_MLA_ATT_OBF16"]
    keys += ["GLM53_KDA_RSPLIT", "GLM53_KDA_PREFETCH", "GLM53_STACK_KNOB_SET"]  # (drop the KDA_VERIFY_RSPLIT default)
    keys += ["GLM53_FS_ROW_BARRIER", "GLM53_DSA_DENSE_WINDOW"]  # (drop the AG2_SPLIT default)
    _protect_env(monkeypatch, keys)
    assert GD.apply((2, 4), 4096) == {} and not SP.shard_agk(8)
    got = GD.apply((8, 4), 4096, 4096)
    assert got["GLM53_DSA_SHARD_AGK"] == got["GLM53_DSA_SHARD_AGB"] == got["GLM53_DSA_SHARD_RS1_EARLY"] == "1"
    assert (
        SP.shard_agk(8)
        and SP.shard_agb(8)
        and SP.shard_rs1_early(8)
        and SP.shard_comb(8)
        and got["GLM53_DSA_SHARD_COMB"] == "1"
    )
    assert got["GLM53_DSA_SHARD_RSB"] == "1" and SP.shard_rsb(8)
    assert got["GLM53_DSA_SHARD_R8"] == "1" and SP.shard_r8(8)
    assert got["GLM53_DSA_SHARD_RSNP"] == "1" and SP.shard_rsnp(8)
    assert got["GLM53_DSA_SHARD_LOCAL_ALL"] == "1" and SP.shard_local_all(8)
    assert got["GLM53_DSA_SHARD_SEL2"] == "1" and SP.shard_sel2(8)
    assert got["GLM53_DSA_SHARD_PREFILTER"] == "1" and SP.shard_prefilter(8)
    assert got["GLM53_DSA_SHARD_RS1_SPLIT"] == "1" and SP.shard_rs1_split(8)
    assert not SP.shard_prefilter(2) and not SP.shard_rs1_split(2)  # (the pair / the 2x4 never take them)
    # GLM53_DSA_SHARD_RS1_TSPLIT: a galaxy default on RS1_SPLIT + RSNP
    assert GD.KNOBS["GLM53_DSA_SHARD_RS1_TSPLIT"] == got["GLM53_DSA_SHARD_RS1_TSPLIT"] == "1"
    assert SP.shard_rs1_tsplit(8, SP.shard_rs1_split(8), SP.shard_rsnp(8)) and not SP.shard_rs1_tsplit(2, False, False)
    # rev 77 GLM53_DSA_SHARD_MFAST: a galaxy default; needs R8 + AGK + PREFILTER; the define names the kernels and
    # mk_mla.py carry (a renamed define would silently build knob-off)
    assert GD.KNOBS["GLM53_DSA_SHARD_MFAST"] == got["GLM53_DSA_SHARD_MFAST"] == "1" and SP.shard_mfast(8)
    monkeypatch.delenv("GLM53_DSA_SHARD_MFAST", raising=False)
    assert not SP.shard_mfast(8)
    monkeypatch.setenv("GLM53_DSA_SHARD_MFAST", "1")
    assert SP.shard_mfast(8, r8=True, agk=True, prefilter=True) and not SP.shard_mfast(2, False, False, False)
    for need in (dict(r8=False), dict(agk=False), dict(prefilter=False)):
        with expect_error(ValueError, "GLM53_DSA_SHARD_MFAST=1 needs"):
            SP.shard_mfast(8, **need)
    monkeypatch.delenv("GLM53_DSA_SHARD_MFAST")
    # rev 81 GLM53_DSA_SHARD_MSPLIT: off by default, a galaxy default on MFAST; KPH 2 / 4 builds only (rev 81 + the define
    # = CB_AKEY's index there; KPH 1 keeps rev 77; any other KPH refused before the JIT)
    assert GD.KNOBS["GLM53_DSA_SHARD_MSPLIT"] == got["GLM53_DSA_SHARD_MSPLIT"] == "1" and SP.shard_msplit(8)
    monkeypatch.delenv("GLM53_DSA_SHARD_MSPLIT", raising=False)
    assert not SP.shard_msplit(8)  # (the raw default)
    monkeypatch.setenv("GLM53_DSA_SHARD_MSPLIT", "1")
    assert SP.shard_msplit(8, mfast=True) and not SP.shard_msplit(2, mfast=False)
    with expect_error(ValueError, "GLM53_DSA_SHARD_MSPLIT=1 needs"):
        SP.shard_msplit(8, mfast=False)
    monkeypatch.delenv("GLM53_DSA_SHARD_MSPLIT")
    assert SP.MSPLIT_REV == 81 and SP.MSPLIT_KPH == (2, 4)
    for kph in (2, 4):
        assert SP.msplit_build(dict(msplit=True, kph=kph))
        assert SP.msplit_defines(dict(msplit=True, kph=kph), 59) == [("MLA_DSA_SHARD_MSPLIT", "59")]
        assert (
            not SP.msplit_build(dict(msplit=False, kph=kph))
            and SP.msplit_defines(dict(msplit=False, kph=kph), 59) == []
        )
    assert not SP.msplit_build(dict(msplit=True, kph=1)) and SP.msplit_defines(dict(msplit=True, kph=1), 59) == []
    assert not SP.msplit_build(None) and not SP.msplit_build({})
    for kph in (3, 8, 16):
        with expect_error(ValueError, "GLM53_DSA_SHARD_MSPLIT=1 supports KPH"):
            SP.msplit_build(dict(msplit=True, kph=kph))
    kd = os.path.join(SP.KDIR, "mla")
    for f, names in (
        ("att_dsa_shard_dm1.cpp", ("MLA_DSA_SHARD_MFAST", "pf_kth_fast", "pf_keep", "r8_hist_lean", "r8_unbin")),
        ("dsa_shard.hpp", ("MLA_DSA_SHARD_MFAST", "pf_kth_fast", "pf_keep", "r8_hist_lean", "r8_unbin")),
        ("att_dsa_shard_dm1.cpp", ("MLA_DSA_SHARD_MSPLIT", "pf_kth_bm", "pf_keep_bm", "MS_W_KDONE", "MS_W_SDONE")),
        ("att_dsa_shard_dm0.cpp", ("MLA_DSA_SHARD_MSPLIT", "pf_kth_bm", "pf_keep_bm", "merge_mstg", "MS_W_L")),
        ("dsa_shard.hpp", ("MLA_DSA_SHARD_MSPLIT", "pf_kth_bm", "pf_keep_bm", "merge_mstg", "MS_BMAX_OFF")),
    ):
        with open(os.path.join(kd, f)) as fh:
            src = fh.read()
        assert all(nm in src for nm in names), (f, names)
    with open(os.path.join(os.path.dirname(SP.KDIR), "mk_mla.py")) as fh:
        src = fh.read()
    assert '("MLA_DSA_SHARD_MFAST", "1")' in src and "MLA_REV_MFAST = 77" in src
    assert "MLA_REV_IX_NOBATON = 85" in src
    assert 'os.environ.get("GLM53_MLA_DSA_NOBATON", "0") == "1"' in src  # the knob name the build reads
    assert '("MLA_DSA_ONE_SLOT_NOBATON" if nobaton else "MLA_DSA_ONE_SLOT_BATON", "1")' in src
    # the one-tile round 1 at every width it fits (mhc_pre.ms1_on): the cap defaults to MS1_T_MAX = 16, is not a galaxy
    # knob, and a debug build keeps the (M, S) pair
    assert "GLM53_MHC_MS1_TMAX" not in GD.KNOBS
    with open(os.path.join(os.path.dirname(SP.KDIR), "mhc_pre.py")) as fh:
        mhc_src = fh.read()
    assert "MS1_T_MAX = 16" in mhc_src and 'os.environ.get("GLM53_MHC_MS1_TMAX", str(MS1_T_MAX))' in mhc_src
    assert "t <= tmax and not debug" in mhc_src
    # rev 81: mk_mla.py's rev and define come from msplit_build / msplit_defines with CB_AKEY (index 59, one page)
    assert (
        "MLA_REV_MSPLIT = 81" in src
        and "SP.msplit_build(shard)" in src
        and 'SP.msplit_defines(shard, DCB["AKEY"])' in src
    )
    assert (
        "AKEY=59)" in src
        and "AKEY_PAGES = 1 " in src
        and "_akey_bytes(dsa_keys, dsa_cand, shard_t, shard_tl, shard_kph), AKEY_PAGES)" in src
    )
    assert got["GLM53_MLA_DSA_BATON_GROUPS"] == got["GLM53_KDA_VERIFY_PIPE"] == "1"
    assert got["GLM53_MLA_DSA_NOBATON"] == "1"  # rev 85, applied (not only listed)
    # rev 86: REXIT applied and read by the shard builds. It rides on SEL2 + R8: a value that is not 1 -- the
    # environment's, or a GLM53_STACK_KNOB_SET entry of any kind ("K=-": the reader's 0) -- drops it; 1s keep it
    rxk = "GLM53_DSA_SHARD_REXIT"
    assert got[rxk] == "1" and SP.shard_rexit(8, SP.shard_sel2(8, SP.shard_r8(8)))
    for k, v, keep in (
        ("GLM53_DSA_SHARD_SEL2", "0", False),
        ("GLM53_DSA_SHARD_R8", "0", False),
        ("GLM53_DSA_SHARD_SEL2", "1", True),
        ("GLM53_STACK_KNOB_SET", "s:GLM53_DSA_SHARD_SEL2=0", False),
        ("GLM53_STACK_KNOB_SET", "d:GLM53_MK_OPT=O3;a:GLM53_DSA_SHARD_R8=-", False),
        ("GLM53_STACK_KNOB_SET", "d:GLM53_DSA_SHARD_SEL2=1", True),
    ):
        for d in (rxk, "GLM53_DSA_SHARD_SEL2", "GLM53_DSA_SHARD_R8", "GLM53_STACK_KNOB_SET", "GLM53_MK_OPT"):
            monkeypatch.delenv(d, raising=False)
        monkeypatch.setenv(k, v)
        assert (rxk in GD.apply((8, 4), 4096, 4096)) == keep, (k, v)
    for d in ("GLM53_STACK_KNOB_SET", "GLM53_MK_OPT"):
        monkeypatch.delenv(d, raising=False)
    for k in (rxk, "GLM53_DSA_SHARD_SEL2", "GLM53_DSA_SHARD_R8"):
        monkeypatch.setenv(k, "1")
    assert got["GLM53_MK_READER_PLACE"] == "row" and got["GLM53_REC_SPLIT_VERIFY"] == "2"
    # the bitwise decode-step knobs and their readers: SP.accept_batch / head_select_fast / kda_verify_flat, and
    # mhc_pre.py's MSG_TRIM env read + define (a misspelled name would build knob-off silently)
    for k in ("GLM53_MHC_MSG_TRIM", "GLM53_ACCEPT_BATCH", "GLM53_HEAD_SELECT_FAST", "GLM53_KDA_VERIFY_FLAT"):
        assert GD.KNOBS[k] == got[k] == "1", k
    assert SP.accept_batch() and SP.head_select_fast() and SP.kda_verify_flat()
    assert 'os.environ.get("GLM53_MHC_MSG_TRIM") == "1"' in mhc_src and '("MHC_MSG_TRIM", "1")' in mhc_src
    # GLM53_KDA_VERIFY_RSPLIT: a default on PIPE + FLAT; its reader sees it, and with the applied environment read as
    # KdaPre reads it the verify-groups widths engage it (8 x 1 / 4 x 3 at TP 32: G row groups x 8 column cores)
    assert GD.KNOBS["GLM53_KDA_VERIFY_RSPLIT"] == got["GLM53_KDA_VERIFY_RSPLIT"] == "1" and SP.kda_verify_rsplit()
    kp = dict(
        rsplit=int(os.environ.get("GLM53_KDA_RSPLIT", "1")),
        pipe=os.environ.get("GLM53_KDA_VERIFY_PIPE", "0") == "1",
        flat=SP.kda_verify_flat(),
        prefetch=os.environ.get("GLM53_KDA_PREFETCH") == "1",
    )
    assert SP.kda_verify_rsplit_rows(8, 8, 64, **kp) == 8 and SP.kda_verify_rsplit_rows(4, 8, 64, **kp) == 4
    # FLAT rides on PIPE: an explicit PIPE=0 drops the FLAT default (the others stay), and RSPLIT's (on FLAT) with it
    monkeypatch.setenv("GLM53_KDA_VERIFY_PIPE", "0")
    monkeypatch.delenv("GLM53_KDA_VERIFY_FLAT", raising=False)
    monkeypatch.delenv("GLM53_KDA_VERIFY_RSPLIT", raising=False)
    got_np = GD.apply((8, 4), 4096, 4096)
    assert "GLM53_KDA_VERIFY_FLAT" not in got_np and not SP.kda_verify_flat()
    assert "GLM53_KDA_VERIFY_RSPLIT" not in got_np and not SP.kda_verify_rsplit()
    monkeypatch.delenv("GLM53_KDA_VERIFY_PIPE")
    # the other values the build refuses RSPLIT with (SP.kda_verify_rsplit_rows) drop its default: an explicit FLAT=0,
    # GLM53_KDA_RSPLIT > 1, GLM53_KDA_PREFETCH=1, or either of the last two in a dense_kda / sparse_kda
    # GLM53_STACK_KNOB_SET entry (stack_model.set_knobs pops both per-kind knobs and sets those); the knob-off values,
    # a sparse_dsa entry and a dropped (K=-) entry keep it
    for k, v, drop in (
        ("GLM53_KDA_VERIFY_FLAT", "0", True),
        ("GLM53_KDA_RSPLIT", "2", True),
        ("GLM53_KDA_PREFETCH", "1", True),
        ("GLM53_STACK_KNOB_SET", "s:GLM53_KDA_PREFETCH=1", True),
        ("GLM53_STACK_KNOB_SET", "d:GLM53_MK_OPT=O3;d:GLM53_KDA_RSPLIT=2", True),
        ("GLM53_KDA_RSPLIT", "1", False),
        ("GLM53_KDA_PREFETCH", "0", False),
        ("GLM53_STACK_KNOB_SET", "a:GLM53_KDA_PREFETCH=1,s:GLM53_KDA_RSPLIT=-", False),
    ):
        monkeypatch.setenv("GLM53_KDA_VERIFY_PIPE", "1")
        monkeypatch.setenv("GLM53_KDA_VERIFY_FLAT", "1")
        monkeypatch.delenv("GLM53_KDA_VERIFY_RSPLIT", raising=False)
        monkeypatch.setenv(k, v)
        assert ("GLM53_KDA_VERIFY_RSPLIT" not in GD.apply((8, 4), 4096, 4096)) == drop, (k, v)
        assert (os.environ.get("GLM53_KDA_VERIFY_RSPLIT") is None) == drop, (k, v)
        monkeypatch.delenv(k)
    # a GLM53_STACK_KNOB_SET entry for PIPE / FLAT counts like the environment's value ("K=-" leaves the builds it
    # reaches on the readers' default 0): PIPE = 0 drops the FLAT and RSPLIT defaults, FLAT = 0 the RSPLIT one -- else
    # a verify build refuses the knob-on FLAT / RSPLIT. Every kind's entry counts, sparse_dsa's too: neither knob is a
    # per-kind one (stack_model.KNOB_KEYS), so the value a sparse_dsa entry sets stays for the KDA builds after it; 1s
    # keep both
    for spec, flat, rsplit in (
        ("s:GLM53_KDA_VERIFY_PIPE=0", False, False),
        ("d:GLM53_MK_OPT=O3,d:GLM53_KDA_VERIFY_PIPE=-", False, False),
        ("d:GLM53_KDA_VERIFY_FLAT=0", True, False),
        ("s:GLM53_KDA_VERIFY_FLAT=-", True, False),
        ("a:GLM53_KDA_VERIFY_PIPE=0;a:GLM53_KDA_VERIFY_FLAT=0", False, False),
        ("a:GLM53_KDA_VERIFY_FLAT=-", True, False),
        ("a:GLM53_KDA_VERIFY_PIPE=-", False, False),
        ("s:GLM53_KDA_VERIFY_PIPE=1;d:GLM53_KDA_VERIFY_FLAT=1", True, True),
    ):
        for k in ("GLM53_KDA_VERIFY_PIPE", "GLM53_KDA_VERIFY_FLAT", "GLM53_KDA_VERIFY_RSPLIT"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv("GLM53_STACK_KNOB_SET", spec)
        got_ks = GD.apply((8, 4), 4096, 4096)
        assert got_ks["GLM53_KDA_VERIFY_PIPE"] == "1", spec
        kept = ("GLM53_KDA_VERIFY_FLAT" in got_ks, "GLM53_KDA_VERIFY_RSPLIT" in got_ks)
        assert kept == (flat, rsplit), (spec, got_ks)
    monkeypatch.delenv("GLM53_STACK_KNOB_SET")
    monkeypatch.setenv("GLM53_KDA_VERIFY_FLAT", "1")
    monkeypatch.setenv("GLM53_KDA_VERIFY_RSPLIT", "1")
    # rev 82 GLM53_DSA_SHARD_RS1_PIPE: a default on the 8x4 (never the pair / 2x4); it rides on RS1_EARLY + RS1_SPLIT +
    # RS1_TSPLIT: an explicit 0 on any of them drops the RS1_PIPE default (else shard_rs1_pipe refuses the build)
    assert GD.KNOBS["GLM53_DSA_SHARD_RS1_PIPE"] == got["GLM53_DSA_SHARD_RS1_PIPE"] == "1"
    assert SP.shard_rs1_pipe(8) and not SP.shard_rs1_pipe(2)
    for k in ("GLM53_DSA_SHARD_RS1_EARLY", "GLM53_DSA_SHARD_RS1_SPLIT", "GLM53_DSA_SHARD_RS1_TSPLIT"):
        monkeypatch.setenv(k, "0")
        monkeypatch.delenv("GLM53_DSA_SHARD_RS1_PIPE", raising=False)
        assert "GLM53_DSA_SHARD_RS1_PIPE" not in GD.apply((8, 4), 4096, 4096), k
        assert os.environ.get("GLM53_DSA_SHARD_RS1_PIPE") is None, k
        monkeypatch.setenv(k, "1")
    # an explicit RSB=0 or RSNP=0 drops it through TSPLIT (whose default goes): the derived defaults cleared first, as
    # in a fresh process (an RSNP / TSPLIT left in the environment by the apply above would count as explicit)
    for k in ("GLM53_DSA_SHARD_RSB", "GLM53_DSA_SHARD_RSNP"):
        for d in ("GLM53_DSA_SHARD_RSNP", "GLM53_DSA_SHARD_RS1_TSPLIT", "GLM53_DSA_SHARD_RS1_PIPE"):
            monkeypatch.delenv(d, raising=False)
        monkeypatch.setenv(k, "0")
        got_k = GD.apply((8, 4), 4096, 4096)
        assert "GLM53_DSA_SHARD_RS1_TSPLIT" not in got_k and "GLM53_DSA_SHARD_RS1_PIPE" not in got_k, (k, got_k)
        assert os.environ.get("GLM53_DSA_SHARD_RS1_PIPE") is None, k
        for d in ("GLM53_DSA_SHARD_RSB", "GLM53_DSA_SHARD_RSNP", "GLM53_DSA_SHARD_RS1_TSPLIT"):
            monkeypatch.setenv(d, "1")
    monkeypatch.setenv("GLM53_DSA_SHARD_RS1_PIPE", "1")
    # rev 83 GLM53_DSA_SHARD_AG2_SPLIT: a default on the 8x4 (never the pair / 2x4), engaged on the t 8 / 16 builds at 8
    # lanes only. It rides on AGK + AGB and the row barrier (GLM53_FS_ROW_BARRIER, on unless != 1) and is refused with
    # GLM53_DSA_DENSE_WINDOW=1. A value that refuses the build drops the default -- the environment's, or a
    # GLM53_STACK_KNOB_SET entry of any kind (no shard knob is per-kind: the value stays for the builds after it; "K=-"
    # reads the readers' default) -- so the shard build, reading the environment as stack_model.set_knobs leaves it,
    # takes the knob exactly where it stays and never refuses; 1s keep it. rev 84 GLM53_DSA_SHARD_AG1_OWNERPACK: a
    # default on the 8x4 too (the same engaged builds). It needs AGK + AGB and is validated with the AG2 split on, so
    # the AG2 split's prerequisites drop both defaults, and an AG2_SPLIT that is not 1 -- the environment's, or a
    # GLM53_STACK_KNOB_SET entry of any kind ("K=-": the reader's 0) -- drops the owner pack's; an explicit value wins
    ag2k, ag1k = "GLM53_DSA_SHARD_AG2_SPLIT", "GLM53_DSA_SHARD_AG1_OWNERPACK"
    assert GD.KNOBS[ag2k] == got[ag2k] == GD.KNOBS[ag1k] == got[ag1k] == "1"
    assert SP.shard_ag2_split(8, SP.shard_agk(8), SP.shard_agb(8))
    assert SP.shard_ag1_ownerpack(8, SP.shard_agk(8), SP.shard_agb(8))
    assert not SP.shard_ag2_split(2, False, False)
    eng = [(t, ln) for t in (1, 4, 8, 16, 32) for ln in (1, 2, 4, 8, 16) if SP.ag2_split_engaged(t, ln, True)]
    assert eng == [(8, 8), (16, 8)], eng
    shard = ("GLM53_DSA_SHARD_AGK", "GLM53_DSA_SHARD_AGB", "GLM53_FS_ROW_BARRIER", "GLM53_DSA_DENSE_WINDOW")
    pre = (  # the AG2 split's prerequisites: each keeps or drops both defaults
        ("GLM53_DSA_SHARD_AGK", "0", False),
        ("GLM53_DSA_SHARD_AGB", "0", False),
        ("GLM53_FS_ROW_BARRIER", "0", False),
        ("GLM53_FS_ROW_BARRIER", "2", False),
        ("GLM53_DSA_DENSE_WINDOW", "1", False),
        ("GLM53_FS_ROW_BARRIER", "1", True),
        ("GLM53_DSA_DENSE_WINDOW", "0", True),
        ("GLM53_STACK_KNOB_SET", "a:GLM53_DSA_SHARD_AGK=0", False),
        ("GLM53_STACK_KNOB_SET", "d:GLM53_MK_OPT=O3;s:GLM53_DSA_SHARD_AGB=-", False),
        ("GLM53_STACK_KNOB_SET", "s:GLM53_FS_ROW_BARRIER=0", False),
        ("GLM53_STACK_KNOB_SET", "a:GLM53_DSA_DENSE_WINDOW=1", False),
        ("GLM53_STACK_KNOB_SET", "a:GLM53_FS_ROW_BARRIER=-,a:GLM53_DSA_DENSE_WINDOW=-", True),
        ("GLM53_STACK_KNOB_SET", "d:GLM53_DSA_SHARD_AGB=1;s:GLM53_FS_ROW_BARRIER=1", True),
    )
    # (k, v, the AG2_SPLIT default set, the build's AG2 split, the owner pack's default set = the build's owner pack)
    for k, v, ag2, ag2b, ag1 in [(k, v, ag2, ag2, ag2) for k, v, ag2 in pre] + [
        ("GLM53_DSA_SHARD_AG2_SPLIT", "0", False, False, False),
        ("GLM53_DSA_SHARD_AG2_SPLIT", "1", False, True, True),
        ("GLM53_STACK_KNOB_SET", "a:GLM53_DSA_SHARD_AG2_SPLIT=0", True, False, False),
        ("GLM53_STACK_KNOB_SET", "d:GLM53_DSA_SHARD_AG2_SPLIT=0", True, False, False),
        ("GLM53_STACK_KNOB_SET", "d:GLM53_MK_OPT=O3;s:GLM53_DSA_SHARD_AG2_SPLIT=-", True, False, False),
        ("GLM53_STACK_KNOB_SET", "s:GLM53_DSA_SHARD_AG2_SPLIT=1", True, True, True),
    ]:
        for d in shard + (ag2k, ag1k, "GLM53_MK_OPT"):  # (a fresh process: AGK / AGB set by this apply unless explicit)
            monkeypatch.delenv(d, raising=False)
        monkeypatch.setenv(k, v)
        got_s = GD.apply((8, 4), 4096, 4096)
        assert (ag2k in got_s, ag1k in got_s) == (ag2, ag1), (k, v, got_s)
        for _, kk, vv in GD.knob_set_items():  # the shard build's environment (set_knobs: every kind's entries)
            if vv == "-":
                monkeypatch.delenv(kk, raising=False)
            else:
                monkeypatch.setenv(kk, vv)
        agk, agb = SP.shard_agk(8), os.environ.get("GLM53_DSA_SHARD_AGB", "0").strip() == "1"
        assert (SP.shard_ag2_split(8, agk, agb), SP.shard_ag1_ownerpack(8, agk, agb)) == (ag2b, ag1), (k, v)
        monkeypatch.delenv(k)
    for x in ("0", "1"):  # an explicit owner-pack value wins: apply leaves it, the build reads it (the AG2 split on)
        for d in shard + (ag2k, ag1k, "GLM53_MK_OPT"):
            monkeypatch.delenv(d, raising=False)
        monkeypatch.setenv(ag1k, x)
        got_s = GD.apply((8, 4), 4096, 4096)
        assert ag1k not in got_s and os.environ[ag1k] == x and got_s[ag2k] == "1", (x, got_s)
        assert SP.shard_ag1_ownerpack(8, SP.shard_agk(8), SP.shard_agb(8)) == (x == "1") and SP.shard_ag2_split(8), x
    for d in shard + (ag2k, ag1k, "GLM53_MK_OPT"):  # an explicit AG2 split does not keep it without AGB
        monkeypatch.delenv(d, raising=False)
    monkeypatch.setenv(ag2k, "1")
    monkeypatch.setenv("GLM53_DSA_SHARD_AGB", "0")
    got_s = GD.apply((8, 4), 4096, 4096)
    assert ag1k not in got_s and not SP.shard_ag1_ownerpack(8, SP.shard_agk(8), SP.shard_agb(8)), got_s
    for d in shard[2:] + (ag1k,):
        monkeypatch.delenv(d, raising=False)
    for d in shard[:2] + (ag2k, ag1k):
        monkeypatch.setenv(d, "1")
    _protect_env(monkeypatch, [k for k in os.environ if k.startswith("GLM53_SPEC_")] + list(GD.SPEC_KNOBS_B16))
    spec_set, spec_mode, spec_why = GD.apply_spec((8, 4), 16, 4)  # (after apply, as test_mk_e2e runs them)
    assert spec_mode == "spec" and spec_set["GLM53_SPEC_K"] == "3", (spec_mode, spec_why)
    assert all(
        got[k] == "1" for k in ("GLM53_DSA_POOL_BORROW", "GLM53_STACK_DEFER", "GLM53_MK_MOE_DEFER_INV", "GLM53_MHC_MS1")
    )
    assert got["GLM53_PF_MHC_POST"] == "fused"
    assert got["GLM53_PF_MOE_KB"] == "808" and "GLM53_PF_MOE_FID" not in got
    assert all(
        got[k] == "1"
        for k in (
            "GLM53_PF_MOE_XGATHER",
            "GLM53_PF_MOE_V2",
            "GLM53_PF_MOE_RM_SKIP",
            "GLM53_PF_MOE_PADMASK",
            "GLM53_PF_MOE_XFFN_VALID",
            "GLM53_PF_MOE_XFFN_SNAKE",
        )
    )
    _protect_env(monkeypatch, keys)
    monkeypatch.setenv("GLM53_DSA_SHARD_AGK", "0")  # an explicit value wins
    got = GD.apply((8, 4), 4096, 4096)
    assert "GLM53_DSA_SHARD_AGK" not in got and not SP.shard_agk(8)
    assert "GLM53_DSA_SHARD_AGB" not in got and not SP.shard_agb(8)  # dropped with AGK, no AGB-needs-AGK error
    assert "GLM53_DSA_SHARD_MSPLIT" not in got  # (dropped with MFAST: no MSPLIT-needs-MFAST error)
    assert "GLM53_DSA_SHARD_MFAST" not in got and not SP.shard_mfast(
        8, SP.shard_r8(8), SP.shard_agk(8), SP.shard_prefilter(8)
    )
    assert got["GLM53_DSA_SHARD_RSNP"] == "1" and SP.shard_rsnp(8)  # (RSB still on)
    for need in ("GLM53_DSA_SHARD_R8", "GLM53_DSA_SHARD_PREFILTER"):  # MFAST rides on R8 + AGK + PREFILTER
        _protect_env(monkeypatch, keys)
        monkeypatch.setenv(need, "0")
        got = GD.apply((8, 4), 4096, 4096)
        assert need not in got and "GLM53_DSA_SHARD_MFAST" not in got, need
        assert not SP.shard_mfast(8, SP.shard_r8(8), SP.shard_agk(8), SP.shard_prefilter(8)), need
        assert "GLM53_DSA_SHARD_MSPLIT" not in got and not SP.shard_msplit(8, False), need  # (MSPLIT rides on MFAST)
    _protect_env(monkeypatch, keys)
    monkeypatch.setenv("GLM53_DSA_SHARD_MFAST", "0")  # an explicit MFAST=0 drops the MSPLIT default with it
    got = GD.apply((8, 4), 4096, 4096)
    assert "GLM53_DSA_SHARD_MFAST" not in got and "GLM53_DSA_SHARD_MSPLIT" not in got
    assert not SP.shard_msplit(8, SP.shard_mfast(8, SP.shard_r8(8), SP.shard_agk(8), SP.shard_prefilter(8)))
    _protect_env(monkeypatch, keys)
    monkeypatch.setenv("GLM53_DSA_SHARD_RSB", "0")  # an explicit RSB=0 drops the RSNP default with it
    got = GD.apply((8, 4), 4096, 4096)
    assert "GLM53_DSA_SHARD_RSB" not in got and not SP.shard_rsb(8)
    assert "GLM53_DSA_SHARD_RSNP" not in got and not SP.shard_rsnp(8)  # no RSNP-needs-RSB error
    assert "GLM53_DSA_SHARD_RS1_TSPLIT" not in got  # (and TSPLIT with it: no TSPLIT-needs-RSNP error)
    assert not SP.shard_rs1_tsplit(8, SP.shard_rs1_split(8), SP.shard_rsnp(8))
    assert got["GLM53_DSA_SHARD_AGB"] == got["GLM53_DSA_SHARD_R8"] == "1"  # (the RSB=0 apply)
    for need in ("GLM53_DSA_SHARD_RS1_SPLIT", "GLM53_DSA_SHARD_RSNP"):  # TSPLIT rides on RS1_SPLIT + RSNP
        _protect_env(monkeypatch, keys)
        monkeypatch.setenv(need, "0")
        got = GD.apply((8, 4), 4096, 4096)
        assert need not in got and "GLM53_DSA_SHARD_RS1_TSPLIT" not in got, need
        assert not SP.shard_rs1_tsplit(8, SP.shard_rs1_split(8), SP.shard_rsnp(8)), need
    _protect_env(monkeypatch, keys)
    monkeypatch.setenv("GLM53_MLA_ATT_OBF16", "1")  # bf16 O partials: COMB would raise at the MLA build
    got = GD.apply((8, 4), 4096, 4096)
    assert "GLM53_DSA_SHARD_COMB" not in got and not SP.shard_comb(8)
    assert got["GLM53_DSA_SHARD_RS1_EARLY"] == got["GLM53_DSA_SHARD_RSB"] == "1"
    # GLM53_MK_READER_PLACE (tt/reader_place.py; "row" is the default): both modes' plans on heterogeneously harvested
    # Galaxies keep NOC 0 reads east / south of every bank on every chip; the port's placement wraps there; the refusals
    for mode in RP.MODES:
        for readers in (1, 2, 3, 4):
            for seed in (0, 1, 2):
                _reader_place_noc0_east(mode, readers, seed)
    _reader_place_port_wraps()
    _reader_place_errors()
    _protect_env(monkeypatch, keys)  # the 1 M cache: its ladder and trace region
    got = GD.apply((8, 4), 1 << 20)
    assert got["GLM53_PF_SPARSE_T"] == ladder_1m and got["GLM53_MODEL_TRACE_MB"] == "8192"
    assert got["GLM53_DSA_SHARD_COMB"] == "1"


def _dsa_stream_row_counts(B: int) -> tuple:
    """the stream row counts of a B-row native-t build's sparse_dsa layers under the current environment -> (main, mtp):
    main = a main layer's TPMlaShard stream_ts, mtp = the sparse MTP layer's (None: no MTP layer). A pure mirror of
    tt/stack_model.py StackBackend (chunk = B, native_t = B > 4 as the e2e test and the vLLM adapter build; the narrow /
    native widths; the sparse_dsa layers' ts = chunk + narrow + the spec steps' ts + the "own" native widths),
    tt/spec_mtp.py SpecMTP (the MTP layer's ts: the catch-up / chain widths) and tt/tp_dsa_shard.py TPMlaShard (+ the
    native widths' streams under a 32-row or "pad" top width, GLM53_DSA_SHARD_STREAM_TS); the mirrored source lines
    are pinned in _ag2_split_sharee_pairs"""
    from models.autoports.zai_org_glm_5_3_flash.tt import generator as GEN

    env = os.environ
    chunk, full = int(B), int(B) > 4
    if full and B == 16:
        GEN.spec_w8_env(max_batch=B)

    def ints(k: str) -> list:  # a width list knob ("none" / "": empty)
        return [int(v) for v in (env.get(k, "none") or "none").split(",") if v.strip() and v != "none"]

    native = tuple(sorted(w for w in ints("GLM53_STACK_NATIVE_WIDTHS") if 4 < w < B)) if full else ()
    narrow = tuple(sorted(w for w in ints("GLM53_STACK_NARROW_WIDTHS") if 1 <= w <= 4)) if full else ()
    fab = env.get("GLM53_STACK_NATIVE_FAB", "own") or "own"
    K, spec_ts, mts = int(env.get("GLM53_SPEC_K", "0") or 0), set(), None
    if K > 0:
        G, ws = GEN.spec_multi_groups(), narrow + native
        sw = GEN.spec_widths(K, chunk, ws, groups=G)
        spec_ts = set(sw["ts"])
        alt = GEN.spec_multi_alt()
        if alt is not None:
            spec_ts |= set(GEN.spec_widths(alt[1], chunk, ws, groups=alt[0])["ts"])
        for g_sub, k_sub in GEN.spec_multi_subs():
            spec_ts |= set(GEN.spec_widths(k_sub, chunk, ws, groups=g_sub)["ts"])
        drafter = env.get("GLM53_SPEC_KIND") or env.get("GLM53_SPEC_DRAFTER", "mtp")
        if drafter == "mtp" and env.get("GLM53_SPEC_MTP_SPARSE", "0") == "1":
            cu, ch = sw["cu"], sw["ch"]
            mts = tuple(sorted({cu, ch})) if not G else tuple(sorted(t for t in {cu, ch} if t <= 4 or t == chunk))
    nat_ts = set(native) if chunk <= 16 and native and fab == "own" else set()
    ts = tuple(sorted({chunk} | set(narrow) | spec_ts | nat_ts))

    def stream_ts(ts_):  # TPMlaShard.__init__'s wts
        wts = set(ts_)
        top = 32 if 32 in ts_ else (max(ts_) if max(ts_) > 4 and fab == "pad" else 0)
        if top:
            wts |= {w for w in ints("GLM53_STACK_NATIVE_WIDTHS") if 4 < w < top}
        keep = env.get("GLM53_DSA_SHARD_STREAM_TS", "")
        if keep.strip():
            wts &= {int(v) for v in keep.split(",") if v.strip()}
        return tuple(sorted(wts))

    return stream_ts(ts), (stream_ts(mts) if mts is not None else None)


def _ag2_split_sharee_pairs(monkeypatch) -> None:
    """GLM53_DSA_SHARD_AG2_SPLIT on a main sparse_dsa layer and the sparse MTP layer that shares its stream sync words
    (GLM53_DSA_SHARD_SHARE_SYNC, a galaxy default) at every default build width -- B 4 / 8 (the single-user spec step),
    B 16 (the multi-user steps: 1 and 8 live users) -- plus the B 16 single-user step with and without the narrow width 4
    (explicit GLM53_SPEC_* knobs): the MTP layer's stream row counts are a subset of the main layer's, both reserve ag2a
    together at every free-core count (no lane-core mismatch: no refusal), and each shared row count engages the split
    on both layers or on neither. At B 8 the MTP layer streams t 1 / 4 only: none of them is an engaged shape"""
    from models.autoports.zai_org_glm_5_3_flash.tt import galaxy_defaults as GD

    keys = list(GD.KNOBS) + list(GD.SPEC_KNOBS_B16) + ["GLM53_STACK_NATIVE_WIDTHS", "GLM53_STACK_NATIVE_FAB"]
    keys += ["GLM53_DSA_SHARD_STREAM_TS", "GLM53_MLA_DSA_LANES", "GLM53_MLA_DSA_LANES_AT", "GLM53_SPEC_W8_VERIFY"]
    keys += [k for k in os.environ if k.startswith("GLM53_SPEC_")] + ["GLM53_MODEL_TRACE_MB", "GLM53_PF_SPARSE_T"]
    keys += ["GLM53_PREFILL_BUCKETS", "GLM53_SPEC_KIND", "GLM53_SPEC_DRAFTER"]
    explicit_k3 = {"GLM53_SPEC_K": "3", "GLM53_SPEC_ON_SHARD": "1", "GLM53_SPEC_MTP_SPARSE": "1"}
    cases = (
        (4, 1, {}, ((4,), (4,))),
        (8, 1, {}, ((1, 4, 8), (1, 4))),
        (16, 1, {}, ((4, 16), (4, 16))),
        (16, 8, {}, ((4, 16), (4, 16))),
        (16, 1, dict(explicit_k3, GLM53_STACK_NARROW_WIDTHS="4"), ((4, 16), (4,))),
        (16, 1, explicit_k3, ((1, 4, 16), (1, 4))),
    )
    at = lambda t: 1 << 30  # noqa: E731
    for B, live, extra, want in cases:
        with monkeypatch.context() as mp:
            _protect_env(mp, keys)
            for k, v in extra.items():
                mp.setenv(k, v)
            GD.apply((8, 4), 1 << 20)
            _, mode, why = GD.apply_spec((8, 4), B, live)
            assert mode == "spec", (B, live, why)
            main, mtp = _dsa_stream_row_counts(B)
            assert (main, mtp) == want and set(mtp) <= set(main), (B, live, extra, main, mtp)
            assert SP.shard_ag2_split(8) and os.environ["GLM53_DSA_SHARD_SHARE_SYNC"] == "1"
            # the 8x4 at KPH auto: 2 merge helpers per lane, 64 chunk cores (the stand-in recorder's build)
            for n_free in range(0, 24):
                r_main, _ = SP.ag2_split_reachable(main, n_free, 2, 64, at)
                r_mtp, why = SP.ag2_split_reachable(mtp, n_free, 2, 64, at, shared=r_main)
                assert r_mtp == r_main, (B, live, extra, n_free, why)
                lanes = SP.dsa_lane_count(n_free + (not r_main), 2, 64)[0]  # (both layers: the same free cores)
                for t in mtp:
                    nl = min(lanes, 1 << (t.bit_length() - 1)) if t > 4 else 1
                    assert SP.ag2_split_engaged(t, nl, r_mtp) == SP.ag2_split_engaged(t, nl, r_main), (B, t, n_free)
                    pipe = SP.rs1_pipe_engaged(t, nl, True)  # (the knob on: the galaxy default)
                    SP.share_sync_lanes_check(t, nl, nl, {"GLM53_DSA_SHARD_AG2_SPLIT": (SP.ag2_split_engaged(
                        t, nl, r_mtp), SP.ag2_split_engaged(t, nl, r_main)), "GLM53_DSA_SHARD_RS1_PIPE": (pipe, pipe)})  # fmt: skip
                if B == 8 and n_free >= 8:  # the case a sharee's own AG2S_SHAPES test refused: main 8 lanes at t 8
                    assert r_main and not SP.ag2_split_reachable(mtp, n_free, 2, 64, at)[0], n_free
    # negative control: the shared counters' guard (tp_dsa_shard.py, after the streams) -- a sharee whose token lanes at
    # a shared t differ from its sharer's (the MTP layer capped to 4 at t 16 beside a main layer at 8) while either
    # engages AG2_SPLIT or RS1_PIPE there, or whose engagement differs at equal lanes, is refused; unequal lanes with
    # nothing engaged (the protocols' knob-off counts) and equal lanes engaged alike pass
    chk, ag2k, pipek = SP.share_sync_lanes_check, "GLM53_DSA_SHARD_AG2_SPLIT", "GLM53_DSA_SHARD_RS1_PIPE"
    for t, lanes, share_lanes in ((16, 4, 8), (8, 4, 8), (16, 8, 4)):
        e = {ag2k: (SP.ag2_split_engaged(t, lanes, True), SP.ag2_split_engaged(t, share_lanes, True)),
             pipek: (SP.rs1_pipe_engaged(t, lanes, True), SP.rs1_pipe_engaged(t, share_lanes, True))}  # fmt: skip
        on = ".*".join(k + "=1" for k in sorted(k for k, (a, b) in e.items() if a or b))
        with expect_error(ValueError, f"GLM53_DSA_SHARD_SHARE_SYNC=1 with {on}: at t {t} this layer runs {lanes} DSA"):
            chk(t, lanes, share_lanes, e)
    with expect_error(ValueError, f"GLM53_DSA_SHARD_SHARE_SYNC=1 with {ag2k}=1: at t 16 this layer runs 8 DSA"):
        chk(16, 8, 8, {ag2k: (False, True), pipek: (False, False)})
    chk(16, 4, 2, {ag2k: (False, False), pipek: (False, False)})
    chk(16, 8, 8, {ag2k: (True, True), pipek: (True, True)})
    chk(4, 4, 4, {ag2k: (False, False), pipek: (False, False)})
    assert tuple(k for k, _ in SP.SHARE_SYNC_SPLITS) == (ag2k, pipek)
    # the mirrored source lines (a change there fails here: re-derive _dsa_stream_row_counts)
    tt = os.path.dirname(SP.KDIR)
    src = {n: open(os.path.join(tt, n)).read() for n in ("stack_model.py", "spec_mtp.py", "tp_dsa_shard.py")}
    for n, line_ in (
        ("stack_model.py", "self.chunk = max_batch if (native_t and max_batch > CHUNK) or max_batch < CHUNK else CHUNK"),
        ("stack_model.py", "ts = tuple(sorted({self.chunk} | set(self.narrow_widths) | spec_ts | nat_ts))"),
        ("stack_model.py", "self.native_widths = (tuple(sorted(w for w in nws if 4 < w < max_batch))"),
        ("stack_model.py", "self.narrow_widths = (tuple(sorted(w for w in aws if 1 <= w <= CHUNK))"),
        ("spec_mtp.py", "mts = tuple(sorted({cu, ch})) if not G else tuple(sorted(t for t in {cu, ch} if t <= 4 or t == be.chunk))"),
        ("spec_mtp.py", "stream_share=share.mla)  # fmt: skip"),
        ("tp_dsa_shard.py", 'top = 32 if 32 in ts else (max(ts) if max(ts) > 4 and FAR.native_fab_mode() == "pad" else 0)'),
        ("tp_dsa_shard.py", 'only = os.environ.get("GLM53_DSA_SHARD_STREAM_TS", "")'),
    ):  # fmt: skip
        assert line_ in src[n], (n, line_)


def test_rs1_split_build_refusals(monkeypatch):
    """rev 76 build-time refusals (tt/tp_dsa_shard.py, tt/mk_mla.py): GLM53_DSA_DENSE_WINDOW with the split RS1 (in an
    all-dense launch nothing orders rs1a's close of link 0 before the o_proj AR lane 0 reopens it: a hang class) -- the
    message names both knobs; and the rs1a lane core may never lower the DSA token-lane count (dsa_lane_count =
    MkMla.reserve_lane_cores' rule) below the knob-off build's (one more free core)"""
    import os

    with expect_error(ValueError, "GLM53_DSA_SHARD_RS1_SPLIT=1 .* GLM53_DSA_DENSE_WINDOW=1"):
        SP.rs1_split_window_check(True, True)
    SP.rs1_split_window_check(True, False)
    SP.rs1_split_window_check(False, True)  # (the window alone: as before)
    monkeypatch.setenv("GLM53_DSA_DENSE_WINDOW", "1")
    with expect_error(ValueError, "link 0"):
        SP.rs1_split_window_check(True)  # (the knob: tt/prefill_tp.py dsa_dense_window's)
    monkeypatch.delenv("GLM53_DSA_DENSE_WINDOW")
    SP.rs1_split_window_check(True)
    # GLM53_DSA_SHARD_RS1_TSPLIT: 0 without the galaxy default, needs the split RS1 and RSNP, the kernels' / builder's
    # span text
    monkeypatch.delenv("GLM53_DSA_SHARD_RS1_TSPLIT", raising=False)
    assert not SP.shard_rs1_tsplit(8)
    monkeypatch.setenv("GLM53_DSA_SHARD_RS1_TSPLIT", "1")
    assert SP.shard_rs1_tsplit(8, True, True) and not SP.shard_rs1_tsplit(2, False, False)
    for need in (dict(rs1s=False), dict(rsnp=False)):
        with expect_error(ValueError, "GLM53_DSA_SHARD_RS1_TSPLIT=1 needs"):
            SP.shard_rs1_tsplit(8, **need)
    monkeypatch.delenv("GLM53_DSA_SHARD_RS1_TSPLIT")
    SP.rs1_tsplit_header_check()
    assert SP.rs1_tsplit_spans(16) == {1: (0, 72), 0: (72, 72)} and SP.rs1_tsplit_spans(1) == {1: (0, 4), 0: (4, 6)}
    # rev 82 GLM53_DSA_SHARD_RS1_PIPE (default 0; on in tt/galaxy_defaults.py): 0 / 1 only, the 8x4 only, needs
    # RS1_EARLY + RS1_SPLIT + RS1_TSPLIT; the TSPLIT halves as tokens (None where a span splits a token's pages);
    # engaged only at t 16 on 8 lanes (RS1_PIPE_SHAPES, the device-validated shape); each lane's gates count its half
    monkeypatch.delenv("GLM53_DSA_SHARD_RS1_PIPE", raising=False)
    assert not SP.shard_rs1_pipe(8, False, False, False)
    monkeypatch.setenv("GLM53_DSA_SHARD_RS1_PIPE", "1")
    assert SP.shard_rs1_pipe(8) and not SP.shard_rs1_pipe(2, False, False, False)
    for need in (dict(early=False), dict(rs1s=False), dict(rs1t=False)):
        with expect_error(ValueError, "GLM53_DSA_SHARD_RS1_PIPE=1 needs"):
            SP.shard_rs1_pipe(8, **need)
    monkeypatch.setenv("GLM53_DSA_SHARD_RS1_PIPE", "2")
    with expect_error(ValueError, "GLM53_DSA_SHARD_RS1_PIPE=2: 0 or 1"):
        SP.shard_rs1_pipe(8)
    monkeypatch.delenv("GLM53_DSA_SHARD_RS1_PIPE")
    assert SP.rs1_pipe_halves(16) == {1: list(range(8)), 0: list(range(8, 16))}
    assert SP.rs1_pipe_halves(4) == {1: [0, 1], 0: [2, 3]} and SP.rs1_pipe_halves(32)[0] == list(range(16, 32))
    assert all(SP.rs1_pipe_halves(t) is None for t in (1, 2, 3, 6, 10, 14))
    for t in range(1, 33):  # the halves = the TSPLIT spans' pages, token by token
        hv = SP.rs1_pipe_halves(t)
        if hv is not None:
            sp_ = SP.rs1_tsplit_spans(t)
            assert all(sp_[k][1] == len(hv[k]) * SP.RS1_DATA_PAGES for k in (0, 1)), t
    # every other shape keeps the knob-off build, without an error: one token per lane (t 8 at 8, t 4 at 4), t 1, and
    # the whole-token shapes with >= 2 tokens per lane that have no device identity run -- t 32 at 8 lanes,
    # GLM53_MLA_DSA_LANES=4 (t 8 / 16 on 4), GLM53_MLA_DSA_LANES_AT=16:2, GLM53_MLA_DSA_LANES_T4=1 / 2 (t 4 on 1 / 2)
    assert SP.RS1_PIPE_SHAPES == ((16, 8),) and SP.rs1_pipe_engaged(16, 8, True)
    assert not SP.rs1_pipe_engaged(16, 8, False)
    untested = ((32, 8), (8, 4), (16, 4), (16, 2), (4, 1), (4, 2))
    one_per_lane = ((8, 8), (4, 4), (1, 1), (16, 16), (6, 2), (12, 8))
    assert not any(SP.rs1_pipe_engaged(t, ln, True) for t, ln in untested + one_per_lane)
    eng = [(t, ln) for t in range(1, 65) for ln in (1, 2, 4, 8, 16) if SP.rs1_pipe_engaged(t, ln, True)]
    # the protocol's domain: whole-token halves and >= 2 tokens per lane
    dom = [(t, ln) for t in range(1, 65) for ln in (1, 2, 4, 8, 16) if t >= 2 * ln and SP.rs1_pipe_halves(t)]
    assert eng == [(16, 8)] and set(untested) <= set(dom) and (8, 8) not in dom, (eng, dom)
    for t, ln in ((16, 8), (32, 8), (8, 4)):  # every lane holds tokens of both halves
        hv = SP.rs1_pipe_halves(t)
        assert all({k for k, v in hv.items() for x in range(l_, t, ln) if x in v} == {0, 1} for l_ in range(ln)), t
    # the roots' second wait as the kernel runs it (rs1_pipe_root_waits; rs1_pipe_header_check ties its loop and
    # condition to att_dsa_shard_dm1.cpp), over the protocol's domain (the engaged t 16 at 8 lanes and the shapes above
    # that keep the knob-off build): each lane root waits exactly once, before its first half-1 token. The off-by-ones
    # must fail: "le" a second wait wherever a lane holds > 2 tokens, "minus1" a wait before a half-0 token and a first
    # half-1 token landed without it on every shape

    def root_ok(t, ln, **kw):  # every lane: one wait, before its first half-1 token
        waits, h1 = SP.rs1_pipe_root_waits(t, ln, **kw), set(SP.rs1_pipe_halves(t)[0])
        return all(waits[l_] == [min(x for x in range(l_, t, ln) if x in h1)] for l_ in range(ln))

    assert all(root_ok(t, ln) for t, ln in dom), [e for e in dom if not root_ok(*e)]
    assert SP.rs1_pipe_root_waits(16, 8) == {l_: [8 + l_] for l_ in range(8)}
    bad = {m: [e for e in dom if not root_ok(*e, mutate=m)] for m in ("le", "minus1")}
    assert bad["le"] == [e for e in dom if e[0] > 2 * e[1]] and (32, 8) in bad["le"], bad["le"]
    assert bad["minus1"] == dom, bad["minus1"]
    assert SP.rs1_pipe_root_waits(16, 8, mutate="minus1")[7] == [7]  # half-0 token 7 waits, half-1 token 15 does not
    assert SP.rs1_pipe_root_waits(32, 8, mutate="le")[0] == [16, 24]  # lane 0 waits twice
    assert SP.rs1_pipe_waits(16) == {1: (8, 8), 0: (8, 8)} and SP.rs1_pipe_waits(16, 2) == {1: (16, 16), 0: (16, 16)}
    SP.rs1_pipe_header_check()
    with open(os.path.join(os.path.dirname(SP.KDIR), "galaxy_defaults.py")) as fh:
        assert '"GLM53_DSA_SHARD_RS1_PIPE": "1"' in fh.read()  # a galaxy default (test_galaxy_defaults_shard_tail)
    # the sizing model: knob off the root combines after both halves; with the knob half 0 behind rs1 alone -- the gain
    # is min(rs1a - rs1 landing, the half-0 work), 0 when both land together (the probe of layer 3 at 32 K x 16 live:
    # both lanes land 249.4 us after the merge, round-1 work 51.6 us for 2 tokens; rs1 a token pass (~31 us) earlier)
    assert SP.rs1_pipe_round1_end({1: 249.4, 0: 249.4}, 25.8, 2, False) == SP.rs1_pipe_round1_end(
        {1: 249.4, 0: 249.4}, 25.8, 2, True
    )
    off, on_ = (SP.rs1_pipe_round1_end({1: 218.4, 0: 249.4}, 25.8, 2, k) for k in (False, True))
    assert abs(off - on_ - 25.8) < 1e-9 and abs(off - 301.0) < 1e-9
    gen = random.Random(82)
    for _ in range(100):
        l1, l0, w, n = gen.uniform(0, 300), gen.uniform(0, 300), gen.uniform(1, 40), gen.choice((2, 4))
        off, on_ = (SP.rs1_pipe_round1_end({1: l1, 0: l0}, w, n, k) for k in (False, True))
        assert -1e-9 <= off - on_ <= max(0.0, min(l0 - l1, w * (n // 2))) + 1e-9, (l1, l0, w, n)
    env = {}
    # want = GLM53_MLA_DSA_LANES (8) as a power of two <= chunks / helpers; p also <= the free cores
    assert SP.dsa_lane_count(20, 4, 32, env) == (8, 8) and SP.dsa_lane_count(7, 4, 32, env) == (4, 8)
    assert SP.dsa_lane_count(20, 8, 32, env) == (4, 4) and SP.dsa_lane_count(0, 4, 32, env) == (1, 8)
    assert SP.dsa_lane_count(20, 4, 32, {"GLM53_MLA_DSA_LANES": "2"}) == (2, 2)
    assert SP.rs1_split_lane_check(8, 4, 32, env) == 8  # 9 free with the split off: 8 lanes either way
    assert SP.rs1_split_lane_check(12, 4, 32, env) == 8 and SP.rs1_split_lane_check(5, 4, 32, env) == 4
    with expect_error(ValueError, "7 free cores .* 4 lanes vs 8 with the split off"):
        SP.rs1_split_lane_check(7, 4, 32, env)  # (the knob-off build's 8th free core taken: 8 -> 4 lanes)
    with expect_error(ValueError, "3 free cores"):
        SP.rs1_split_lane_check(3, 4, 32, env)
    # rev 83 GLM53_DSA_SHARD_AG2_SPLIT (default 0; on in tt/galaxy_defaults.py): 0 / 1 only, the 8x4 only, needs AGK +
    # AGB and the row barrier (GLM53_FS_ROW_BARRIER), refused with the dense window; engaged on t 8 / 16 at 8 lanes
    # only (one off in t or lanes: not); its lane core may never lower the DSA token-lane count
    for k in ("GLM53_DSA_SHARD_AG2_SPLIT", "GLM53_FS_ROW_BARRIER", "GLM53_DSA_DENSE_WINDOW"):
        monkeypatch.delenv(k, raising=False)
    assert not SP.shard_ag2_split(8, False, False)
    monkeypatch.setenv("GLM53_DSA_SHARD_AG2_SPLIT", "1")
    assert SP.shard_ag2_split(8) and not SP.shard_ag2_split(2, False, False)
    for need in (dict(agk=False), dict(agb=False), dict(agk=False, agb=False)):
        with expect_error(
            ValueError, "GLM53_DSA_SHARD_AG2_SPLIT=1 needs GLM53_DSA_SHARD_AGK=1 and GLM53_DSA_SHARD_AGB=1"
        ):
            SP.shard_ag2_split(8, **need)
    with expect_error(ValueError, "GLM53_DSA_SHARD_AG2_SPLIT=1 needs the row barrier"):
        SP.shard_ag2_split(8, row_barrier=False)
    for v in ("0", "2"):  # (fabric_stream.py row_barrier_defines: the barrier only at "1")
        monkeypatch.setenv("GLM53_FS_ROW_BARRIER", v)
        with expect_error(ValueError, "needs the row barrier"):
            SP.shard_ag2_split(8)
    monkeypatch.setenv("GLM53_FS_ROW_BARRIER", "1")
    assert SP.shard_ag2_split(8)
    with expect_error(ValueError, "GLM53_DSA_SHARD_AG2_SPLIT=1 .* GLM53_DSA_DENSE_WINDOW=1"):
        SP.shard_ag2_split(8, dense_window=True)
    monkeypatch.setenv("GLM53_DSA_DENSE_WINDOW", "1")
    with expect_error(ValueError, "row link 1"):
        SP.shard_ag2_split(8)
    with expect_error(ValueError, "GLM53_DSA_SHARD_AG2_SPLIT=1 .* GLM53_DSA_DENSE_WINDOW=1"):
        SP.ag2_split_window_check(True)
    SP.ag2_split_window_check(False)  # (the window alone: as before)
    for k in ("GLM53_FS_ROW_BARRIER", "GLM53_DSA_DENSE_WINDOW"):
        monkeypatch.delenv(k)
    monkeypatch.setenv("GLM53_DSA_SHARD_AG2_SPLIT", "2")
    with expect_error(ValueError, "GLM53_DSA_SHARD_AG2_SPLIT=2: 0 or 1"):
        SP.shard_ag2_split(8)
    monkeypatch.delenv("GLM53_DSA_SHARD_AG2_SPLIT")
    eng = [(t, ln) for t in range(1, 65) for ln in (1, 2, 4, 8, 16) if SP.ag2_split_engaged(t, ln, True)]
    assert eng == [(8, 8), (16, 8)] == list(SP.AG2S_SHAPES) and not SP.ag2_split_engaged(16, 8, False), eng
    assert not any(SP.ag2_split_engaged(t, ln, True) for t, ln in ((7, 8), (9, 8), (15, 8), (17, 8), (16, 4), (16, 16)))
    # the stream lanes' own cores (rs1a, ag2a) against the free cores of the build with both off, in one check: 6 free
    # cores pass each core's check alone (7 with it off: 4 lanes either way) but run 4 lanes where both off run 8
    lc = SP.lane_cores_check
    assert lc(8, 4, 32, False, True, env) == 8 and lc(5, 4, 32, False, True, env) == 4
    with expect_error(ValueError, "the ag2a lane core leaves 7 free cores .* 4 lanes vs 8 with the split off"):
        lc(7, 4, 32, False, True, env)
    assert (
        lc(6, 4, 32, True, False, env) == lc(6, 4, 32, False, True, env) == SP.rs1_split_lane_check(6, 4, 32, env) == 4
    )
    with expect_error(
        ValueError, "the rs1a \\+ ag2a lane cores leave 6 free cores .* 4 lanes vs 8 with both splits off"
    ):
        lc(6, 4, 32, True, True, env)
    assert (
        lc(4, 4, 32, True, True, env) == 4
        and lc(8, 4, 32, True, True, env) == 8
        and lc(9, 4, 32, False, False, env) == 8
    )
    # ag2a is reserved only where an engaged shape is reachable (ag2_split_reachable): t 8 or 16 among the stream row
    # counts at 8 token lanes -- not with GLM53_MLA_DSA_LANES=4, nor streams of neither row count, nor lanes capped
    # below 8 at both (GLM53_MLA_DSA_LANES_AT, chunks / helpers)
    at = lambda caps: (lambda t: caps.get(t, 1 << 30))  # noqa: E731

    def rch(ts, helpers, chunks, lanes_at, env_, n_free=16, shared=None):  # (16 free cores: no cap)
        ok, why = SP.ag2_split_reachable(ts, n_free, helpers, chunks, lanes_at, shared, env_)
        assert ok == (why == ""), (ok, why)
        return ok

    assert rch((1, 4, 8, 16), 4, 32, at({}), env) and rch((1, 8), 4, 32, at({}), env) and rch((16,), 4, 32, at({}), env)
    assert rch((1, 4, 8, 16), 4, 32, at({16: 2}), env) and rch((8,), 4, 32, at({}), {"GLM53_MLA_DSA_LANES": "16"})
    assert not rch((1, 4), 4, 32, at({}), env) and not rch((1, 4, 32), 4, 32, at({}), env)
    assert not rch((1, 4, 8, 16), 4, 32, at({}), {"GLM53_MLA_DSA_LANES": "4"}) and not rch((8, 16), 8, 32, at({}), env)
    assert not rch((1, 4, 8, 16), 4, 32, at({8: 1, 16: 2}), env) and not rch((16,), 4, 32, at({16: 4}), env)
    # capped: the token lanes MkMla.reserve_lane_cores takes from the free cores left once ag2a is taken decide, not
    # GLM53_MLA_DSA_LANES' want (8 here): 7 left -> 4 lanes (8 without ag2a: lane_cores_check would refuse the
    # build), 4 left -> 4 lanes either way (ag2a would be reserved and never engage)
    ok, why = SP.ag2_split_reachable((1, 4, 8, 16), 7, 4, 32, at({}), env=env)
    assert not ok and "would leave 7 free cores for the DSA token lanes: 4 lanes vs 8 without it" in why, why
    ok, why = SP.ag2_split_reachable((1, 4, 8, 16), 4, 4, 32, at({}), env=env)
    assert not ok and "at 4 DSA token lanes (capped by 4 free cores from 8)" in why, why
    assert rch((1, 4, 8, 16), 4, 32, at({}), env, n_free=8) and not rch((1, 4, 8, 16), 4, 32, at({}), env, n_free=7)
    # tp_dsa_shard.py's reservation over n_spare free cores after the stream lanes (and rs1a): wherever the knob-off
    # build builds, the knob-on one builds too (no ValueError) with its lanes, and takes no ag2a core (= the knob-off
    # build) unless the split engages at 8 lanes (9+ spare cores)
    capped = []  # (the 8-lane t 8 / 16 builds without ag2a: rev 84's owner pack takes the knob-off build there)
    for n_spare in range(14):
        for rs1s in (False, True):
            try:
                off = lc(n_spare, 4, 32, rs1s, False, env)  # the AG2-knob-off build's token lanes
            except ValueError:
                continue  # (rs1a alone lowers them: the knob-off build is refused as well)
            for ts in ((1, 4, 8, 16), (1, 8), (16,), (1, 4), (1, 4, 32)):
                ag2s = SP.ag2_split_reachable(ts, n_spare - 1, 4, 32, at({}), env=env)[0]
                on = lc(n_spare - ag2s, 4, 32, rs1s, ag2s, env)
                assert on == off and ag2s == (n_spare >= 9 and bool({8, 16} & set(ts))), (n_spare, rs1s, ts, on, off)
                for t in {8, 16} & set(ts):  # rev 84 rides on it per layer: the owner pack engages where AG2 does
                    e2 = SP.ag2_split_engaged(t, on, ag2s)
                    assert SP.ag1_ownerpack_engaged(t, on, True, e2) == e2 == (ag2s and on == 8), (n_spare, ts, t)
                    if (t, on) in SP.AG1P_SHAPES and not e2:  # capped: 8 lanes, no ag2a core -> the knob-off build
                        capped.append((n_spare, rs1s, t))
    assert {n for n, _, _ in capped} == {8}, capped  # (7 free cores once ag2a is taken: 4 lanes vs 8 without it)
    # a sharee (GLM53_DSA_SHARD_SHARE_SYNC: the same lane cores): ag2a exactly where the layer it shares with reserved
    # its own -- engaged at its own row counts or not (t 1 / 4: the B 8 spec build's MTP layer) -- unless ag2a caps its
    # token lanes (7 left: 4 lanes vs 8)
    assert rch((1, 4, 8, 16), 4, 32, at({}), env, shared=True) and rch((1, 4), 4, 32, at({}), env, shared=True)
    assert rch((4,), 4, 32, at({}), {"GLM53_MLA_DSA_LANES": "4"}, shared=True) and not rch((1, 4), 4, 32, at({}), env)
    assert not rch((1, 4, 8, 16), 4, 32, at({}), env, n_free=7, shared=True)
    assert rch((1, 4), 4, 32, at({}), env, n_free=4, shared=True)  # (4 lanes either way: no cap by ag2a)
    ok, why = SP.ag2_split_reachable((1, 4, 8, 16), 16, 4, 32, at({}), shared=False, env=env)
    assert not ok and why == "the layer whose stream sync words this one shares reserved no ag2a lane core", why
    _ag2_split_sharee_pairs(monkeypatch)
    SP.ag2_split_header_check()
    with open(os.path.join(os.path.dirname(SP.KDIR), "galaxy_defaults.py")) as fh:
        assert '"GLM53_DSA_SHARD_AG2_SPLIT": "1",' in fh.read()  # (its drop rules: test_galaxy_defaults_shard_tail)
    # the builders call them where the protocol is built (a refactor that drops a call fails here)
    with open(os.path.join(os.path.dirname(SP.KDIR), "tp_dsa_shard.py")) as fh:
        tds = fh.read()
    assert (
        "SP.rs1_split_window_check(True)" in tds
        and "SP.lane_cores_check(len(rest), helpers, self.mk.chunks, self.rs1s, self.ag2s)" in tds
    )
    with open(os.path.join(os.path.dirname(SP.KDIR), "mk_mla.py")) as fh:
        mk = fh.read()
    assert "SP.rs1_split_window_check(True, True)" in mk and "SP.dsa_lane_count(len(free), helpers, self.chunks)" in mk
    # rev 83: the AG2 split's builder calls (tt/tp_dsa_shard.py) and MkMla's rev / dense-window refusal / probe rows
    for line_ in ("self.ag2s = SP.shard_ag2_split(self.P, SP.shard_agk(self.P), SP.shard_agb(self.P))",
                  "SP.ag2_split_header_check()", "n_rest = sum(tuple(v) not in taken for v in free) - 1",
                  "if stream_share.lane_core != self.lane_core:", 'f"GLM53_DSA_SHARD_SHARE_SYNC=1: this layer\'s stream lane cores',
                  "SP.share_sync_lanes_check(t, st[\"lanes\"], sh_st[\"lanes\"], engaged)",
                  "SP.share_sync_lanes_check(t, nl, sh_st[\"lanes\"], {k: (mine[key], bool(sh_st.get(key)))",
                  "return dict(ag2_split=SP.ag2_split_engaged(t, nl, self.ag2s), rs1_pipe=SP.rs1_pipe_engaged(t, nl, pipe_on))",
                  "pipe = SP.rs1_pipe_engaged(t, nl, SP.shard_rs1_pipe(self.P, early, rs1s, rs1t))",
                  "shared = None if stream_share is None else SP.AG2S_NAME in stream_share.lane_core",
                  "self.stream_ts, n_rest, helpers, self.mk.chunks, MK._dsa_lanes_at, shared=shared",
                  "ag2s = SP.ag2_split_engaged(t, nl, self.ag2s)", "rs2.released_by = SP.AG2S_RS2_RELEASED_BY",
                  "after=MK.SEM_AGC if ag2s else MK.SEM_FSA", "gt = SP.ag2_split_gates(ag2.chunks, geo.axis_len(geo.line_axis))",
                  "plan = geo.holders(r, c, st[\"t\"], rs1s=rs1s, ag2s=ag2s)", "rel_ = SP.ar_release(",
                  "if budget != geo.header_budget(r, c, st[\"t\"], rs1s=rs1s, ag2s=ag2s):",
                  "assert rs2.after == (MK.SEM_AGC if ag2s else MK.SEM_FSA) != MK.SEM_RSC, (rs2.after, ag2s)",
                  "assert not ag2s or (ag2.cons[0] != MK.SEM_RSC and not set(ag2.cons[1]) & set(roots)), ag2.cons"):  # fmt: skip
        assert line_ in tds, line_
    assert "assert stream_share.lane_core == self.lane_core" not in tds  # (a ValueError: python -O keeps it)
    for line_ in ("MLA_REV_AG2_SPLIT = 83", 'if shard and shard.get("ag2_split"):', "SP.ag2_split_window_check(True, True)",
                  "torch.zeros(probe_rows(), 16, dtype=torch.int32)"):  # fmt: skip
        assert line_ in mk, line_
    assert re.search(r"^PROBE_ROWS_AG2S = 242\b", mk, re.M) and SP.AG2S_REV == 83
    # rev 84 GLM53_DSA_SHARD_AG1_OWNERPACK (default 0; on in tt/galaxy_defaults.py): 0 / 1 only, the 8x4 only, needs AGK
    # + AGB; engaged on t 8 / 16 at 8 lanes only (the AG2 split's builds; one off in t or lanes: not); stacks with the
    # AG2 split (each reads its own variable; an engaged build of both carries rev 84); the write ranges; the kernels' /
    # builders' text
    for k in (
        "GLM53_DSA_SHARD_AG1_OWNERPACK",
        "GLM53_DSA_SHARD_AG2_SPLIT",
        "GLM53_FS_ROW_BARRIER",
        "GLM53_DSA_DENSE_WINDOW",
    ):
        monkeypatch.delenv(k, raising=False)
    assert not SP.shard_ag1_ownerpack(8, False, False)
    monkeypatch.setenv("GLM53_DSA_SHARD_AG1_OWNERPACK", "1")
    assert SP.shard_ag1_ownerpack(8) and not SP.shard_ag1_ownerpack(2, False, False) and not SP.shard_ag2_split(8)
    for need in (dict(agk=False), dict(agb=False), dict(agk=False, agb=False)):
        with expect_error(
            ValueError, "GLM53_DSA_SHARD_AG1_OWNERPACK=1 needs GLM53_DSA_SHARD_AGK=1 and GLM53_DSA_SHARD_AGB=1"
        ):
            SP.shard_ag1_ownerpack(8, **need)
    monkeypatch.setenv("GLM53_DSA_SHARD_AG2_SPLIT", "1")
    assert SP.shard_ag2_split(8) and SP.shard_ag1_ownerpack(8)  # both on: they compose
    monkeypatch.delenv("GLM53_DSA_SHARD_AG1_OWNERPACK")
    assert SP.shard_ag2_split(8) and not SP.shard_ag1_ownerpack(8)
    monkeypatch.delenv("GLM53_DSA_SHARD_AG2_SPLIT")
    monkeypatch.setenv("GLM53_DSA_SHARD_AG1_OWNERPACK", "2")
    with expect_error(ValueError, "GLM53_DSA_SHARD_AG1_OWNERPACK=2: 0 or 1"):
        SP.shard_ag1_ownerpack(8)
    monkeypatch.delenv("GLM53_DSA_SHARD_AG1_OWNERPACK")
    eng1 = [(t, ln) for t in range(1, 65) for ln in (1, 2, 4, 8, 16) if SP.ag1_ownerpack_engaged(t, ln, True, True)]
    assert eng1 == [(8, 8), (16, 8)] == eng == list(SP.AG1P_SHAPES), eng1
    assert not SP.ag1_ownerpack_engaged(16, 8, False, True)
    assert not any(
        SP.ag1_ownerpack_engaged(t, ln, True, True) for t, ln in ((7, 8), (9, 8), (15, 8), (17, 8), (16, 4), (16, 16))
    )
    # it rides on the AG2 split per layer: an AG1P_SHAPES build of a layer that does not engage the split there (the
    # AG2 knob off; no ag2a lane core -- capped free cores, a sharer whose layer reserved none) is the knob-off build,
    # the reason logged once (ag1_ownerpack_skip; the capped reservations: the ag2a loop above)
    assert not any(SP.ag1_ownerpack_engaged(t, ln, True, False) for t, ln in SP.AG1P_SHAPES)
    assert SP.ag1_ownerpack_skip(16, 8, True, True) == SP.ag1_ownerpack_skip(16, 8, False, False) == ""
    assert SP.ag1_ownerpack_skip(16, 4, True, False) == SP.ag1_ownerpack_skip(32, 8, True, False) == ""
    for ok, why in (
        SP.ag2_split_reachable((1, 4, 8, 16), 7, 4, 32, at({}), env=env),
        SP.ag2_split_reachable((1, 4, 8, 16), 16, 4, 32, at({}), shared=False, env=env),
    ):
        e2 = SP.ag2_split_engaged(16, 8, ok)
        assert not ok and not SP.ag1_ownerpack_engaged(16, 8, True, e2), why
        want = f"the layer does not engage the AG2 split (no ag2a lane core: {why})"
        assert SP.ag1_ownerpack_skip(16, 8, True, e2, why) == want, why
    want = "the layer does not engage the AG2 split (GLM53_DSA_SHARD_AG2_SPLIT off)"
    assert SP.ag1_ownerpack_skip(8, 8, True, False) == want
    assert SP.ag1_ownerpack_writes([3, 0, 2], [0, 3, 3]) == [(0, 0, 3, 3), (2, 3, 512, 2)]
    assert SP.ag1_ownerpack_writes([0] * 8, [0] * 8) == [(7, 0, 512, 0)]  # a dense token: the last core zero-fills
    assert SP.ag1_ownerpack_writes([3, 0, 2], [0, 3, 3], mutate="no_tail")[-1] == (2, 3, 5, 2)
    assert SP.ag1_ownerpack_writes([3, 0, 2], [0, 3, 3], mutate="tail_short")[-1] == (2, 3, 511, 2)
    SP.ag1_ownerpack_header_check()
    with open(os.path.join(os.path.dirname(SP.KDIR), "galaxy_defaults.py")) as fh:
        assert '"GLM53_DSA_SHARD_AG1_OWNERPACK": "1",' in fh.read()  # (its drop rules: test_galaxy_defaults_shard_tail)
    for line_ in ("self.ag1p = SP.shard_ag1_ownerpack(self.P, SP.shard_agk(self.P), SP.shard_agb(self.P))",
                  "SP.ag1_ownerpack_header_check()", "ag1p = SP.ag1_ownerpack_engaged(t, nl, self.ag1p, ag2s)",
                  "why1 = SP.ag1_ownerpack_skip(t, nl, self.ag1p, ag2s, self.ag2s_why)", "self.ag2s_why = why",
                  "TPMlaShard: GLM53_DSA_SHARD_AG1_OWNERPACK=1, not engaged at t {t}, {nl} lanes: {why1}; ",
                  "kp1 = dict(kp, kp_owner=True) if ag1p else kp", "g1 = SP.ag1_ownerpack_gates(t, self.mk.chunks, nl)",
                  "objs=objs, x=xs, **rs1s_keys, **ag2s_keys, **ag1p_keys)",
                  'k0, want = o1.kp_owner_page(row1, 0), SP.agk_key_page(st["t"], geo.ag_blk(rank), 0)',
                  "TPMlaShard: GLM53_DSA_SHARD_AG1_OWNERPACK active"):  # fmt: skip
        assert line_ in tds, line_
    for line_ in ("MLA_REV_AG1_OWNERPACK = 84", '+ ([("MLA_DSA_SHARD_AG1_OWNERPACK", "1")] if ag1p else [])',
                  'ag1p = bool((shard or {}).get("ag1_ownerpack"))'):  # fmt: skip
        assert line_ in mk, line_
    assert SP.AG1P_REV == 84 and mk.index('if shard and shard.get("ag1_ownerpack"):') < mk.index(
        'if shard and shard.get("ag2_split"):'
    )  # (mla_rev: an engaged build of both knobs carries 84)


def test_sel2_capacity_bound():
    """rev 73 SEL2's packed 16-bit sums count a chip's closed local pools (one per KPOOL = 4 tokens): exact up to 65,535
    -- the 1 M cache on the 32-chip shard holds 8,192 per chip (ShardMap.local_cap); past ~8.4 M tokens the cache is
    refused where it is built (tt/stack_model.py allocate_kv_cache)"""
    import os

    from models.autoports.zai_org_glm_5_3_flash.tt.dsa_shard import ShardMap

    sm = ShardMap(32)
    assert SP.sel2_capacity_check(sm.local_cap(1 << 20)) == 8192
    assert SP.sel2_capacity_check(65535 * 4) == 65535
    with expect_error(ValueError, "65536 local pools per chip"):
        SP.sel2_capacity_check(65536 * 4)
    with expect_error(ValueError, "GLM53_DSA_SHARD_SEL2"):
        SP.sel2_capacity_check(sm.local_cap(9 << 20))
    with open(os.path.join(os.path.dirname(SP.KDIR), "stack_model.py")) as fh:
        assert "SP.sel2_capacity_check(page_tokens)" in fh.read()


@pytest.mark.parametrize("lanes", [1, 4, 8])
def test_sel2_matches_the_rounds(lanes):
    """rev 73 GLM53_DSA_SHARD_SEL2: the local select with packed report / pull sums, no per-round above counts (the
    cores count the keys their compactions drop upward and report them in the tie round) and per-owner quota chunks
    gives R8's prefixes, k_rem, both levels' sums per round, (quota, offset) pairs, header count, kept pairs and records
    bitwise -- the cores' upward drops equal the rounds' above counts -- for random, heavy-tie, all-equal (the bare
    probe's unwritten pool) and fp32-clustered keys, past 512 local pools up to 1 M's 8192 and at the edges.
    GLM53_DSA_SHARD_REXIT (the rounds end once the picked bucket is exactly the keys still needed): the same kept
    pairs, records, record offsets and header count with fewer messages, exits seen in rounds 0-2; the negative
    controls (the bucket left out of the reported counts -- caught on every exit --, an exit when the bucket holds one
    key more than needed, an exit on a base-0 bucket whose T wraps) change the records"""
    gen = torch.Generator().manual_seed(73 + lanes)
    rnd = random.Random(73 + lanes)
    exits, n_exits, caught = set(), 0, {"no_bucket": 0, "off_by_one": 0, "no_guard": 0}
    sizes = [0, 1, 511, 512, 513, 600, 1024, 2047, 4096, 8192] + rnd.sample(range(514, 8192), 10)
    for n in sizes:
        lq = torch.arange(n)
        for mode in ("random", "heavy", "equal", "clustered"):
            if mode == "random":
                keys = torch.randint(0, 1 << 32, (n,), generator=gen, dtype=torch.int64)
            elif mode == "heavy":
                keys = torch.randint(0, 4, (n,), generator=gen, dtype=torch.int64)
            elif mode == "equal":
                keys = torch.full((n,), 0x80000000, dtype=torch.int64)
            else:  # relu'd fp32 scores in a narrow band: the top bytes agree, the low ones decide
                keys = 0x3F000000 + torch.randint(0, 1 << 18, (n,), generator=gen, dtype=torch.int64)
            core_keys = SP.lane_core_keys(keys, lq, 64, lanes)
            want = SP.local_select(core_keys, 512, 8)
            got = SP.local_select_sel2(core_keys, 512)
            for key in ("T", "k_rem", "qpair", "n_rec", "kept", "records", "hists", "messages"):
                assert got[key] == want[key], (n, lanes, mode, key)
            assert got["gt"] == want["above"], (n, lanes, mode)
            rx = SP.local_select_sel2(core_keys, 512, rexit=True)
            for key in ("n_rec", "kept", "records"):
                assert rx[key] == got[key], (n, lanes, mode, key, rx["exit_round"])
            assert [o for _, o in rx["qpair"]] == [o for _, o in got["qpair"]], (n, lanes, mode)
            if rx["exit_round"] is not None:
                exits.add(rx["exit_round"])
                n_exits += 1
                assert rx["messages"] == rx["exit_round"] + 2 < got["messages"] and rx["k_rem"] == 0, (n, lanes, mode)
                assert all(q == 0 for q, _ in rx["qpair"]), (n, lanes, mode)
            for mut in caught:
                bad = SP.local_select_sel2(core_keys, 512, rexit=True, mut=mut)
                caught[mut] += (bad["records"], bad["n_rec"], bad["qpair"]) != (
                    got["records"],
                    got["n_rec"],
                    rx["qpair"],
                )
            assert SP.x_ag_chunk(got["records"], n_rec=got["n_rec"]) == SP.x_ag_chunk(
                want["records"], n_rec=want["n_rec"]
            )
    assert exits == {0, 1, 2}, exits
    assert caught["no_bucket"] == n_exits > 0 and all(caught.values()), (caught, n_exits)
    with expect_error(ValueError, "keys on the lane > 65535"):
        SP.local_select_sel2([[1] * 65536], 512)


def test_sel2_packed_sums_and_quota_chunks():
    """dsa_shard.hpp SEL2's packed sums are exact up to 65535 per count over the lane (64 cores x 1023 + 63 in one
    bin, 65535 from one core) and catch the carry past it; every owner's 16-B chunk holds its own (quota, offset) pair
    (sel2_quota_chunks: ix_dm0.cpp send_own) for odd / even core counts"""
    rnd = random.Random(7300)
    slots = [SP.sel2_pack([1023 + (c == 0) * 63] + [rnd.randrange(0, 64) for _ in range(15)]) for c in range(64)]
    out = SP.sel2_sum(slots)
    assert out[0] == 64 * 1023 + 63 == 65535
    assert SP.sel2_sum([SP.sel2_pack([65535] * 16)]) == [65535] * 16
    with expect_error(AssertionError, "carry between the halves"):
        SP.sel2_sum([SP.sel2_pack([65535] + [0] * 15), SP.sel2_pack([1] + [0] * 15)])
    with expect_error(AssertionError, ""):
        SP.sel2_pack([65536] + [0] * 15)
    for C in (1, 2, 7, 8, 16, 63, 64):
        qp = [(rnd.randrange(0, 600), rnd.randrange(0, 8192)) for _ in range(C)]
        assert SP.sel2_quota_chunks(qp) == qp, C


def test_sel2_knobs(monkeypatch):
    """GLM53_DSA_SHARD_SEL2: default off, the 8x4 only, 0 / 1 only, needs R8; GLM53_DSA_SHARD_REXIT (rev 86): default
    off, the 8x4 only, needs SEL2, reaches the stream dict; the kernels, mk_mla.py and tp_dsa_shard.py carry the same
    define / helper names (a renamed define would silently build knob-off)"""
    monkeypatch.delenv("GLM53_DSA_SHARD_SEL2", raising=False)
    assert not SP.shard_sel2(8)
    monkeypatch.setenv("GLM53_DSA_SHARD_SEL2", "1")
    assert SP.shard_sel2(8, r8=True) and not SP.shard_sel2(2, r8=False)
    with expect_error(ValueError, "needs GLM53_DSA_SHARD_R8=1"):
        SP.shard_sel2(8, r8=False)
    monkeypatch.setenv("GLM53_DSA_SHARD_SEL2", "on")
    with expect_error(ValueError, "GLM53_DSA_SHARD_SEL2=on: 0 or 1"):
        SP.shard_sel2(8)
    monkeypatch.delenv("GLM53_DSA_SHARD_REXIT", raising=False)
    assert not SP.shard_rexit(8)
    monkeypatch.setenv("GLM53_DSA_SHARD_REXIT", "1")
    assert SP.shard_rexit(8, sel2=True) and not SP.shard_rexit(2, sel2=False)
    with expect_error(ValueError, "needs GLM53_DSA_SHARD_SEL2=1"):
        SP.shard_rexit(8, sel2=False)
    monkeypatch.setenv("GLM53_DSA_SHARD_REXIT", "on")
    with expect_error(ValueError, "GLM53_DSA_SHARD_REXIT=on: 0 or 1"):
        SP.shard_rexit(8)
    assert SP.REXIT_REV == 86
    import os

    kd = os.path.join(SP.KDIR, "mla")
    for f, names in (
        ("ix_dm0.cpp", ("MLA_DSA_SHARD_SEL2", "sel2_sum", "send_own", "sel2_fine")),
        ("att_dsa_shard_dm1.cpp", ("MLA_DSA_SHARD_SEL2", "r8_hist_packed", "hist[1] = gt")),
        # rev 86 REXIT: the lines local_select_sel2(rexit=True) emulates (exit test, flag word, the owners' T and counts)
        (
            "ix_dm0.cpp",
            ("MLA_DSA_SHARD_REXIT", "rx_hb = h[e]", "k_rem == rx_hb && prefix != 0", "msg[2] = rx ? 1u : 0u"),
        ),
        ("att_dsa_shard_dm1.cpp", ("MLA_DSA_SHARD_REXIT", "[2] != 0", "prefix -= 1;", "gt += nsrc", "nsrc = 0;")),
        ("dsa_shard.hpp", ("MLA_DSA_SHARD_SEL2", "r8_hist_packed", "sel2_sum")),
    ):
        with open(os.path.join(kd, f)) as fh:
            src = fh.read()
        assert all(nm in src for nm in names), (f, names)
    with open(os.path.join(os.path.dirname(SP.KDIR), "mk_mla.py")) as fh:
        src = fh.read()
    assert '("MLA_DSA_SHARD_SEL2", "1")' in src
    assert '("MLA_DSA_SHARD_REXIT", "1")] if rexit' in src and "MLA_REV_REXIT = 86" in src
    assert "max(MLA_REV_IX_NOBATON, mla_rev(shard)) if nobaton" in src  # (a NOBATON verify build with REXIT: rev 86)
    with open(os.path.join(os.path.dirname(SP.KDIR), "tp_dsa_shard.py")) as fh:
        src = fh.read()
    assert "SP.shard_rexit(self.P, sel2)" in src and "rexit=rexit" in src


_NATIVE_FAB_CHILD = r"""
import os, sys
from unittest import mock

sys.modules["ttnn"] = mock.MagicMock()  # fabric_ar's module-level ttnn import only: nothing below calls it
from models.autoports.zai_org_glm_5_3_flash.tt import fabric_ar as FAR


def raises(exc, fn, *a):
    try:
        fn(*a)
    except exc:
        return True
    return False


# the B 32 build: every native width on the 32-row whole-tile phase, nothing joins ts, in both modes
b32 = {1: "p1", 4: "p4", 32: "p32"}
for m in FAR.NATIVE_FAB_MODES:
    assert FAR.pick(b32, 8, m) == "p32" and FAR.pick(b32, 16, m) == "p32" and FAR.pick(b32, 4, m) == "p4", m
    assert FAR.serves(32, 8, m) and FAR.serves(32, 16, m) and not FAR.serves(32, 4, m), m
    assert FAR.native_ts((8, 16), 32, m) == (), m
    assert raises(KeyError, FAR.pick, b32, 2, m), m  # t <= 4: only its own phase
# the B 16 build, "own": width 8 joins the sparse_dsa ts and runs on its own 8-row phase only
assert FAR.native_ts((8,), 16, "own") == (8,) and FAR.native_ts((), 16, "own") == ()
assert FAR.pick({4: "p4", 8: "p8", 16: "p16"}, 8, "own") == "p8"
assert raises(KeyError, FAR.pick, {4: "p4", 16: "p16"}, 8, "own")  # (the 11-12 stack_model.py:677 failure)
assert FAR.serves(8, 8, "own") and not FAR.serves(16, 8, "own")
# "pad": the chunk's packed 16-row phase (rows 8..15 padding), nothing joins ts
assert FAR.native_ts((8,), 16, "pad") == ()
assert FAR.pick({4: "p4", 16: "p16"}, 8, "pad") == "p16" and FAR.serves(16, 8, "pad")
assert FAR.pick({4: "p4", 8: "p8", 16: "p16"}, 8, "pad") == "p8"  # its own phase first
assert not FAR.serves(16, 4, "pad") and not FAR.serves(8, 16, "pad") and FAR.serves(32, 8, "pad")
# an 8-row phase sits between the served 4- and 16-row ones: packed bytes per tile / lane pseudo-tiles
assert [(FAR.packed_bytes_per_tile(b), FAR.LANE_TILES * FAR.packed_bytes_per_tile(b) // 2048) for b in (4, 8, 16)] == [
    (256, 8), (512, 16), (1024, 32)]
# the env knob
os.environ.pop("GLM53_STACK_NATIVE_FAB", None)
assert FAR.native_fab_mode() == "own"
os.environ["GLM53_STACK_NATIVE_FAB"] = "pad"
assert FAR.native_fab_mode() == "pad" and FAR.pick({16: "p16"}, 8) == "p16"
os.environ["GLM53_STACK_NATIVE_FAB"] = "wide"
assert raises(ValueError, FAR.native_fab_mode)
print("NATIVE_FAB_OK")
"""


def test_native_width_fabric_policy():
    """GLM53_STACK_NATIVE_FAB (tt/fabric_ar.py serves / pick / native_ts: decode width 8 on the B 16 build, whose full
    width has no 32-row phase): the B 32 build unchanged; "own" = width 8's own phases (in the sparse_dsa ts), "pad" =
    the chunk's packed phase. fabric_ar imports ttnn at module level, so it runs in a child with a stub ttnn (this
    process stays ttnn-free: test_zz below)."""
    import os
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[4]
    env = dict(os.environ, PYTHONPATH=str(root))
    env.pop("GLM53_STACK_NATIVE_FAB", None)
    r = subprocess.run([sys.executable, "-c", _NATIVE_FAB_CHILD], cwd=str(root), env=env, capture_output=True,
                       text=True, timeout=300)  # fmt: skip
    assert r.returncode == 0 and "NATIVE_FAB_OK" in r.stdout, (r.returncode, r.stdout[-2000:], r.stderr[-4000:])


# ---- the DRAM-bank reader placement on a heterogeneously harvested Galaxy (tt/reader_place.py, GLM53_MK_READER_PLACE)
GRID = (12, 10)  # the 8x4 Galaxy's common compute grid (logical)
# per bank: (side, optimal logical row); the west banks' worker column is logical 0 on every chip, the east banks' is the
# first active column east of physical x 9 = 7 - (the chip's harvested columns west of it): 5, 6 or 7
_BANK_ROWS = {0: 9, 1: 1, 2: 7, 3: 3, 4: 9, 5: 1, 6: 7, 7: 3}


def _galaxy_opts(seed: int = 0, chips: int = 32, east=(5, 6, 7)):
    rng = random.Random(seed)
    per = []
    for _ in range(chips):
        ex = rng.choice(east)
        per.append({b: (0 if b < 4 else ex, _BANK_ROWS[b]) for b in range(8)})
    return [per[0]] + per  # [reference chip, then every chip]


def _port_like(ref: dict, grid: tuple, readers: int) -> list:
    """mk_readers._port_assignments on plain tuples: the reference chip's optimal core per bank, then per bank the
    nearest free core by logical Manhattan distance (ties: the lower x, then the lower y)"""
    out = [(ref[b], b, 0) for b in sorted(ref)]
    taken = {c for c, _, _ in out}
    free = [(x, y) for x in range(grid[0]) for y in range(grid[1]) if (x, y) not in taken]
    mine = {b: [ref[b]] for b in sorted(ref)}
    for idx in range(1, readers):
        for b in sorted(ref):
            best = min(free, key=lambda xy: min(abs(xy[0] - x) + abs(xy[1] - y) for x, y in mine[b]))
            free.remove(best)
            mine[b].append(best)
            out.append((best, b, idx))
    return out


def _reader_place_noc0_east(mode, readers, seed):
    """every placed reader sits at or east of its bank's optimal column and at or below its optimal row on EVERY chip
    (NOC 0 read data never wraps); one core per (bank, index); the port's order (index-major, bank-minor)"""
    opts = _galaxy_opts(seed)
    chips = opts[1:]
    a = RP.plan(opts, GRID, readers, mode)
    assert [(b, i) for _, b, i in a] == [(b, i) for i in range(readers) for b in range(8)]
    assert len({c for c, _, _ in a}) == len(a) == 8 * readers
    assert all(0 <= x < GRID[0] and 0 <= y < GRID[1] for (x, y), _, _ in a)
    assert RP.wrapped(a, chips) == [0] * len(chips)
    assert RP.north(a, chips) == [0] * len(chips)
    base = RP.mesh_base(opts, list(range(8)))
    assert [c for c, _, i in a if i == 0] == [base[b] for b in range(8)]
    if mode == "row":  # the bank's readers along its row at +x (4 per side fit in a 12-wide row)
        for b in range(8):
            cells = sorted(c for c, bb, _ in a if bb == b)
            assert [c[1] for c in cells] == [base[b][1]] * readers
            assert [c[0] for c in cells] == list(range(base[b][0], base[b][0] + readers))


def _reader_place_port_wraps():
    """the port's placement (the reference chip's optimal cores + nearest logical neighbours) puts readers west of /
    above their bank's optimal core on chips harvested unlike the reference: the case GLM53_MK_READER_PLACE removes"""
    opts = _galaxy_opts(0)
    chips = opts[1:]
    port = _port_like(opts[0], GRID, 3)
    w, n = RP.wrapped(port, chips), RP.north(port, chips)
    assert max(w) > 0 and sum(n) > 0, (w, n)
    # a homogeneous mesh whose east column is the reference's: the port's base readers are fine, its extras still go
    # west / north (ties to the lower x, then the lower y)
    homo = _galaxy_opts(0, east=(6,))
    port_h = _port_like(homo[0], GRID, 3)
    assert RP.wrapped([c for c in port_h if c[2] == 0], homo[1:]) == [0] * 32
    assert max(RP.wrapped(port_h, homo[1:])) + max(RP.north(port_h, homo[1:])) > 0


def _reader_place_errors():
    """RP.plan refuses a base column past the grid, too few free cores and an unknown mode"""
    opts = _galaxy_opts(0)
    with expect_error(ValueError, "outside the 2 x 2 grid"):
        RP.plan(opts, (2, 2), 1, "row")  # the east banks' base column is past a 2-wide grid
    with expect_error(ValueError, "no free core for bank"):
        RP.plan(_galaxy_opts(0, east=(1,)), (2, 10), 3, "row")  # 24 readers on 20 cores
    with expect_error(ValueError, "GLM53_MK_READER_PLACE='diag'"):
        RP.plan(opts, GRID, 2, "diag")


# ---- kda_rec v2 value-column split (GLM53_REC_SPLIT_VERIFY, tt/spec_mtp.py rec_split; kernels/kda_rec): the index maps
# as the kernels write them (page / CB-tile expressions read from the sources and evaluated here)


def _rec_src(name: str) -> str:
    import os

    path = (
        os.path.join(SP.KDIR, "kda_rec", name) if name != "kda_rec.py" else os.path.join(os.path.dirname(SP.KDIR), name)
    )
    with open(path) as fh:
        return fh.read()


def _rec_v2_part(src: str) -> str:
    """the REC_V2 kernel_main of a kda_rec kernel source (reader / compute: up to the v1 kernel_main)"""
    i = src.index("#if defined(REC_V2)\n// Stage 14c v2")
    return src[i : src.index("\n#else\nvoid kernel_main()", i)]


def _rec_plane_off(p: int, t: int) -> int:  # kda_rec_common.hpp plane_off: fp32 word of DST plane p, lane t
    return (p >> 3) * 256 + (((p & 7) >> 1) * 4 + (t >> 3)) * 16 + 2 * (t & 7) + (p & 1)


def _rec_val_pl(j: int) -> tuple:  # kda_rec_common.hpp val_off(0, j) as (plane, lane)
    return j >> 5, 8 * (2 * ((j >> 4) & 1) + (j & 1)) + ((j >> 1) & 7)


def _kda_rec_v2_split_maps(spread):
    """kda_rec v2 at REC_SPREAD s (core hc = head hc / s, value block hc % s, VTC = 4 / s value tiles): the reader's
    state reads (prefetch + item loop), the writer's state writes and the compute's DST slots cover every state tile of
    every (row, head) exactly once, page <-> CB tile round-trips, s = 1 is today's page order; the value side keeps its
    lanes (plane - 2 blk); the o exchange (writer: first 256 B of the packed OD tile) is exactly DST planes 0..1; the
    norm sums block 0's then block 1's o planes (global value-tile order on both cores)."""
    H, Kt, Vt, KV, rows = 2, 4, 4, 16, 16
    VTC = Vt // spread
    rd, wr, cp = (_rec_v2_part(_rec_src("reader.cpp")), _rec_src("writer.cpp"), _rec_v2_part(_rec_src("compute.cpp")))
    # reader: {.page_id = <page>}, {.offset_bytes = (<tile>) * tb} (src0 = the prefetch, srow = the item loop)
    reads = re.findall(r"\{\.page_id = ([^}]+)\},\s*\{\.offset_bytes = \(([^)]+)\) \* tb\}", rd)
    assert [p.split(" ")[0] for p, _ in reads] == ["src0", "srow"], reads
    # writer: {.offset_bytes = (<tile>) * tb32}, {.page_id = <page>}
    writes = re.findall(r"\{\.offset_bytes = \(([^)]+)\) \* tb32\},\s*\{\.page_id = ([^}]+)\}", wr)
    assert len(writes) == 1, writes
    ((w_tile, w_page),) = writes
    c_tile = re.findall(r"copy_tile\(CB_S0, ([^,]+), ni\)", cp)
    p_tile = re.findall(r"pack_tile<true>\(ni, CB_ST, ([^)]+)\)", cp)
    assert set(c_tile) == {"mi * VTC + ni"} and p_tile == ["mi * VTC + ni"], (c_tile, p_tile)
    for srow in range(rows):
        seen = {}
        for hc in range(H * spread):
            h, blk = hc // spread, hc % spread
            item = srow * H + h
            env = dict(H=H, KV=KV, Vt=Vt, VTC=VTC, h=h, blk=blk, src0=srow, srow=srow, item=item)
            for mi in range(Kt):
                for nl in range(VTC):
                    env.update(mi=mi, nl=nl, ni=nl)
                    pages = {eval(p, {}, env) for p, _ in reads}
                    tiles = {eval(t, {}, env) for _, t in reads}
                    assert len(pages) == 1 and len(tiles) == 1, (pages, tiles)
                    page, tile = pages.pop(), tiles.pop()
                    # the writer puts CB tile `tile` back to `page`; the compute's DST slot nl holds that tile
                    assert eval(w_tile, {}, env) == tile and eval(w_page, {}, env) == page, (hc, mi, nl)
                    assert eval(c_tile[0], {}, env) == tile
                    assert page == item * KV + mi * Vt + blk * VTC + nl  # state tile (mi, global value tile)
                    assert tile < Kt * VTC and page not in seen, (page, seen.get(page))
                    seen[page] = (hc, mi, nl)
                    if spread == 1:  # today's order: page srow * H * KV + h * KV + i at CB tile i
                        assert tile == mi * Vt + nl and page == srow * H * KV + h * KV + tile
        assert sorted(seen) == list(range(srow * H * KV, (srow + 1) * H * KV))  # every tile of the row, once
    # value side: core block blk scatters value j (global) to u-layout position j - 64 blk (val_off(V2_V, local))
    assert "vec[val_off(V2_V, j)] = sc[3 * ROW / 4 + c0 + j]" in rd and "w[val_off(0, j)] = sc[c0 + j]" in rd
    assert "const uint32_t c0 = blk * VC;" in rd and "constexpr uint32_t VC = VTC * 32;" in rd
    for blk in range(spread):
        pos = set()
        for loc in range(VTC * 32):
            j = blk * VTC * 32 + loc
            (pl, ln), (pg, lg) = _rec_val_pl(loc), _rec_val_pl(j)
            assert ln == lg and pl == pg - VTC * blk and 0 <= pl < VTC, (j, pl, ln)
            pos.add(_rec_plane_off(12 + pl, ln))
        assert pos == {_rec_plane_off(12 + p, t) for p in range(VTC) for t in range(32)}  # every lane once
    # the o exchange: 256 B of the packed OD tile = DST planes 0..1 (the core's two o tiles), nothing else
    assert "XBYTES = 256" in wr
    first = {4 * _rec_plane_off(p, t) + b for p in range(2) for t in range(32) for b in range(4)}
    assert first == set(range(256))
    assert all(4 * _rec_plane_off(p, t) >= 256 for p in range(2, 32) for t in range(32))
    # the norm's planes: block 0's o in slot 2, block 1's in slot 3 on BOTH cores -> global tiles 0, 1, 2, 3
    assert "copy_tile(CB_DELTA, 0, 2 + blk)" in cp and "copy_tile(CB_PIN, 0, 3 - blk)" in cp
    assert "(NORM_EPS_BITS, INV_V_BITS, VTC, 2 * v2::PT, 2 * v2::PT + 1, 3 * v2::PT, 3 * v2::PT + 1)" in cp
    for blk in range(2):
        holder = {2 + blk: blk, 3 - blk: 1 - blk}  # DST slot -> the block whose o it holds
        assert [2 * holder[pl // 32] + pl % 32 for pl in (64, 65, 96, 97)] == [0, 1, 2, 3]


def _kda_rec_methods() -> dict:
    """KdaRec._hc / _items / _peers compiled from tt/kda_rec.py's source (the module imports ttnn at module level)"""
    import ast

    tree = ast.parse(_rec_src("kda_rec.py"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KdaRec")
    fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("_hc", "_items", "_peers")]
    assert sorted(n.name for n in fns) == ["_hc", "_items", "_peers"], [n.name for n in fns]
    ns: dict = {}
    exec(compile(ast.Module(body=fns, type_ignores=[]), "kda_rec.py", "exec"), ns)
    return ns


def _kda_rec_v2_split_cores_and_cbs():
    """TP32 speculative verify (8 user groups x K + 1 = 2 chained rows, 2 heads per chip): the split's 8 x 2 x 2 = 32
    kda_rec cores (KdaRec._hc / _items / _peers run from kda_rec.py's source, KdaPre.consumers, the o_proj wait count
    h * spread * ug) as plain t = 16's 16 x 2 x 1; odd user-group counts (3, 5) with rows % ug != 0 (a short last group,
    an empty one): every core of a group runs the group's rows and the groups tile [0, rows) once; the v2 exchange CBs
    (CB_PSUM = REC_CB0 + 1, CB_PIN = cb_x0 + 3, 2 item slots), never MkStack's ARG_CB and inside the per-layer rewind
    ranges the owner kernels declare (mk::cb_rewind_range in owner_dm0 / owner_dm1 / owner_c); REC_RMS_SEM restarts
    after the last item."""
    import os
    from types import SimpleNamespace

    KR = _kda_rec_methods()
    h = 2
    for ug, spread, rows in ((8, 2, 16), (16, 1, 16), (3, 2, 16), (3, 1, 8), (5, 2, 16)):
        hs = h * spread
        n_active = hs * ug
        assert h * spread * ug == n_active <= 64  # the o_proj readers' SEM_ON count
        if ug in (8, 16):
            assert n_active == 32
        me = SimpleNamespace(ug=ug, hs=hs, n_active=n_active, spread=spread,
                             core_list=[SimpleNamespace(x=c, y=0) for c in range(64)],
                             device=SimpleNamespace(worker_core_from_logical_core=lambda c: c))  # fmt: skip
        per = -(-rows // ug)
        cores = {}
        for c in range(n_active):
            hc, it = KR["_hc"](me, c), KR["_items"](me, c, rows)
            b0, n = it >> 16, it & 0xFFFF
            g0 = (c // hs) * hs
            head, blk = divmod(c - g0, spread)
            assert hc == c % hs and (hc // spread, hc % spread) == (head, blk)
            peers = KR["_peers"](me, c)[0::2]  # (x, y) pairs; the stand-in's x is the core
            assert peers == [g0 + head * spread + p for p in range(spread) if p != blk]
            assert all(q // hs == c // hs and (q % hs) // spread == head for q in peers)
            assert b0 == min((c // hs) * per, rows)
            cores[(c // hs, head, blk)] = (b0, n)
        assert len(cores) == n_active
        assert KR["_hc"](me, n_active) == n_active and KR["_items"](me, n_active, rows) == rows  # (idle cores)
        groups = {u: {v for k, v in cores.items() if k[0] == u} for u in range(ug)}
        assert all(len(v) == 1 for v in groups.values()), groups  # every core of a group: the group's rows
        spans = [r for u in range(ug) for b0, n in groups[u] for r in range(b0, b0 + n)]
        assert spans == list(range(rows)), (ug, rows, groups)
        if rows % ug == 0:
            assert all(n == per for _, n in cores.values())
            assert sorted({b0 for b0, _ in cores.values()}) == list(range(0, rows, per))
        for hh in range(h):  # KdaPre.consumers: head hh's rec cores u h rs + hh rs + j = every core of head hh
            cons = {u * h * spread + hh * spread + j for u in range(ug) for j in range(spread)}
            assert cons == {c for c in range(n_active) if (c % hs) // spread == hh}
    hdr, py, wr = _rec_src("kda_rec_common.hpp"), _rec_src("kda_rec.py"), _rec_src("writer.cpp")
    assert "#if defined(REC_V2)" in hdr and "#define REC_CB_PSUM (REC_CB0 + 1)" in hdr
    assert 'c("K", FP32, t32, 1),' in py  # the v2 spread CB list: PSUM at cb_base + CB["K"]
    with open(os.path.join(os.path.dirname(SP.KDIR), "mk_stack.py")) as fh:
        arg_cb = int(re.search(r"^ARG_CB = (\d+)", fh.read(), re.M).group(1))  # MkStack's argument-row CB
    ranges = []
    for name in ("owner_dm0.cpp", "owner_dm1.cpp", "owner_c.cpp"):  # the stack's per-layer CB rewinds
        with open(os.path.join(SP.KDIR, "mk", name)) as fh:
            calls = re.findall(r"\bmk::cb_rewind_range\(\s*(\d+)\s*,\s*(\d+)\s*\)", fh.read())
        ranges.append(sorted({(int(a), int(n)) for a, n in calls}))
    assert ranges[0] and ranges[0] == ranges[1] == ranges[2], ranges
    rewound = {c for a, n in ranges[0] for c in range(a, a + n)}
    assert arg_cb not in rewound, (arg_cb, ranges[0])
    for cb_base, cb_x0 in ((50, 14), (0, 14)):  # the megakernel owners' REC_CB0 / REC_CB_X0, standalone
        psum, pin = cb_base + 1, cb_x0 + 3
        assert arg_cb not in (psum, pin) and {psum, pin} <= rewound, (psum, pin, ranges[0])
    assert "noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rms_sem), 0);" in wr


def test_zz_no_ttnn_was_imported_by_the_suite():
    """The unit CI runs this file without the root conftest: a host suite must never pull ttnn in (it would open
    every chip of the box beside a running mesh job)."""
    assert "ttnn" not in sys.modules
