# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-M (D-759), CPU only: the 32-row row-group expert kernel (``cmm`` rows 32: 4 cores per DRAM-reader, one 8-row block each, weights multicast).
Host gates: placement of the groups, class geometry, the off path (rows 8 / 16 and the compute kernels byte-identical to K2a), the writers' row / page address
map, and a model of the credit / valid multicast protocol that finds the known hazards (mutants must FAIL).
Mock env, host only:  PYTHONPATH=<tree> TT_METAL_MOCK_CLUSTER_DESC_PATH=.../blackhole_P150.yaml nice -n 19 taskset -c 4-7 python -m pytest --noconftest -p no:cacheprovider <this file>."""

import hashlib
import random
import re
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stream as xs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cmm

KD = xs.KERNEL_DIR


# ---------------------------------------------------------------- placement
def noc_x(x, gap_after=6):
    """a Blackhole-like translation: columns after `gap_after` jump over two non-worker columns (virtual x not contiguous across the gap)"""
    return x + 1 + (2 if x > gap_after else 0)


NOC = lambda c: (noc_x(c[0]), c[1] + 2)  # noqa: E731
OPT = [
    (0, 1),
    (0, 3),
    (0, 5),
    (0, 7),
    (11, 1),
    (11, 3),
    (11, 5),
    (11, 7),
]  # a reader core per bank, left / right edge rows


def _windows(grid=(12, 10), per_bank=2, group=4, exclude=()):
    return xs.group_placement(OPT, grid, NOC, per_bank, group, exclude)


def _check_windows(p, group=4, grid=(12, 10)):
    cells = [c for b in p for w in p[b] for c in w]
    assert len(cells) == len(set(cells))
    assert len(cells) == 8 * 2 * group or len(p) < 8
    for b in p:
        for w in p[b]:
            ys = {c[1] for c in w}
            xs_ = sorted(c[0] for c in w)
            assert len(ys) == 1 and xs_ == list(range(xs_[0], xs_[0] + group))
            n = [NOC(c)[0] for c in sorted(w)]
            assert all(q == p_ + 1 for p_, q in zip(n, n[1:])), "a multicast rectangle spans a non-worker column"
            assert all(0 <= c[0] < grid[0] and 0 <= c[1] < grid[1] for c in w)
            assert w[0] == min(
                w
            ), "the sender is the LOW-x end: the NoC0 multicast runs east over the receivers only (no west send / wrap)"
            assert list(w) == sorted(w), "receivers ascend in x (rectangle = receivers only, east of the sender)"


def test_group_placement_full_and_harvested_grid():
    for grid in ((12, 10), (11, 10)):
        _check_windows(_windows(grid), grid=grid)


def test_group_placement_sender_is_nearest_the_bank_worker():
    p = _windows()
    for b, (wx, wy) in enumerate(OPT):
        s = p[b][0][0]
        assert s[1] == wy and (
            abs(s[0] - wx) <= 1 or wx > 5 and s[0] == 8
        )  # first window of a bank: its own row, the sender (low-x end) as near the optimal core as a window allows


def test_group_placement_honours_excluded_cores_and_refuses_an_impossible_grid(expect_error):
    ex = [(x, y) for x in (0, 11) for y in range(10)]
    p = _windows(exclude=ex)
    assert not {c for b in p for w in p[b] for c in w} & set(ex)
    with expect_error(AssertionError, match="no free window"):
        xs.group_placement(OPT, (4, 3), NOC, 2, 4, ())


def test_group_placement_mutant_gap_straddle_is_caught(expect_error):
    # logical 5..8 -> virtual 6, 7, 8, 12: the window checker must refuse a window across the non-worker columns
    with expect_error(AssertionError, match="non-worker column"):
        _check_windows({0: [[(5, 1), (6, 1), (7, 1), (8, 1)]], 1: []}, group=4)


def test_group_placement_fallback_other_bank_order(monkeypatch):
    # a grid where the greedy bank order 0..7 fragments the rows but another order fits: 8 banks x 1 window of 4 on a 5 x 4 grid whose
    # excluded cores leave exactly one window per row (windows x = 1..4 on rows 0, 1, 3 and x = 0..3 on row 2, 8 windows impossible: use 4 banks)
    opt = [(0, 0), (4, 0), (0, 3), (4, 3)]
    p = xs.group_placement(opt, (5, 4), lambda c: (c[0] + 1, c[1] + 2), 1, 4, exclude=[(0, 0), (0, 1), (4, 2), (4, 3)])
    assert sorted(w[0][1] for b in p for w in p[b]) == [0, 1, 2, 3]  # one window per row, all four banks placed


def _real_mesh():
    """the real Blackhole p300 worker map: mock cluster descriptor of the QB2 (TT_METAL_MOCK_CLUSTER_DESC_PATH), chip 0"""
    import os

    if not os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        pytest.skip("TT_METAL_MOCK_CLUSTER_DESC_PATH not set (bh_qb2_p300_cluster_desc.yaml)")
    return ttnn.open_device(device_id=0)


def test_group_placement_on_the_real_p300_worker_map():
    """11 x 10 logical workers, virtual x 1..7 then 10..13 (columns 8, 9 are not workers): 16 groups of 4 = 64 cores, every window 4 consecutive virtual x in
    one row, sender low-x, receivers one rectangle east of it, rectangle never spans the gap; no core used twice."""
    d = _real_mesh()
    try:
        g = d.compute_with_storage_grid_size()
        vx = [int(d.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x) for x in range(g.x)]
        assert any(b - a > 1 for a, b in zip(vx, vx[1:])), f"expected a worker-column gap in {vx}"
        for readers in (2,):
            op = xs._BankStreamOp(d, readers, group=4)
            assert len(op.groups) == 16 and len(op.assignments) == 64
            seen = set()
            for grp in op.groups:
                cells = grp["cells"]
                nx = [int(d.worker_core_from_logical_core(ttnn.CoreCoord(*c)).x) for c in cells]
                ny = {int(d.worker_core_from_logical_core(ttnn.CoreCoord(*c)).y) for c in cells}
                assert len(ny) == 1 and nx == list(range(nx[0], nx[0] + 4)), (
                    cells,
                    nx,
                )  # 4 consecutive virtual x in one row
                x_lo, y_lo, x_hi, y_hi = grp["rect"]
                assert (x_lo, x_hi) == (nx[1], nx[3]) and y_lo == y_hi == ny.pop()  # receivers only
                assert (
                    grp["sender_noc"][0] < x_lo
                )  # the sender is west of the rectangle: NoC0 runs east, no wrap, sender not inside
                assert not seen & set(cells)
                seen |= set(cells)
            assert (
                op.rg_args[op.groups[0]["cells"][0]][0] == 0 and op.rg_args[op.groups[0]["cells"][3]][0] == 3
            )  # roles 0 (sender), 1..3
    finally:
        ttnn.close_device(d)


# ---------------------------------------------------------------- class geometry on a fake mesh
class FakeMesh:
    def __init__(self, grid=(12, 10)):
        self.grid = grid

    def dram_grid_size(self):
        return SimpleNamespace(x=8, y=1)

    def get_optimal_dram_bank_to_logical_worker_assignment(self, noc, coord):
        return {b: ttnn.CoreCoord(*c) for b, c in enumerate(OPT)}

    def compute_with_storage_grid_size(self):
        return SimpleNamespace(x=self.grid[0], y=self.grid[1])

    def worker_core_from_logical_core(self, c):
        nx, ny = NOC((int(c.x), int(c.y)))
        return SimpleNamespace(x=nx, y=ny)


def test_gate_up_rows32_geometry():
    gu = cmm.GateUpStreamCmm(FakeMesh(), 2048, 512, 64, rows=32, readers=2)
    assert (gu.tile, gu.nblk, gu.group, gu.pairs, gu.it) == (8, 4, 4, 1, 16)
    assert len(gu.assignments) == 64 and len(gu.groups) == 16
    assert sorted(gu.blk.values()) == sorted([0, 1, 2, 3] * 16)
    senders = [c for c, m in gu.blk.items() if m == 0]
    assert len(senders) == 16 and all(gu.rg_args[c][0] == 0 for c in senders)  # role 0 = sender
    for g in gu.groups:
        assert [gu.rg_args[c][0] for c in g["cells"]] == [
            0,
            1,
            2,
            3,
        ]  # roles: sender, receivers 1..3 (one credit counter each)
        r = g["rect"]
        assert r[1] == r[3] and r[2] - r[0] == 2  # the 3 receivers: one row segment
    # every column pair (act pages col0 + p) has exactly one owner group
    owners = {(g["bank"], g["r"]) for g in gu.groups}
    assert len(owners) == 16


def test_down_rows32_geometry_and_dest():
    dn = cmm.DownStreamCmm(FakeMesh(), 2048, 512, 64, rows=32, readers=2)
    assert (dn.group, dn.cols, dn.ht) == (4, 4, 64) and len(dn.assignments) == 64


def test_rows32_needs_shared_and_the_act_layout_of_all_blocks(expect_error):
    dn = cmm.DownStreamCmm(FakeMesh(), 2048, 512, 64, rows=32, readers=2)
    t = lambda dt, lay, sh: SimpleNamespace(dtype=dt, layout=lay, shape=sh)  # noqa: E731
    act = t(ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (64 * 4 * 16, 8 * 32))
    ids = t(ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, (1, 128))
    w = t(ttnn.bfloat4_b, ttnn.TILE_LAYOUT, (1,))
    with expect_error(AssertionError, match="shared"):
        dn.check_tensors(act, ids, w, t(ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (64, 8 * 32)))
    gu = cmm.GateUpStreamCmm(FakeMesh(), 2048, 512, 64, rows=32, readers=2)
    assert gu.nblk * 64 * gu.it == 64 * 4 * 16  # act_tensor(rows=32) pages


def test_rows_ok_and_group_of():
    assert 32 in cmm.ROWS_OK and cmm._group_of(32) == 4
    assert all(cmm._group_of(r) == 1 for r in (2, 4, 8, 16))


# ---------------------------------------------------------------- the off path is the K2a program
def test_defines_off_path_has_no_row_group():
    for rows in (8, 16):
        t, nb = cmm._geom(rows)
        d = dict(cmm._defines(t, 64, nblk=nb, bufs=4 if nb > 1 else 0))
        assert "RG_BLOCKS" not in d and d["ROWS"] == "8" and (d.get("NBLK") == "2") == (rows == 16)
    d = dict(cmm._defines(8, 64, nblk=1, rg=4))
    assert d["RG_BLOCKS"] == "4" and "NBLK" not in d and d["ROWS"] == "8"


def test_compute_kernels_are_byte_identical_to_k2a():
    """the row-group core runs the unchanged NBLK = 1 compute kernels: pinned by hash (a K-M edit to them must be a deliberate, re-gated change)"""
    pins = {
        "xg_cmm_compute.cpp": "3bd2ae55b775e8b069242e1e68642fa854b3b80df8c5fddcb64e48ab83b80ee4",
        "xd_cmm_compute.cpp": "f222ecfbb67eeae954214a7d8db7f61c225bddf2a5325cd025386691a7ff458e",
        "xs_route.h": "f769ceb7a2f3a311907045ef6d707581a233e1ff995292647dbb3756bac9d832",
    }
    for f, h in pins.items():
        assert hashlib.sha256((KD / f).read_bytes()).hexdigest() == h, f


def test_rg_only_edits_are_behind_the_define():
    """readers / writers: every K-M line is under RG_BLOCKS or computes the same thing with kTot = NBLK, blk0 = 0 (static pins)"""
    for f in ("xg_reader.cpp", "xd_reader.cpp"):
        s = (KD / f).read_text()
        assert (
            s.count("#ifdef RG_BLOCKS") >= 2 and "RG_SEND(trid_to_wait)" in s and "constexpr uint32_t kTot = NBLK;" in s
        )
    for f in ("xg_cmm_writer.cpp", "xd_cmm_writer.cpp"):
        s = (KD / f).read_text()
        assert "const uint32_t blk0 = 0;" in s and "constexpr uint32_t kTot = NBLK;" in s


# ---------------------------------------------------------------- the writers' address map (model of the kernels' arithmetic)
def face_off(m, rows=8):
    return ((m * rows) // 16) * 1024 + ((m * rows) % 16) * 32


def test_block_row_pieces_partition_the_output_tile():
    """4 blocks x 2 pieces (face_off, face_off + 512) of 256 B cover the 2048 B 32 x 32 tile exactly once: no overlap (the 4 cores of a group share each out page)"""
    cover = []
    for m in range(4):
        for off in (face_off(m), face_off(m) + 512):
            cover.extend(range(off, off + 256))
    assert sorted(cover) == list(range(2048))


def test_act_pages_and_score_rows_are_a_bijection():
    A, it, kTot = 7, 16, 4
    pages = [(j * kTot + m) * it + c for j in range(A) for m in range(kTot) for c in range(it)]
    assert sorted(pages) == list(range(A * kTot * it))
    # score row of block m = row[m * 8 + r]: rows 0 .. 31 once
    assert sorted(m * 8 + r for m in range(4) for r in range(8)) == list(range(32))


def test_writer_kernels_use_the_block_index_everywhere():
    """mutant: a writer that keeps the K2a index (no blk0) would send every group core to block 0: the sources show every block-dependent address with blk0"""
    xg = (KD / "xg_cmm_writer.cpp").read_text()
    assert "face_off(blk0 + m)" in xg and "row[(blk0 + m) * ROWS + r]" in xg and "(j * kTot + blk0 + m) * it" in xg
    assert not re.search(
        r"face_off\(m\)\s*[,)]", xg.split("auto face_off")[1].split("\n", 1)[1]
    )  # no K2a-form call left
    xd = (KD / "xd_cmm_writer.cpp").read_text()
    assert xd.count("face_off(blk0 + m)") == 4 and "(j * kTot + blk0 + m) * it" in xd
    assert "kStageTile = kLive < 32" in xd  # no whole-tile shared copy at 32 live rows (4 cores share the page)


# ---------------------------------------------------------------- the multicast protocol (rg_mc.h) as a model
class Core:
    def __init__(self, n):
        self.slot = [None] * n  # chunk id in the slot (None = free)
        self.visible = []  # chunks pushed (compute may consume), in order
        self.popped = 0
        self.ready = 0  # receivers: the valid counter word


MUTANTS = (
    "no_credit_wait",  # sender mcasts without waiting for the credits
    "valid_overtakes",  # the valid word is delivered before the data
    "grant_before_reserve",  # credit granted without cb_reserve_back
    "window_too_deep",  # one credit more than the reserve covers
    "shared_credit_sum",  # ONE summed credit counter instead of one per receiver (look-ahead credits of a fast receiver stand in for a slow one)
    "no_flush",  # no noc_async_writes_flushed: chunk pushed / slot reused while the mcast still has to read the source
    "num_dests_low",  # mcast reaches n_recv - 1 receivers
    "num_dests_high",  # num_dests = n_recv + 1: the mcast never completes
    "sender_in_rect",  # sender inside the destination rectangle: it overwrites its own slot with a late copy
)


def run_protocol(seed, nrecv=3, chunks=40, ring=3, mutant=None, slow_compute=1):
    """Random-schedule model of rg_mc.h.  Returns (ok, why).  Actors are generators that yield between NoC / CB primitives; the scheduler picks a random runnable one.
    NoC: the data + valid word of one multicast leave the sender (the `depart` actor = noc_async_writes_flushed completes) and then travel one FIFO per
    receiver (in order, 'linked'), landing as separate events.  Credit window W = ring - 1 (receive<kRing> in rg_mc.h), one credit counter per receiver.
    """
    rnd = random.Random(seed)
    snd, rcv = Core(ring), [Core(ring) for _ in range(nrecv)]
    cores = [snd] + rcv
    noc = [
        [] for _ in range(nrecv + 1)
    ]  # per receiver FIFO of ('data', slot, q) / ('valid', q); [nrecv] = the sender itself (sender_in_rect)
    outbox = []  # multicasts issued, not yet departed
    cred = [0] * nrecv  # credits per receiver, on the sender
    err = []
    W = ring - 1

    def sender():
        for q in range(chunks):
            while snd.slot[q % ring] is not None:  # own cb_reserve_back / DRAM read into the slot
                yield
            snd.slot[q % ring] = q  # DRAM read landed (modelled atomic)
            if mutant == "shared_credit_sum":
                while sum(cred) < nrecv * (q + 1):
                    yield
            elif mutant != "no_credit_wait":
                while min(cred) < q + 1:
                    yield
            outbox.append(q)
            yield
            if mutant != "no_flush":
                while outbox:  # noc_async_writes_flushed: the data left L1
                    yield
            snd.visible.append(q)
            yield

    def depart():
        while True:
            if outbox:
                q = outbox[0]
                if snd.slot[q % ring] != q:
                    err.append(
                        f"mcast of chunk {q} read a corrupted source slot (holds {snd.slot[q % ring]}): slot reused before the data left"
                    )
                dests = range(nrecv - 1) if mutant == "num_dests_low" else range(nrecv)
                for i in list(dests) + ([nrecv] if mutant == "sender_in_rect" else []):
                    noc[i].append(("data", q % ring, q))
                    if mutant == "valid_overtakes":
                        noc[i].insert(0, ("valid", q + 1))
                    else:
                        noc[i].append(("valid", q + 1))
                if mutant != "num_dests_high":  # high: the completion count never reaches the number of acks
                    outbox.pop(0)
            yield

    def receiver(i):
        r = rcv[i]
        for q in range(chunks):
            ahead = min(W, chunks - q)
            if mutant != "grant_before_reserve":
                while (
                    ring - (len(r.visible) - r.popped) < ahead
                ):  # cb_reserve_back(cb_w, kt * ahead): `ahead` free pages
                    yield
            grant_to = q + ahead + (1 if mutant == "window_too_deep" and q + ahead < chunks else 0)
            while granted[i] < grant_to:
                granted[i] += 1
                cred[i] += 1  # noc_semaphore_inc on the sender (instant: its latency only adds interleavings elsewhere)
                yield
            while r.ready < q + 1:  # wait valid >= q + 1
                yield
            r.visible.append(q)
            yield

    granted = [0] * nrecv

    def link(i):
        c = rcv[i] if i < nrecv else snd
        while True:
            if noc[i]:
                k = noc[i].pop(0)
                if k[0] == "data":
                    if c.slot[k[1]] is not None and c.slot[k[1]] != k[2]:
                        err.append(
                            f"chunk {k[2]} overwrote the unconsumed chunk {c.slot[k[1]]} in {'receiver %d' % i if i < nrecv else 'the sender'} slot {k[1]}"
                        )
                    c.slot[k[1]] = k[2]
                elif i < nrecv:
                    c.ready = max(c.ready, k[1])
            yield

    def compute(c, name):
        n = 0
        while n < chunks:
            if len(c.visible) > n:
                if c.slot[n % ring] != n:
                    err.append(f"{name}: consumed {c.slot[n % ring]} where chunk {n} was expected")
                c.slot[n % ring] = None  # cb_pop_front
                c.popped += 1
                n += 1
            yield

    slow = [
        rnd.choice([1, slow_compute]) for _ in cores
    ]  # a slow receiver next to a fast one: the credits of the fast one run ahead
    acts = [sender()] + [receiver(i) for i in range(nrecv)] + [depart()] + [link(i) for i in range(nrecv + 1)]
    acts += [compute(c, f"core{k}") for k, c in enumerate(cores)]
    n_ep = 1 + nrecv  # sender + receivers (must finish), then depart + links (endless), then the computes
    first_c = n_ep + 1 + nrecv + 1
    done = [False] * len(acts)
    for _ in range(300000):
        live = [k for k, d in enumerate(done) if not d]
        k = rnd.choice(live)
        if (
            k >= first_c and slow[k - first_c] > 1 and rnd.randrange(slow[k - first_c])
        ):  # the consumers lag: a ring slot is held long
            continue
        try:
            next(acts[k])
        except StopIteration:
            done[k] = True
        if err:
            return False, err[0]
        if all(done[j] for j in list(range(n_ep)) + list(range(first_c, len(acts)))):
            return True, "ok"
    return False, "deadlock / no progress"


@pytest.mark.parametrize("ring", [3, 4])
def test_protocol_model_is_safe_and_live(ring):
    for seed in range(60):
        for slow in (1, 6, 30):
            ok, why = run_protocol(seed, ring=ring, slow_compute=slow)
            assert ok, (seed, slow, why)


@pytest.mark.parametrize("ring", [3, 4])
@pytest.mark.parametrize("mutant", MUTANTS)
def test_protocol_mutants_are_caught(mutant, ring):
    # the sim is deterministic (SIM.md limit 3) and cannot kill the race mutants: this model is their gate (every ring depth, many schedules)
    bad = [run_protocol(s, ring=ring, mutant=mutant, slow_compute=30)[0] is False for s in range(80)]
    assert sum(bad) >= 3, f"mutant {mutant} (ring {ring}) caught in only {sum(bad)} of 80 schedules"


def test_protocol_source_has_the_credit_and_the_order():
    s = (KD / "rg_mc.h").read_text()
    assert (
        "noc_semaphore_wait_min(" in s and "g.q + 1" in s and "kSemReady + i" in s
    )  # credits of EVERY receiver before the chunk
    assert s.index("noc_async_write_multicast") < s.index("noc_semaphore_set_multicast")  # data, then the valid word
    assert "/*linked=*/true" in s and "noc_async_writes_flushed" in s
    assert "cb_reserve_back(cb_w, kt * ahead)" in s and s.index("cb_reserve_back(cb_w, kt * ahead)") < s.index(
        "g.granted += 1"
    ) < s.index("noc_semaphore_wait_min(g.valid")
    assert "g.n_recv * (g.q + 1)" not in s  # no summed credit counter
    for f, ring in (("xg_reader.cpp", "XG_BUFS"), ("xd_reader.cpp", "num_buffers")):
        r = (KD / f).read_text()
        assert f"rg_mc::receive<{ring}>(grp, cb_w, kt, num_sel * cols)" in r  # the window follows the CB depth
        assert r.index("RG_SEND(trid_to_wait);") < r.index("cb_push_back(cb_w, kt);", r.index("RG_SEND(trid_to_wait);"))
        assert (
            "noc_async_write_barrier();" in r
        )  # the sender drains its multicast acks before the reader ends (audit 3)


def test_handshake_slope_model_pregrant_meets_the_gate_serial_does_not():
    km = _km_model()
    lat = dict(credit=0.3, mcast=0.3, bw=43.0)  # one-way latency 0.3 us (~400 cycles)
    assert km.handshake_slope(False, lat) > 5.0  # the audit estimate (serial reserve -> grant -> wait): STOP line
    assert km.handshake_slope(True, lat) <= 4.4  # pre-granted window: the readout gate
    assert km.handshake_slope(True, dict(credit=0.0, mcast=0.0, bw=1e9)) == pytest.approx(
        3.99, abs=0.01
    )  # no latency = the DRAM bound


# ---------------------------------------------------------------- the flag (default OFF)
def test_flag_off_keeps_rows32_on_the_stock_block_and_on_builds_the_row_group(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag as mf

    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    monkeypatch.delenv("QWEN4_MOE32", raising=False)
    o = mf.block_opts(live=32, rows=32)
    assert not o.stream and o.stream_off_rows == 32 and not o.stream32  # D-253 behaviour unchanged
    o8 = mf.block_opts(live=4, rows=8)
    assert o8.stream and o8.stream_rows == 8 and not o8.stream32
    monkeypatch.setenv("QWEN4_MOE32", "1")
    o = mf.block_opts(live=32, rows=32)
    assert o.stream and o.stream32 and o.stream_rows == 32
    assert mf.block_opts(live=8, rows=16).stream_off_rows == 16  # 16 rows: still the stock block
    assert mf.block_opts(live=4, rows=8).stream32 is False


def test_moeblock_refuses_rows32_without_the_flag(expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb

    with expect_error(ValueError, match="rows <="):
        mb.MoeBlock(None, None, None, 0, mb.BlockOpts(stream=True, stream_rows=32))


def test_wide_path_forces_the_stream_off_unless_moe32(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan

    env = {"QWEN4_WIDE": "8"}
    assert wide_plan.moe_stream_forced_off(env)
    assert not wide_plan.moe_stream_forced_off({**env, "QWEN4_MOE32": "1"})


# ---------------------------------------------------------------- the model + the window readout
def _km_model():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).parent / "perf" / "moeblock" / "km_model.py"
    spec = importlib.util.spec_from_file_location("km_model", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_km_model_anchors_and_the_headline_saving():
    km = _km_model()
    assert abs(km.STOCK(14) - 107.0) < 0.1 and abs(km.STOCK(45) - 236.0) < 0.5  # G-M0 anchors
    lay = km.best_group(32)
    assert (lay["group"], lay["nb"], lay["cores"]) == (4, 1, 64) and lay[
        "per_expert"
    ] == km.K2A_SLOPE_DRAM  # DRAM-bound
    assert km.rg_layout(32, 2)["comp"] > km.K2A_SLOPE_DRAM  # 2 blocks per core = K2a rows 16: compute-bound (5.74)
    a = km.a_cfg(32, "corr")
    assert abs(a - 25.3) < 0.3
    save = (km.STOCK(a) - km.rg_us(a, 32, 4)) * km.LAYERS_MOE / 1000
    assert 1.0 < save < 1.3  # D-745's -1.1 .. -1.5 ms at 32 rows
    assert not km.rg_layout(64, 8)["fits"]  # 64 rows: 8 blocks per reader group would need 128 cores


def test_km_readout_verdicts(tmp_path):
    import json

    km = _km_model()

    def write(fx, sl):
        p = tmp_path / f"w{fx}_{sl}.jsonl"
        p.write_text(
            "\n".join(
                json.dumps(
                    dict(
                        rows=32,
                        ev="cmm_pcc",
                        active=a,
                        gate_up_us=dict(median=(fx + sl * a) * 0.7),
                        down_us=dict(median=(fx + sl * a) * 0.3),
                    )
                )
                for a in (1, 8, 14, 22, 32, 45)
            )
        )
        return str(p)

    for fx, sl, rc in ((21.0, 4.1, 0), (30.0, 4.3, 10), (60.0, 5.5, 12)):
        try:
            km.readout(write(fx, sl))
        except SystemExit as e:
            assert e.code == rc, (fx, sl, e.code)
