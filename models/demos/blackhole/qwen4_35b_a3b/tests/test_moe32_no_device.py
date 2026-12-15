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
            assert w[0] in (min(w), max(w)), "the sender is an end of its window (receivers = one rectangle)"


def test_group_placement_full_and_harvested_grid():
    for grid in ((12, 10), (11, 10)):
        _check_windows(_windows(grid), grid=grid)


def test_group_placement_sender_is_nearest_the_bank_worker():
    p = _windows()
    for b, (wx, wy) in enumerate(OPT):
        s = p[b][0][0]
        assert (
            s[1] == wy and abs(s[0] - wx) <= 1
        )  # first window of a bank: its own row, the sender next to the optimal core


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
        assert [gu.rg_args[c][0] for c in g["cells"]] == [0, 1, 1, 1]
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
        self.ready = 0  # credits (sender) / valid counter word (receivers)


def run_protocol(seed, nrecv=3, chunks=40, ring=3, mutant=None, slow_compute=1):
    """Random-schedule model of rg_mc.h.  Returns (ok, why).  Actors are generators that yield between NoC / CB primitives; the scheduler picks a random runnable one.
    NoC: data + valid word of one multicast travel one FIFO per receiver (in order, 'linked'), landing as separate events.
    """
    rnd = random.Random(seed)
    snd, rcv = Core(ring), [Core(ring) for _ in range(nrecv)]
    cores = [snd] + rcv
    noc = [[] for _ in range(nrecv)]  # per receiver FIFO of ('data', slot, q) / ('valid', q)
    err = []
    consumed = {id(c): 0 for c in cores}

    def sender():
        for q in range(chunks):
            while snd.slot[q % ring] is not None:  # own cb_reserve_back / DRAM read into the slot
                yield
            snd.slot[q % ring] = q  # DRAM read landed (modelled atomic)
            if mutant != "no_credit_wait":
                while snd.ready < nrecv * (q + 1):
                    yield
            for i in range(nrecv):
                noc[i].append(("data", q % ring, q))
                if mutant == "valid_overtakes":
                    noc[i].insert(0, ("valid", q + 1))
                else:
                    noc[i].append(("valid", q + 1))
            snd.visible.append(q)
            yield

    def receiver(i):
        r = rcv[i]
        for q in range(chunks):
            if mutant != "grant_before_reserve":
                while r.slot[q % ring] is not None:  # cb_reserve_back(cb_w, kt)
                    yield
            snd.ready += 1  # noc_semaphore_inc (instant: its latency only adds interleavings elsewhere)
            while r.ready < q + 1:  # wait valid >= q + 1
                yield
            r.visible.append(q)
            yield

    def link(i):
        while True:
            if noc[i]:
                k = noc[i].pop(0)
                if k[0] == "data":
                    if rcv[i].slot[k[1]] is not None:
                        err.append(
                            f"chunk {k[2]} overwrote the unconsumed chunk {rcv[i].slot[k[1]]} in receiver {i} slot {k[1]}"
                        )
                    rcv[i].slot[k[1]] = k[2]
                else:
                    rcv[i].ready = max(rcv[i].ready, k[1])
            yield

    def compute(c, name):
        n = 0
        while n < chunks:
            if len(c.visible) > n:
                if c.slot[n % ring] != n:
                    err.append(f"{name}: consumed {c.slot[n % ring]} where chunk {n} was expected")
                c.slot[n % ring] = None  # cb_pop_front
                n += 1
            yield

    acts = [sender()] + [receiver(i) for i in range(nrecv)] + [link(i) for i in range(nrecv)]
    acts += [compute(c, f"core{k}") for k, c in enumerate(cores)]
    done = [False] * len(acts)
    idle = 0
    for _ in range(200000):
        live = [k for k, d in enumerate(done) if not d]
        k = rnd.choice(live)
        if (
            k >= 1 + 2 * nrecv and slow_compute > 1 and rnd.randrange(slow_compute)
        ):  # the consumers lag: a ring slot is held long
            continue
        try:
            next(acts[k])
        except StopIteration:
            done[k] = True
        if err:
            return False, err[0]
        if all(done[j] for j in range(len(acts)) if j < 1 + nrecv or j >= 1 + 2 * nrecv):  # all but the (endless) links
            return True, "ok"
    return False, "deadlock / no progress"


@pytest.mark.parametrize("ring", [3, 4])
def test_protocol_model_is_safe_and_live(ring):
    for seed in range(60):
        for slow in (1, 6, 30):
            ok, why = run_protocol(seed, ring=ring, slow_compute=slow)
            assert ok, (seed, slow, why)


@pytest.mark.parametrize("mutant", ["no_credit_wait", "valid_overtakes", "grant_before_reserve"])
def test_protocol_mutants_are_caught(mutant):
    bad = [run_protocol(s, mutant=mutant, slow_compute=30)[0] is False for s in range(60)]
    assert any(bad), f"mutant {mutant} was never detected in 60 schedules"


def test_protocol_source_has_the_credit_and_the_order():
    s = (KD / "rg_mc.h").read_text()
    assert "noc_semaphore_wait_min(g.ready, g.n_recv * (g.q + 1))" in s  # credits before the chunk
    assert s.index("noc_async_write_multicast") < s.index("noc_semaphore_set_multicast")  # data, then the valid word
    assert "/*linked=*/true" in s and "noc_async_writes_flushed" in s
    for f in ("xg_reader.cpp", "xd_reader.cpp"):
        r = (KD / f).read_text()
        assert (
            r.index("cb_reserve_back(cb_w, kt);\n            rg_mc::grant(grp);") > 0
        )  # reserve (slot free), then the credit
        assert r.index("RG_SEND(trid_to_wait);") < r.index("cb_push_back(cb_w, kt);", r.index("RG_SEND(trid_to_wait);"))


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
