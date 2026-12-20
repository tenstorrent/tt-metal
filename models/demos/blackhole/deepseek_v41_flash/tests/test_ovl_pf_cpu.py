# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of DSV41_OVL_PFHOST (tt/ovl_pf.py; no device).

- the core split: on the attention front's layout of both harvesting classes (bank spans, stage-A helper spans, push cores, comb guest),
  which cores of the FFN-front and router prefetch jobs the front can host;
- the guest kernel: one kernel on the hosted cores, per-core base pages of the right job, none on a core the job keeps elsewhere;
- the hand-over protocol: post -> host -> collect -> settle (a fully hosted job is armed by the host and leaves the call_post, a partly
  hosted one leaves the call_post its remaining cores with the host's buffer, an unhosted one is unchanged, an untaken buffer is freed);
- off: the front's program list and io are untouched."""

import pytest

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import af_minbyte as MB
from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf, ovl_pf
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS

WEST = [(0, 9), (0, 0), (0, 7), (0, 3)]
CLS_A = tuple(WEST + [(6, 9), (6, 1), (6, 6), (6, 4)])
CLS_B = tuple(WEST + [(7, 9), (7, 1), (7, 6), (7, 4)])


class Grid:
    x, y = 12, 10


class FakeMesh:
    shape = (4, 8)

    def compute_with_storage_grid_size(self):
        return Grid()


class Buf:
    _n = 0

    def __init__(self):
        Buf._n += 1
        self.addr = 0x100000 + 0x10000 * Buf._n
        self.freed = False

    def buffer_address(self):
        return self.addr


def _span_cores(cores):
    out = set()
    by = {}
    for x, y in cores:
        lo, hi = by.get(x, (y, y))
        by[x] = (min(lo, y), max(hi, y))
    for x, (lo, hi) in by.items():
        out |= {(x, yy) for yy in range(lo, hi + 1)}
    return out


def front_busy(md, classes, comb_groups=2):
    """the cores af_minbyte_fused (DSV41_DENSE_RECT, DENSE_PLACE classes, COMB_DEFER guest) uses on each chip class, and their union"""
    chip_cores = {i: list(c) for i, c in enumerate(classes)}
    xs = MB._comm_xs(md, chip_cores)
    per = []
    for bank in classes:
        used = _span_cores(bank) | _span_cores(MB._helpers(md, bank)) | {(x, Grid.y - 1) for x in xs}
        # comb_defer._free: idle cores, bottom row first, right to left, columns the host does not use first
        cols = {x for x, _ in used}
        cand = [(x, y) for y in range(Grid.y - 1, -1, -1) for x in range(Grid.x - 1, -1, -1) if (x, y) not in used]
        cand.sort(key=lambda c: c[0] in cols)
        used |= set(cand[:comb_groups])
        per.append(used)
    return per, set().union(*per)


def front_job():
    """kft_fpf.front_job's core map at T <= 16: projection core r = the r-th of the first 40 cores of columns >= 4, row-major"""
    cores = [(cx, cy) for cy in range(Grid.y) for cx in range(4, Grid.x)][:40]
    return dict(kind="front", src=Buf(), page=4096, count=16, stride=1, bases={c: r * 16 for r, c in enumerate(cores)})


def router_job(monkeypatch):
    monkeypatch.setenv("DSV41_ROUTER_LAYOUT", "wide")
    S = 5
    rc = RS.router_cores(S)
    bases = {(c.x, c.y): i for i, c in enumerate(rc)}
    return dict(kind="router", src=Buf(), page=2048, count=32, stride=60, bases=bases)


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(ovl_pf, "_acc", lambda t: [7, 0])
    monkeypatch.setattr(kft_fpf, "new_buffer", lambda md, job: Buf())
    monkeypatch.setattr(ttnn, "deallocate", lambda t: setattr(t, "freed", True))
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda *a, **k: Buf())  # the L1 pad
    kft_fpf._ARMED.clear()
    ovl_pf._POSTED.clear()
    for k in ("DSV41_OVL_PF_DELAY_NS", "DSV41_OVL_PF_INFLIGHT"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_split_on_the_front_layout(fake):
    md = FakeMesh()
    per, busy = front_busy(md, [CLS_A, CLS_B])
    fj, rj = front_job(), router_job(fake)
    (fg, fr), (rg, rr) = ovl_pf.split([fj, rj], busy)
    assert not (fg | rg) & busy
    assert fg | fr == set(fj["bases"]) and rg | rr == set(rj["bases"])
    # columns 6 / 7 / 8 rows 1..4 hold bank / helper spans on one class or the other: those front cores stay with the call_post
    assert fr == {(x, y) for x in (6, 7, 8) for y in range(1, 5)} and len(fg) == 28
    # the router's column 1 (stage-A helper span of the west banks) and column 8 rows 1..6 (class B helpers) stay; row 0 of column 8 moves
    assert rr == {(1, y) for y in range(7)} | {(8, y) for y in range(1, 7)} and len(rg) == 47
    moved = 64 * 1024 * (len(fg) + len(rg))
    assert 4.9e6 < moved < 5.0e6  # of 6.55 MB


def test_guest_kernel_runtime_args(fake):
    fj, rj = front_job(), router_job(fake)
    fj, rj = dict(fj, buf=Buf()), dict(rj, buf=Buf())
    cores_of = [set(list(fj["bases"])[:5]), set(list(rj["bases"])[3:9])]
    k, allc = ovl_pf.guest([fj, rj], cores_of)
    assert set(allc) == cores_of[0] | cores_of[1]
    for cx, cy in allc:
        a = list(k.runtime_args[cx][cy])
        assert a[0] == (fj["bases"][(cx, cy)] if (cx, cy) in cores_of[0] else 0xFFFFFFFF)
        assert a[1] == (rj["bases"][(cx, cy)] if (cx, cy) in cores_of[1] else 0xFFFFFFFF)
    assert list(k.compile_time_args) == [16, 4096, 1, 7, 0, 32, 2048, 60, 7, 0]
    assert list(k.common_runtime_args) == [
        fj["src"].addr,
        fj["buf"].addr,
        rj["src"].addr,
        rj["buf"].addr,
    ]
    d = dict(k.defines)
    assert d["OVL_PF"] == "2" and d["OVL_PF_INFLIGHT"] == "0" and "OVL_PF_DELAY_CYC" not in d
    k2, _ = ovl_pf.guest([None, rj], [set(), cores_of[1]], delay_ns=4000, inflight=2)
    d2 = dict(k2.defines)
    assert d2["OVL_PF"] == "1" and d2["OVL_PF_DELAY_CYC"] == str(4000 * 1350 // 1000) and d2["OVL_PF_INFLIGHT"] == "2"
    assert list(k2.runtime_args[list(cores_of[1])[0][0]][list(cores_of[1])[0][1]]) == [
        rj["bases"][list(cores_of[1])[0]]
    ]


def _prog(cores):
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
    k = ttnn.KernelDescriptor(
        kernel_source="x.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cs,
        compile_time_args=[],
        runtime_args=ttnn.RuntimeArgs(),
        config=ttnn.ReaderConfigDescriptor(),
    )
    p = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
    p.custom_program_hash = 1234
    return p


def test_protocol_partial_full_unhosted(fake):
    md = FakeMesh()
    per, busy = front_busy(md, [CLS_A, CLS_B])
    fj, rj = front_job(), router_job(fake)
    ovl_pf.post(md, [fj, rj])
    assert ovl_pf.pending(md)
    progs = {(0, 0): _prog(per[0]), (0, 1): _prog(per[1])}
    out, extra = ovl_pf.host(md, progs)
    assert not ovl_pf.pending(md)
    assert set(out) == set(progs)
    for coord, p in out.items():
        assert len(p.kernels) == 2 and p.custom_program_hash != 1234
        assert (
            ovl_pf.used_cores(p) - ovl_pf.used_cores(progs[coord])
            == set().union(*[set(j["bases"]) for j in (fj, rj)]) - busy
        )
    assert len(extra) == 4  # (src, buf) per hosted job
    # both jobs are partly hosted: nothing armed yet, the call_post gets the remaining cores with the host's buffers
    assert kft_fpf._ARMED == {}
    got = ovl_pf.collect(md, [fj, rj])
    assert got[0]["buf"] is extra[1] and set(got[0]["bases"]) == {(x, y) for x in (6, 7, 8) for y in range(1, 5)}
    assert got[1]["buf"] is extra[3] and len(got[1]["bases"]) == 13
    assert all(got[k]["bases"][c] == j["bases"][c] for k, j in enumerate((fj, rj)) for c in got[k]["bases"])
    # the call_post took the front job only (e.g. it dropped the router job): settle frees the router buffer
    kft_fpf._ARMED[(id(md), "front")] = (id(fj["src"]), got[0]["buf"])
    ovl_pf.settle(md, got)
    assert not got[0]["buf"].freed and got[1]["buf"].freed


def test_protocol_fully_hosted_is_armed(fake):
    md = FakeMesh()
    rj = router_job(fake)
    free = set(rj["bases"])
    ovl_pf.post(md, [None, rj])
    out, extra = ovl_pf.host(md, {(0, 0): _prog({(0, 0), (0, 1)})})
    assert (id(md), "router") in kft_fpf._ARMED and kft_fpf._ARMED[(id(md), "router")][1] is extra[1]
    assert free <= ovl_pf.used_cores(out[(0, 0)])
    assert ovl_pf.collect(md, [None, rj]) == [None, None]


def test_protocol_no_idle_core_keeps_the_job(fake):
    md = FakeMesh()
    fj = front_job()
    ovl_pf.post(md, [fj, None])
    progs = {(0, 0): _prog(set(fj["bases"]))}
    out, extra = ovl_pf.host(md, progs)
    assert out is progs and extra == []
    assert ovl_pf.collect(md, [fj, None]) == [fj, None]  # the call_post allocates its buffer as before


def test_drop_frees_partly_hosted(fake):
    md = FakeMesh()
    per, busy = front_busy(md, [CLS_A, CLS_B])
    fj = front_job()
    ovl_pf.post(md, [fj, None])
    out, extra = ovl_pf.host(md, {(0, 0): _prog(per[0]), (0, 1): _prog(per[1])})
    ovl_pf.drop(md)
    assert extra[1].freed and ovl_pf._POSTED == {}


def test_off_leaves_front_untouched(fake):
    fake.delenv("DSV41_OVL_PFHOST", raising=False)
    assert not ovl_pf.enabled()
    md = FakeMesh()
    ovl_pf.post(md, [front_job(), None])
    progs = {(0, 0): _prog({(0, 0)})}
    # the front calls host only when enabled(); host itself with nothing posted is the identity
    ovl_pf._POSTED.clear()
    out, extra = ovl_pf.host(md, progs)
    assert out is progs and extra == []


def test_warm_first_call_per_layer_and_rows():
    ovl_pf._SEEN.clear()
    assert not ovl_pf.warm((1, 8))
    assert ovl_pf.warm((1, 8))
    assert not ovl_pf.warm((1, 12))  # a new row count compiles new programs: first call stock again
    assert not ovl_pf.warm((2, 8))
    assert ovl_pf.warm((2, 8))
