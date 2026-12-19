# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of tt/fzd.py (DSV41_FZD, lane fz_drafter): the switches, the drafter-stage context that lets a program host the pending comb
job, the grouping of independent programs into merged ones (disjoint cores, io order, one generic_op per group), and that the placeable
qk_heads / kv_rows_write builders give the stock jobs at any core offset (same kernels, compile-time args, runtime args per job)."""

import pytest

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import attn_pre as AP
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD
from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as DF
from models.demos.blackhole.deepseek_v41_flash.tt import fzd as FZD


class FakeMesh:
    def __init__(self, x=13, y=10):
        self.x, self.y = x, y

    def compute_with_storage_grid_size(self):
        return ttnn.CoreCoord(self.x, self.y)


class FakeT:
    def __init__(self, md, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, addr=0x1000):
        self.md, self.shape, self.dtype, self.layout, self.addr = md, list(shape), dtype, layout, addr

    def device(self):
        return self.md

    def buffer_address(self):
        return self.addr


def _prog(cores, tag=1):
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
    k = ttnn.KernelDescriptor(
        kernel_source="x.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cs,
        compile_time_args=[tag],
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[],
        config=ttnn.ReaderConfigDescriptor(),
    )
    p = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
    p.custom_program_hash = tag
    return p


def _cores(prog):
    return CD._used(prog)


@pytest.fixture
def env(monkeypatch):
    for k in ("DSV41_FZD", "DSV41_FZD_COMB", "DSV41_FZD_WM", "DSV41_FZD_GLUE"):
        monkeypatch.delenv(k, raising=False)
    CD._PENDING.clear()
    FZD._ACTIVE[0] = 0
    yield monkeypatch
    CD._PENDING.clear()
    FZD._ACTIVE[0] = 0


def test_switches(env):
    assert not FZD.on() and not FZD.on("COMB")
    env.setenv("DSV41_FZD", "1")
    assert FZD.on() and FZD.on("COMB") and FZD.on("WM") and FZD.on("GLUE")
    env.setenv("DSV41_FZD_WM", "0")
    assert FZD.on("COMB") and not FZD.on("WM")


def test_stage_context(env):
    assert not FZD.active()
    with FZD.stage():
        assert FZD.active()
        with FZD.stage():
            assert FZD.active()
        assert FZD.active()
    assert not FZD.active()
    try:
        with FZD.stage():
            raise RuntimeError("x")
    except RuntimeError:
        pass
    assert not FZD.active()


def test_host_comb_only_in_a_drafter_stage(env):
    md = FakeMesh(4, 3)
    seen = []
    env.setattr(CD, "attach", lambda m, prog, job: seen.append(job) or "merged")
    job = CD.Job("skin", "comb", [(0, 0, 4)], 4, 20, 0, None)
    CD._PENDING[id(md)] = job
    io, prog = FZD.host_comb(md, ["a", "out"], "p")  # flag off
    assert (io, prog) == (["a", "out"], "p") and CD.pending(md) is job
    env.setenv("DSV41_FZD", "1")
    io, prog = FZD.host_comb(md, ["a", "out"], "p")  # not inside a drafter stage
    assert (io, prog) == (["a", "out"], "p") and CD.pending(md) is job
    env.setenv("DSV41_FZD_COMB", "0")
    with FZD.stage():
        io, prog = FZD.host_comb(md, ["a", "out"], "p")
    assert prog == "p" and CD.pending(md) is job
    env.setenv("DSV41_FZD_COMB", "1")
    with FZD.stage():
        io, prog = FZD.host_comb(md, ["a", "out"], "p")
    assert io == ["a", "skin", "comb", "out"] and prog == "merged" and seen == [job] and CD.pending(md) is None
    with FZD.stage():  # no job pending: unchanged
        assert FZD.host_comb(md, ["a", "out"], "p") == (["a", "out"], "p")


def test_run_groups(env):
    md = FakeMesh(4, 3)  # 12 cores
    ran = []
    env.setattr(ttnn, "generic_op", lambda io, prog: ran.append((list(io), prog)))
    allc = [(x, y) for y in range(3) for x in range(4)]

    def part(n, tag):
        return lambda base: ([f"in{tag}", f"out{tag}"], _prog(allc[base : base + n], tag))

    FZD._run_groups(md, [part(5, 1), part(5, 2), part(5, 3)], [5, 5, 5])
    assert len(ran) == 2
    io0, p0 = ran[0]
    assert io0 == ["in1", "in2", "out2"]
    assert _cores(p0) == set(allc[:10]) and len(p0.kernels) == 2
    io1, p1 = ran[1]
    assert io1 == ["in3", "out3"] and _cores(p1) == set(allc[:5]) and p1.custom_program_hash == 3
    assert p0.custom_program_hash != 1 and p0.custom_program_hash != 2


def _qkh_fakes(env, md, T):
    env.setattr(AP, "_acc", lambda t: [7])
    env.setattr(ttnn, "allocate_tensor_on_device", lambda shape, dt, lay, m, mc: FakeT(m, list(shape), dt, lay, 0x9000))
    q = FakeT(md, [1, 1, T, 4096], addr=0x2000)
    kv = [FakeT(md, [1, 1, T, 512], addr=0x3000 + 0x100 * i) for i in range(3)]
    c, s = FakeT(md, [1, T, 1, 512], addr=0x4000), FakeT(md, [1, T, 1, 512], addr=0x5000)
    return q, kv, c, s


def _jobs(prog):
    """{(kernel source, compile-time args): sorted runtime args of its cores}: the work, independent of where it runs"""
    out = {}
    for k in prog.kernels:
        rts = []
        for r in k.core_ranges.ranges():
            for x in range(r.start.x, r.end.x + 1):
                for y in range(r.start.y, r.end.y + 1):
                    rts.append(tuple(k.runtime_args[x][y]))
        out[(str(k.kernel_source), tuple(k.compile_time_args))] = sorted(rts)
    return out


@pytest.mark.parametrize("T", [4, 8, 10, 12, 16, 20])
def test_qk_heads_desc_offset_same_jobs(env, T):
    md = FakeMesh()
    q, kv, c, s = _qkh_fakes(env, md, T)
    io0, p0, _ = AP.qk_heads_desc(kv[0], q, c, s, T)
    n = AP.qk_heads_ncores(T)
    assert len(_cores(p0)) == n
    io1, p1, _ = AP.qk_heads_desc(kv[0], q, c, s, T, core_base=n)
    assert _jobs(p0) == _jobs(p1)
    allc = [(x, y) for y in range(10) for x in range(13)]
    assert _cores(p0) == set(allc[:n]) and _cores(p1) == set(allc[n : 2 * n])
    assert p0.custom_program_hash != p1.custom_program_hash


def test_qk_heads_many_merges_and_orders(env):
    md = FakeMesh()
    T = 8
    q, kv, c, s = _qkh_fakes(env, md, T)
    ran = []
    env.setattr(ttnn, "generic_op", lambda io, prog: ran.append((list(io), prog)))
    outs = FZD.qk_heads_many(kv, q, c, s, T)
    n = AP.qk_heads_ncores(T)
    assert len(outs) == 3 and len(ran) == 1 and len(_cores(ran[0][1])) == 3 * n
    T = 24  # 54 cores each: two fit the 130-core grid, the third runs alone
    q, kv, c, s = _qkh_fakes(env, md, T)
    ran.clear()
    FZD.qk_heads_many(kv, q, c, s, T)
    assert [len(_cores(p)) for _, p in ran] == [2 * AP.qk_heads_ncores(T), AP.qk_heads_ncores(T)]


def test_kv_rows_write_desc_offset_same_jobs(env):
    md = FakeMesh()
    env.setattr(DF, "_acc", lambda t: [7])
    cache = FakeT(md, [2, 1, 192, 512])
    src = FakeT(md, [1, 8, 9, 512])
    pt = FakeT(md, [8, 1], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
    idxs = [FakeT(md, [8], dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)]
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    io0, p0 = DF.kv_rows_write_desc(cache, src, idxs, pt, groups)
    io1, p1 = DF.kv_rows_write_desc(cache, src, idxs, pt, groups, core_base=2)
    assert io0 == io1 and io0[-1] is cache
    assert _jobs(p0) == _jobs(p1)
    assert _cores(p0) == {(0, 0), (1, 0)} and _cores(p1) == {(2, 0), (3, 0)}


class _Reached(Exception):
    pass


@pytest.mark.parametrize("drafter", [True, False])
def test_lane_gate(env, drafter):
    from models.demos.blackhole.deepseek_v41_flash.tt import mhc as M

    def plan(*a, **k):
        raise _Reached()

    env.setattr(M, "proj_plan", plan)
    env.setenv("DSV41_MHC_LANEPAR", "1")
    env.delenv("DSV41_MHC_LANEFUSE", raising=False)

    class S:
        fzd_lane = drafter
        dim, device = 5120, None

        def pre_fused_ok(self, T):
            return True

    res = FakeT(None, [10, 1, 4, 5120])
    call = lambda: M.DSV41MHC.expand_front(S(), None, res, None, None, None, None, pool=("mtp", "attn"))
    assert call() is None  # DSV41_FZD off
    env.setenv("DSV41_FZD", "1")
    if drafter:
        reached = False
        try:
            call()
        except _Reached:
            reached = True
        assert reached
        env.setenv("DSV41_FZD_LANE", "0")
        assert call() is None
    else:
        assert call() is None  # verify-layer mHC objects are not switched
    env.setenv("DSV41_FZD_LANE", "1")
    res.shape = [20, 1, 4, 5120]  # T > 16: the lane program does not apply
    assert call() is None
