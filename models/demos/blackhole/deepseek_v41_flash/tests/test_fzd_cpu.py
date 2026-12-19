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

    def worker_core_from_logical_core(self, c):
        return ttnn.CoreCoord(c.x + 1, c.y + 2)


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
    for k in ("DSV41_FZD",) + tuple(
        f"DSV41_FZD_{n}" for n in ("COMB", "WM", "GLUE", "LANE", "EMB", "EMBG", "CONF", "PACK", "FFN", "WO")
    ):
        monkeypatch.delenv(k, raising=False)
    CD._PENDING.clear()
    FZD._ACTIVE[0] = 0
    yield monkeypatch
    CD._PENDING.clear()
    FZD._ACTIVE[0] = 0


def test_switches(env):
    assert not FZD.on() and not FZD.on("COMB")
    env.setenv("DSV41_FZD", "1")
    assert FZD.on() and FZD.on("COMB") and FZD.on("WM") and FZD.on("GLUE") and FZD.on("CONF") and FZD.on("PACK")
    assert not FZD.on("LANE") and not FZD.on("FFN") and not FZD.on("WO")  # measured slower: opt-in only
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
                    rts.append(_rt(k, x, y))
        out[(str(k.kernel_source), tuple(k.compile_time_args))] = sorted(rts)
    return out


def _rt(k, x, y):
    try:
        return tuple(k.runtime_args[x][y])
    except IndexError:  # a kernel without per-core runtime args
        return ()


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
    assert call() is None  # DSV41_FZD_LANE defaults to off
    env.setenv("DSV41_FZD_LANE", "1")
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


def _shift_rt(prog, mesh, dy):
    """runtime args of the xmm writer with the multicast rectangle moved back by dy rows (the only core-dependent values)"""
    out = {}
    for k in prog.kernels:
        rts = []
        for r in k.core_ranges.ranges():
            for x in range(r.start.x, r.end.x + 1):
                for y in range(r.start.y, r.end.y + 1):
                    a = list(_rt(k, x, y))
                    if "xmm_writer" in str(k.kernel_source):
                        a[4] -= dy
                        a[6] -= dy
                    rts.append((x, y - dy, tuple(a)))
        out[(str(k.kernel_source), tuple(k.compile_time_args))] = sorted(rts)
    return out


@pytest.mark.parametrize("N,wdt", [(576, ttnn.bfloat8_b), (128, ttnn.bfloat16), (5120, ttnn.bfloat8_b)])
def test_xmm_desc_rows_same_jobs(env, N, wdt):
    md = FakeMesh()
    env.setattr(DF, "_acc", lambda t: [7])
    env.setattr(ttnn, "allocate_tensor_on_device", lambda shape, dt, lay, m, mc: FakeT(m, list(shape), dt, lay, 0x9000))
    K = 288 if N == 5120 else 5120
    x = FakeT(md, [1, 1, 10, K])
    w = FakeT(md, [1, 1, K, N], dtype=wdt)
    io0, p0, _ = DF.xmm_desc(x, w, 1, ttnn.MathFidelity.HiFi4, True, False, ttnn.bfloat16)
    rows = DF.xmm_rows(x, w)
    io1, p1, _ = DF.xmm_desc(x, w, 1, ttnn.MathFidelity.HiFi4, True, False, ttnn.bfloat16, row0=10 - rows)
    assert _shift_rt(p0, md, 0) == _shift_rt(p1, md, 10 - rows)
    assert {c[1] for c in _cores(p0)} == set(range(rows)) and {c[1] for c in _cores(p1)} == set(range(10 - rows, 10))
    assert [s.id for s in p0.semaphores] == [s.id for s in p1.semaphores]


def test_glue_descs_offset_same_jobs(env):
    from models.demos.blackhole.deepseek_v41_flash.tt import fused_swiglu_glue as SG
    from models.demos.blackhole.deepseek_v41_flash.tt import router_select as RS

    md = FakeMesh()
    env.setattr(DF, "_acc", lambda t: [7])
    env.setattr(RS, "_acc", lambda t: [7])
    env.setattr(ttnn, "TensorAccessorArgs", lambda t: type("A", (), {"get_compile_time_args": lambda self: [7]})())
    env.setattr(ttnn, "allocate_tensor_on_device", lambda shape, dt, lay, m, mc: FakeT(m, list(shape), dt, lay, 0x9000))
    gu = FakeT(md, [1, 1, 10, 576])
    a = SG.swiglu_glue_desc(gu, 288, 10.0)[1]
    b = SG.swiglu_glue_desc(gu, 288, 10.0, core_base=30)[1]
    assert _jobs(a) == _jobs(b) and len(_cores(a)) == SG.swiglu_glue_ncores(10, 288) == 9
    assert min(y * 13 + x for x, y in _cores(b)) == 30
    rank = FakeT(md, [1, 1, 10, 128], dtype=ttnn.float32)
    a = RS.router_select_desc(rank, rank, 3, 1e-20, 1.5)[1]
    b = RS.router_select_desc(rank, rank, 3, 1e-20, 1.5, core_base=91)[1]
    assert _jobs(a) == _jobs(b) and len(_cores(b)) == 10 and min(y * 13 + x for x, y in _cores(b)) == 91
    env.setattr(DF, "router_pre_ok", lambda *a: True)

    class L(FakeT):
        def memory_config(self):
            return ttnn.L1_MEMORY_CONFIG

    lg = L(md, [1, 1, 10, 128], dtype=ttnn.float32)
    z = FakeT(md, [1, 1, 1, 128], dtype=ttnn.float32)
    a = DF.router_pre_desc(lg, z, z)[1]
    b = DF.router_pre_desc(lg, z, z, core_base=9)[1]
    assert _jobs(a) == _jobs(b) and len(_cores(b)) == 4 and min(y * 13 + x for x, y in _cores(b)) == 9


def test_ffn_front_off_paths(env):
    md = FakeMesh()
    assert FZD.ffn_front(None, None, FakeT(md, [1, 1, 10, 5120])) is None  # DSV41_FZD off
    env.setenv("DSV41_FZD", "1")
    assert FZD.ffn_front(None, None, FakeT(md, [1, 1, 10, 5120])) is None  # DSV41_FZD_FFN defaults to off
    env.setenv("DSV41_FZD_FFN", "1")

    class TP:
        pc1 = None

    class G:
        gate = None

    assert FZD.ffn_front(TP(), G(), FakeT(md, [1, 1, 10, 5120])) is None  # no 1D config: stock path


def test_xmm_pair_chain(env):
    md = FakeMesh()
    env.setattr(DF, "_acc", lambda t: [7])
    env.setattr(ttnn, "allocate_tensor_on_device", lambda shape, dt, lay, m, mc: FakeT(m, list(shape), dt, lay, 0x9000))
    env.setattr(ttnn, "deallocate", lambda t: None)
    ran = []
    env.setattr(ttnn, "generic_op", lambda io, prog: ran.append((list(io), prog)))
    x = FakeT(md, [1, 1, 32, 4608])
    wa, wb = FakeT(md, [1, 1, 4608, 1024], ttnn.bfloat8_b), FakeT(md, [1, 1, 1024, 5120], ttnn.bfloat8_b)
    cfg = (2, ttnn.MathFidelity.HiFi4, True, False)
    out = FZD.xmm_pair(x, wa, cfg, ttnn.bfloat16, wb, cfg, ttnn.bfloat16)
    assert out is not None and out.shape == [1, 1, 32, 5120] and len(ran) == 1
    prog = ran[0][1]
    wr = [k for k in prog.kernels if "xmm_writer" in str(k.kernel_source)]
    assert len(wr) == 2
    d0, d1 = dict(wr[0].defines), dict(wr[1].defines)
    assert d0["FZ_SIG"] == "1" and d0["FZ_SIG_SEM"] == str(FZD.CHAIN_SEM) and "FZ_WAIT" not in d0
    C1, _, cores1 = DF.xmm_layout(x, wa)
    assert d1["FZ_WAIT_SEM"] == str(FZD.CHAIN_SEM) and d1["FZ_WAIT_N"] == str(C1) and "FZ_SIG" not in d1
    r1 = DF.xmm_rows(x, wa)
    mid = FakeT(md, [1, 1, 32, 1024])
    _, S2, cores2 = DF.xmm_layout(mid, wb, row0=r1)
    want = [(cx + 1, cy + 2) for cx, cy in cores2[:S2]]  # FakeMesh: noc = logical + (1, 2)
    for cx, cy in cores1:
        a = list(_rt(wr[0], cx, cy))
        assert a[9] == S2 and [(a[10 + 2 * i], a[11 + 2 * i]) for i in range(S2)] == want
    assert sum(1 for s in prog.semaphores if s.id == FZD.CHAIN_SEM) == 1
    assert not set(cores1) & set(cores2) and _cores(prog) == set(cores1) | set(cores2)
    assert (
        FZD.xmm_pair(x, wa, cfg, ttnn.bfloat16, FakeT(md, [1, 1, 1024, 5120 * 8], ttnn.bfloat8_b), cfg, ttnn.bfloat16)
        is None
    )


def test_stream4_rows_jobs(env):
    md = FakeMesh()
    env.setattr(DF, "_acc", lambda t: [7])
    env.setattr(ttnn, "allocate_tensor_on_device", lambda shape, dt, lay, m, mc: FakeT(m, list(shape), dt, lay, 0x9000))
    ran = []
    env.setattr(ttnn, "generic_op", lambda io, prog: ran.append((list(io), prog)))

    class R(FakeT):
        def buffer_page_size(self):
            return 10240

    for T in (8, 20):
        ran.clear()
        rows = R(md, [T, 1, 1, 5120], layout=ttnn.ROW_MAJOR_LAYOUT)
        out = DF.stream4_rows(rows)
        assert out.shape == [T, 1, 4, 5120] and len(ran) == 1
        (k,) = ran[0][1].kernels
        assert dict(k.defines)["S4_ROWS"] == "1"
        jobs = sorted(_rt(k, x, y) for x, y in _cores(ran[0][1]))
        assert sorted({j[0] for j in jobs}) == list(range(T))  # every row t
        for t in range(T):  # the column tiles of row t covered once
            cols = sorted(c for j in jobs if j[0] == t for c in range(j[1], j[1] + j[2]))
            assert cols == list(range(160))


def test_guest_host_and_take(env):
    md = FakeMesh(4, 3)
    ran = []
    env.setattr(ttnn, "generic_op", lambda io, prog: ran.append((list(io), prog)))
    allr = lambda r0: [(x, r0) for x in range(4)]  # noqa: E731
    built = []

    def build(r0):
        built.append(r0)
        return ["gin", "gout"], _prog(allr(r0), 9), f"out{r0}"

    FZD.post_guest(md, "conf", 1, build)
    host = _prog([(x, y) for y in range(2) for x in range(4)], 1)  # rows 0..1 busy
    io, prog = FZD.host_guest(md, ["a", "out"], host)
    assert (
        built == [2]
        and io == ["a", "gin", "gout", "out"]
        and _cores(prog) == {(x, y) for y in range(3) for x in range(4)}
    )
    io2, prog2 = FZD.host_guest(md, ["b", "out"], host)  # taken: the next host is unchanged
    assert io2 == ["b", "out"] and prog2 is host
    assert FZD.take_guest(md, "conf") == "out2" and ran == []
    FZD.post_guest(md, "conf", 1, build)
    full = _prog([(x, y) for y in range(3) for x in range(4)], 1)
    assert FZD.host_guest(md, ["c", "out"], full) == (["c", "out"], full)  # no free row
    assert FZD.take_guest(md, "conf") == "out0" and len(ran) == 1  # ran alone
    assert FZD.take_guest(md, "conf") is None


def test_pack2(env):
    md = FakeMesh()
    env.setattr(DF, "_acc", lambda t: [7])
    env.setattr(ttnn, "allocate_tensor_on_device", lambda shape, dt, lay, m, mc: FakeT(m, list(shape), dt, lay, 0x9000))
    ran = []
    env.setattr(ttnn, "generic_op", lambda io, prog: ran.append((list(io), prog)))

    class R(FakeT):
        def __init__(self, md, shape, pb):
            super().__init__(md, shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            self.pb = pb

        def buffer_page_size(self):
            return self.pb

        def buffer_aligned_page_size(self):
            return max(64, self.pb)

        def memory_config(self):
            return ttnn.DRAM_MEMORY_CONFIG

    d, q = R(md, [10, 1], 4), R(md, [1, 10], 40)
    assert DF.pack2_ok(d, q) and not DF.pack2_ok(d, R(md, [1, 10], 64)) and not DF.pack2_ok(d, R(md, [1, 5], 20))
    out = DF.pack2(d, q)
    assert out.shape == [1, 20] and len(ran) == 1 and ran[0][0][-1] is out
    (k,) = ran[0][1].kernels
    assert list(k.compile_time_args)[:5] == [0, 10, 1, 64, 64]


def test_stream4_desc_rows_and_emb_guest(env):
    md = FakeMesh()
    env.setattr(DF, "_acc", lambda t: [7])
    env.setattr(ttnn, "allocate_tensor_on_device", lambda shape, dt, lay, m, mc: FakeT(m, list(shape), dt, lay, 0x9000))

    class Tab(FakeT):
        def buffer_page_size(self):
            return 10240

    class Tok(FakeT):
        def buffer_page_size(self):
            return 4

    tab = Tab(md, [1000, 5120], layout=ttnn.ROW_MAJOR_LAYOUT)
    tok = Tok(md, [10, 1], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    _, p0, _ = DF.stream4_desc(tab, tok)
    _, p1, _ = DF.stream4_desc(tab, tok, row0=2, rows=8)
    assert len(_cores(p0)) == 130 and {y for _, y in _cores(p1)} <= set(range(2, 10))

    def cover(p):
        (k,) = p.kernels
        jobs = [_rt(k, x, y) for x, y in _cores(p)]
        return {t: sorted(c for j in jobs if j[0] == t for c in range(j[1], j[1] + j[2])) for t in range(10)}

    assert cover(p0) == cover(p1) == {t: list(range(160)) for t in range(10)}  # every row's 160 tiles, once
    env.setenv("DSV41_FZD", "1")
    env.setattr(DF, "stream4_ok", lambda *a: True)
    assert FZD.emb_guest(md, tab, tok)
    g = FZD._GUEST[id(md)]
    assert g["tag"] == "emb" and g["rows"] == 8
    FZD._GUEST.clear()
    env.setenv("DSV41_FZD_EMBG", "0")
    assert not FZD.emb_guest(md, tab, tok)
