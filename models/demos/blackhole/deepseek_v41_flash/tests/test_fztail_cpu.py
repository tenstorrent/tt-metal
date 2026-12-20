# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the fz_tail switches (no device).

DSV41_FZTAIL_RPFS: the standalone one-program router (T 9..16) gets the router-weight prefetch job on the 'wide' cores, the layer picks it only
where the router runs alone, and the router call takes the armed buffer and the pre-allocated outputs (same program on the same cores)."""

import types

import pytest

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf
from models.demos.blackhole.deepseek_v41_flash.tt import router_mm as RM
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS


class FakeGate:
    k = 6

    def __init__(self):
        self.wk = object()

    def fused2_s(self):
        return 5

    def fused2_program(self, *a, **k):
        return None

    def _mm_consts(self, S, *a):
        return self.wk, "bias"


@pytest.fixture
def env(monkeypatch):
    for k in (
        "DSV41_ROUTER_RBANK",
        "DSV41_ROUTER_WBFP8",
        "DSV41_ROUTER_STREAM",
        "DSV41_ROUTER_CHAIN",
        "DSV41_KF_TAIL_RPF",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DSV41_ROUTER", "fused2")
    monkeypatch.setenv(
        "DSV41_ROUTER_LAYOUT", "wide_lo"
    )  # the B=16 catalog: the standalone job must still take the 'wide' rows
    return monkeypatch


def test_standalone_job_off_by_default(env):
    env.delenv("DSV41_FZTAIL_RPFS", raising=False)
    assert kft_fpf.router_job(FakeGate(), 16, standalone=True) is None


@pytest.mark.parametrize("T", [12, 16])
def test_standalone_job_wide_cores(env, T):
    env.setenv("DSV41_FZTAIL_RPFS", "1")
    g = FakeGate()
    j = kft_fpf.router_job(g, T, standalone=True)
    assert j is not None and j["standalone"] and j["src"] is g.wk and j["kind"] == "router"
    wide = RS.router_cores(5, "wide")
    assert set(j["bases"]) == {(c.x, c.y) for c in wide}
    # rows 0..6 only: clear of the call_post's reducer row (7) and comm row (8)
    assert max(y for _, y in j["bases"]) <= 6
    # core (n, s) streams weight core index n * S + s (no chain)
    assert sorted(j["bases"].values()) == list(range(60))
    assert j["count"] == RM.KT // 5 and j["stride"] == RM.NT * 5
    assert kft_fpf.router_job(g, 24, standalone=True) is None


def test_merged_job_unchanged(env):
    env.setenv("DSV41_KF_TAIL_RPF", "1")
    env.setenv("DSV41_ROUTER_SHARED", "1")
    env.setenv("DSV41_ROUTER_LAYOUT", "wide")
    j = kft_fpf.router_job(FakeGate(), 8)
    assert j is not None and not j["standalone"]
    assert set(j["bases"]) == {(c.x, c.y) for c in RS.router_cores(5)}


def _layer(env, skin_sh=None):
    from models.demos.blackhole.deepseek_v41_flash.tt.layer import DSV41Layer

    ly = object.__new__(DSV41Layer)
    ly.shared_tp = object()
    ly.skin_sh = skin_sh
    ly.moe = types.SimpleNamespace(gate=FakeGate(), can_fold=lambda: True)
    return ly


@pytest.mark.parametrize("T,want", [(4, False), (8, False), (12, True), (16, True), (24, False)])
def test_layer_picks_standalone_only_where_router_runs_alone(env, T, want):
    env.setenv("DSV41_FZTAIL_RPFS", "1")
    env.setenv("DSV41_SKINNY_SHARED", "1")
    env.delenv("DSV41_SKINNY_SHARED_T16", raising=False)
    ly = _layer(env, skin_sh=object())
    j = ly._kft_router_job(T, None)
    assert (j is not None and j["standalone"]) == want
    assert ly._kft_router_job(T, ("forced", "routes")) is None


def test_layer_t16_merged_path_keeps_rpf(env):
    env.setenv("DSV41_FZTAIL_RPFS", "1")
    env.setenv("DSV41_SKINNY_SHARED", "1")
    env.setenv("DSV41_SKINNY_SHARED_T16", "1")
    ly = _layer(env, skin_sh=object())
    j = ly._kft_router_job(16, None)
    assert j is None or not j["standalone"]  # the merged router + shared program: the stock RPF switch decides


def test_router_takes_buffer_and_outputs(env, monkeypatch):
    from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD
    from models.demos.blackhole.deepseek_v41_flash.tt import router as R

    env.setenv("DSV41_FZTAIL_RPFS", "1")
    seen = {}

    def fake_program(x, wk, bt, S, k, eps, scale, **kw):
        seen.update(kw, S=S, wk=wk)
        return "prog", ["io"], kw["outs"]

    monkeypatch.setattr(RM, "router_program", fake_program)
    monkeypatch.setattr(CD, "host_prog", lambda md, io, prog: (io, prog))
    ran = []
    monkeypatch.setattr(ttnn, "generic_op", lambda io, prog: ran.append(prog))
    freed = []
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t))
    md = object()
    buf = object()
    monkeypatch.setattr(kft_fpf, "take", lambda m, kind, src: buf if (m is md and kind == "router") else None)
    g = object.__new__(R.DSV41Gate)
    g._E, g.k, g.scaling_factor = 384, 6, 1.5
    wk = object()
    g._mm_consts = lambda S, *a: (wk, "bias")
    g._fzt_outs = ("w", "i")
    x = types.SimpleNamespace(shape=(1, 1, 16, 5120), device=lambda: md)
    out = g._forward_fused2(x)
    assert out == ("w", "i") and ran == ["prog"] and freed == [buf]
    assert seen["rpf"] is buf and seen["outs"] == ("w", "i") and seen["out_l1"] is True
    assert [(c.x, c.y) for c in seen["cores"]] == [(c.x, c.y) for c in RS.router_cores(seen["S"], "wide")]
    assert "_fzt_outs" not in g.__dict__


# ---- DSV41_FZTAIL_TAR2: the tail tiles land where the all-reduce reads them


def _links(NP, links=2):
    per = [NP // links + (1 if l < NP % links else 0) for l in range(links)]
    link_p = [list(range(sum(per[:l]), sum(per[: l + 1]))) for l in range(links)]
    return link_p, {p: l for l, ps in enumerate(link_p) for p in ps}


@pytest.mark.parametrize("T", [4, 6, 8, 12, 16])
@pytest.mark.parametrize("c", range(8))
def test_tar2_dest_matches_allreduce_reads(T, c):
    from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as FT

    V = FT.variant(T)
    NP, Q, TB = V["NP"], V["Q"], V["TILEB"]
    link_p, link_of = _links(NP)
    # what ar_comm.cpp's C_READ copies into CB_PKT and ar_red_reader.cpp into CB_OWN: (core, cb, offset) -> column tile
    want = {}
    for name, ND, dr in (("fwd", 4, 0), ("bwd", 3, 1)):
        for l, ps in enumerate(link_p):
            for di in range(ND):
                d = ND - di
                j = (c + d) % 8 if dr == 0 else (c + 8 - d) % 8
                for pi, p in enumerate(ps):
                    for i in range(Q):
                        want[((name, l), 0, (di * len(ps) + pi) * Q * TB + i * TB)] = j * FT.NT + p * Q + i
    for p in range(NP):
        for i in range(Q):
            want[(p, 1, i * TB)] = c * FT.NT + p * Q + i
    got = {FT.tar2_dest(g, c, Q, link_p, link_of, TB): g for g in range(8 * FT.NT)}
    assert got == want  # a bijection onto exactly the read places
    # per consumer the tile count its semaphore waits for: comm ND * PN * Q (FZT_TAR2_N), reducer Q
    cnt = {}
    for who, cb, _ in got:
        cnt[who] = cnt.get(who, 0) + 1
    for (name, l), n in ((k, v) for k, v in cnt.items() if isinstance(k, tuple)):
        assert n == (4 if name == "fwd" else 3) * len(link_p[l]) * Q
    assert all(cnt[p] == Q for p in range(NP))


class _G:
    x, y = 12, 10


class _MD:
    shape = (4, 8)

    def compute_with_storage_grid_size(self):
        return _G()


@pytest.mark.parametrize("T,nm", [(4, 40), (8, 80), (12, 80), (16, 80)])
def test_tar2_plan_free_cores(T, nm):
    from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as FT

    ar = object.__new__(FT.FuseTailAR)
    ar.md = _MD()
    ar.comm = {(d, l): (2 * (0 if d == "fwd" else 1) + l, 8) for d in ("fwd", "bwd") for l in range(2)}
    NP = FT.variant(T)["NP"]
    red = [(p, 7) for p in range(NP)]
    mcores = [(k % 12, k // 12) for k in range(nm)]
    pf = [dict(bases={(x, y): 0 for y in range(5) for x in range(4, 12)})]  # the next front's projection cores
    plan = ar._tar2_plan(red, mcores, pf, T)
    used = set(red) | set(mcores) | set(ar.comm.values()) | set(pf[0]["bases"])
    assert not set(plan["cores"]) & used and len(plan["cores"]) <= 40
    tiles = [j for _, j0, n in plan["plan"] for j in range(j0, j0 + n)]
    assert tiles == list(range(160))
    sizes = {n for _, _, n in plan["plan"]}
    assert max(sizes) - min(sizes) <= 1


# ---- DSV41_FZTAIL_DSPO: the dispatch program joins the router + shared-expert program, one per chip


def _cs(*cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


class _DMesh:
    shape = (4, 8)

    def __init__(self, cls_of):
        self.cls_of = cls_of

    def get_optimal_dram_bank_to_logical_worker_assignment(self, noc, coord=None):
        cores = self.cls_of(int(coord[0]), int(coord[1])) if coord is not None else self.cls_of(0, 0)
        return {b: ttnn.CoreCoord(x, y) for b, (x, y) in enumerate(cores)}

    def worker_core_from_logical_core(self, c):
        return ttnn.CoreCoord(c.x + 100, c.y + 200)

    def compute_with_storage_grid_size(self):
        return _G()


class _DGate:
    def __init__(self):
        self.dones = []

    def fused2_s(self):
        return 5

    def fused2_program(self, h, cores, signal=None, outs=None, done=None, **kw):
        self.dones.append(done)
        k = ttnn.KernelDescriptor(
            kernel_source="router_fused_writer.cpp",
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]),
            compile_time_args=[],
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.WriterConfigDescriptor(),
        )
        p = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
        p.custom_program_hash = 11
        return p, ["x"], ("w", "i")


class _DSk:
    w01, w2 = "w01", "w2"

    def __init__(self, md):
        self.md = md

    def _program(self, cores, h, MT, out, wait=None):
        k = ttnn.KernelDescriptor(
            kernel_source="sk_reader.cpp",
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]),
            compile_time_args=[],
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.ReaderConfigDescriptor(),
        )
        p = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
        p.custom_program_hash = 22
        return p


class _DDec:
    def __init__(self):
        self.marked = None

    def dspo_descriptor(self, x, w, i, wc):
        self.wc = [(c.x, c.y) for r in wc.ranges() for c in [r.start]]
        m = ttnn.MeshProgramDescriptor()
        for r in range(4):
            for c in range(8):
                rd = ttnn.KernelDescriptor(
                    kernel_source="ttnn/cpp/x/kernels/dataflow/reader_all_to_all_dispatch_metadata.cpp",
                    core_ranges=_cs(*self.wc[:2]),
                    compile_time_args=[r, c],
                    runtime_args=ttnn.RuntimeArgs(),
                    config=ttnn.ReaderConfigDescriptor(),
                )
                wr = ttnn.KernelDescriptor(
                    kernel_source="ttnn/cpp/x/kernels/dataflow/writer_all_to_all_dispatch_metadata.cpp",
                    core_ranges=_cs(*self.wc[:2]),
                    compile_time_args=[r, c],
                    runtime_args=ttnn.RuntimeArgs(),
                    config=ttnn.WriterConfigDescriptor(),
                )
                sems = [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, _cs(*self.wc[:2]), 0)]
                m[
                    ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))
                ] = ttnn.ProgramDescriptor(kernels=[rd, wr], semaphores=sems, cbs=[])
        return m, ["xt", "map", "o0", "o1", "o2"]

    def dspo_mark(self, x, w, i):
        self.marked = (x, w, i)


@pytest.mark.parametrize("place", ["0", "1"])
def test_dspo_one_program_per_chip(monkeypatch, place):
    from models.demos.blackhole.deepseek_v41_flash.tests.test_bank_place_cpu import A, B
    from models.demos.blackhole.deepseek_v41_flash.tt import bank_place as BP
    from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD

    monkeypatch.setenv("DSV41_DENSE_PLACE", place)
    monkeypatch.setenv("DSV41_ROUTER_SHARED_SEQ", "1")
    monkeypatch.setenv("DSV41_ROUTER_LAYOUT", "wide")
    monkeypatch.delenv("DSV41_KF_TAIL_RPF", raising=False)
    monkeypatch.setattr(BP, "front_cores", lambda md: [ttnn.CoreCoord(x, y) for x, y in A])
    BP._CHIPS.clear()
    CD._PENDING.clear()
    seen = []
    monkeypatch.setattr(ttnn, "generic_op", lambda io, prog: seen.append((io, prog)))
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda *a, **k: "out")
    md = _DMesh(lambda r, c: A if c < 3 else B)
    gate, sk, dec = _DGate(), _DSk(md), _DDec()
    part, routs = RS.run(gate, sk, "h", 8, dspo=(dec, "xtok"))
    assert part == "out" and routs == ("w", "i") and dec.marked == ("xtok", "w", "i")
    assert len(seen) == 1
    io, mpd = seen[0]
    assert io == ["x", "w01", "w2", "out", "xt", "map", "o0", "o1", "o2"]
    progs = list(mpd)
    assert len(progs) == 32
    rc = {(c.x, c.y) for c in RS.router_cores(5)}
    for rng, p in progs:
        r, c = (int(v) for v in __import__("re").search(r"\[(\d+), (\d+)\]", repr(rng)).groups())
        bank = set(A if (place == "0" or c < 3) else B)
        k_src = [str(k.kernel_source) for k in p.kernels]
        rd = [k for k in p.kernels if "reader_all_to_all_dispatch_metadata" in str(k.kernel_source)][0]
        assert list(rd.compile_time_args) == [r, c]  # this chip's own dispatch program
        d = dict(rd.defines)
        assert d["DSPO_N"] == "8"
        sem = int(d["DSPO_SEM"])
        assert sem != 0  # not the dispatch's own semaphore
        dcores = {(x, y) for x, y in dec.wc[:2]}
        assert not dcores & (rc | bank)
        assert any(s.id == sem for s in p.semaphores)
        assert "sk_reader.cpp" in k_src and "router_fused_writer.cpp" in k_src
    # every router build of the merged path signals the two dispatch reader cores (NOC coordinates) on that semaphore
    builds = [d for d in gate.dones if d is not None]
    assert builds and all(
        sorted((q.x, q.y) for q in d[0]) == sorted((x + 100, y + 200) for x, y in dec.wc[:2]) for d in builds
    )


@pytest.mark.parametrize("T,nm", [(4, 40), (8, 80), (16, 80)])
def test_pfgate_core_is_free(T, nm):
    from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as FT

    ar = object.__new__(FT.FuseTailAR)
    ar.md = _MD()
    ar.comm = {(d, l): (2 * (0 if d == "fwd" else 1) + l, 8) for d in ("fwd", "bwd") for l in range(2)}
    ar.red_all = [(p, 7) for p in range(10)]
    V = FT.variant(T)
    mcores = [(k % 12, k // 12) for k in range(nm)]
    rest = [(x, y) for y in range(7) for x in (1, 2, 3, 4, 5, 8, 9, 10, 11) if (x, y) not in set(mcores)][:20]
    g = ar._pf_gate_core(mcores, rest, V)
    assert g is not None and g not in set(mcores) | set(rest) | set(ar.red_all[: V["NP"]]) | set(ar.comm.values())
    assert (
        FT.GATE_SEM != FT.REL_SEM
        and {FT.GATE_SEM, FT.REL_SEM}.isdisjoint({FT.KSEM, FT.T2SEM})
        and max(FT.GATE_SEM, FT.REL_SEM) < 16
    )


def test_standalone_router_takes_dspo(env, monkeypatch):
    """DSV41_FZTAIL_DSPO at T 9..16: the standalone router hands its program to router_shared._dspo (dispatch merged), else runs alone"""
    from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD
    from models.demos.blackhole.deepseek_v41_flash.tt import router as R

    seen = {}

    def fake_program(x, wk, bt, S, k, eps, scale, **kw):
        seen.setdefault("done", []).append(kw.get("done"))
        return "prog", ["io"], kw["outs"]

    monkeypatch.setattr(RM, "router_program", fake_program)
    monkeypatch.setattr(RM, "router_outputs", lambda md, T, k: ("w2", "i2"))
    monkeypatch.setattr(CD, "host_prog", lambda md, io, prog: (io, prog))
    ran = []
    monkeypatch.setattr(ttnn, "generic_op", lambda io, prog: ran.append(prog))
    called = {}

    def fake_dspo(md, gate, rc, routs, build, io, dspo, T):
        called.update(routs=routs, dspo=dspo, T=T, prog=build(None, done=("c", 7)))
        return True

    monkeypatch.setattr(RS, "_dspo", fake_dspo)
    monkeypatch.setattr(kft_fpf, "take", lambda *a: None)
    g = object.__new__(R.DSV41Gate)
    g._E, g.k, g.scaling_factor = 384, 6, 1.5
    g._mm_consts = lambda S, *a: ("wk", "bias")
    g._fzt_dspo = ("dec", "htok")
    x = types.SimpleNamespace(shape=(1, 1, 12, 5120), device=lambda: "md")
    assert g._forward_fused2(x) == ("w2", "i2")
    assert ran == [] and called["dspo"] == ("dec", "htok") and called["T"] == 12 and called["routs"] == ("w2", "i2")
    assert seen["done"][-1] == ("c", 7) and "_fzt_dspo" not in g.__dict__
    # the merge refused: the router runs alone
    monkeypatch.setattr(RS, "_dspo", lambda *a: False)
    g._fzt_dspo = ("dec", "htok")
    assert g._forward_fused2(x) == ("w2", "i2") and ran == ["prog"]
