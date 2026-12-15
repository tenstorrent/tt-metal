# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-A (D-722): the host seam of ``QWEN4_WIDE_GDN=chunk`` (K-A's chunked ``gdn_step`` as ``WideMixers.gdn`` + K-B1's PENDING-mode ``GdnCommitWide``), on mocked ttnn ops / the K-H fakes.  Gates: the flag defaults to the
serial path and flags off is call-for-call K-H's (``WideMixers.gdn`` -> ``mixer_vk``, ``enable_vk(vk)`` one argument, ``GdnCommitWide(gdn, mesh, W)``, ``commit_wide`` -> ``set_adv(adv)``, the lever env unchanged); under the flag the
persistent buffers (``ring_stack``, ``rec``) are allocated by ``enable_chunk`` only, in the layout the committer validates, and ``mixer_chunk`` allocates nothing that outlives the call (trace capture safe); the chunked launch runs
inside ``chunk_round`` and restores the environment; ADV goes to the committer once per round with the live mask; every refusal is loud.  The kernel's own numerics: ``tests/perf/gdn`` (ttsim / chip windows).  The mock-device
compile of the whole seam: ``tests/perf/gdn/chunk_seam_mock.py``."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.test_mtp_wide_host import make_model
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model, model_build, mtp_wide
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import chunk_plan as CP
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import commit as C
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_wide import MtpWideModel, WideMixers

CHUNK_ENV = {
    "QWEN4_WIDE_GDN": "chunk",
    "QWEN4_GDN_COMMIT_WIDE": "1",
    "QWEN4_WIDE_TIMING_ONLY": "1",
    "QWEN4_GDN_DEPTH_OUT": "1",
    "QWEN4_GDN_DEPTH_IN_ITEMS": "1",
    "QWEN4_GDN_TAPS_PACKED": "1",
    "QWEN4_GDN_OUTLINE": "1",
}
WIDE_NAMES = (
    "QWEN4_WIDE",
    "QWEN4_DFL_K",
    "QWEN4_WIDE_GDN",
    "QWEN4_GDN_CHUNK",
    "QWEN4_GDN_COMMIT_WIDE",
    "QWEN4_GDN_COMMIT",
    "QWEN4_WIDE_TIMING_ONLY",
    "QWEN4_WIDE_ABLATE",
    "QWEN4_GDN_ROWS_STUB",
    "QWEN4_GDN_ROWS_CHUNKED_STUB",
    "QWEN4_GDN_REC_STRIDE",
    "QWEN4_GDN_CHUNK_OPT",
    "QWEN4_GDN_ROWS_FULL",
)


@pytest.fixture
def env(monkeypatch):
    for n in WIDE_NAMES:
        monkeypatch.delenv(n, raising=False)
    return monkeypatch


def chunk_on(monkeypatch):
    for k, v in CHUNK_ENV.items():
        monkeypatch.setenv(k, v)


# ---- WideMixers: the dispatch and the build check ---------------------------------------------------------------------------------------------------------
class RecLayer:
    kind = "gdn"

    def __init__(self):
        self.log = []

    def mixer_vk(self, block, lc, k=None):
        self.log.append(("mixer_vk", block, lc, k))
        return "serial"

    def mixer_chunk(self, block, lc, k):
        self.log.append(("mixer_chunk", block, lc, k))
        return "chunk"


def test_widemixers_gdn_is_serial_unless_the_flag_says_chunk(env):
    lay = RecLayer()
    assert WideMixers.gdn(lay, "b", "lc", 7) == "serial" and lay.log == [("mixer_vk", "b", "lc", 7)]
    env.setenv("QWEN4_WIDE_GDN", "serial")
    lay.log.clear()
    assert WideMixers.gdn(lay, "b", "lc", 3) == "serial" and lay.log == [("mixer_vk", "b", "lc", 3)]
    env.setenv("QWEN4_WIDE_GDN", "chunk")
    lay.log.clear()
    assert WideMixers.gdn(lay, "b", "lc", 5) == "chunk" and lay.log == [("mixer_chunk", "b", "lc", 5)]


def test_widemixers_check(env, monkeypatch, expect_error):
    monkeypatch.setattr(gs, "KERNEL_REAL", False)  # the census stub: the timing acknowledgement is part of the contract
    WideMixers.check({})  # K-H's check, unchanged
    WideMixers.check({"QWEN4_WIDE_GDN": "serial", "QWEN4_GDN_DEPTH_OUT": "2"})
    with expect_error(NotImplementedError, match="K-A's chunked GDN kernel is wired behind QWEN4_WIDE_GDN=chunk"):
        WideMixers.check({"QWEN4_GDN_CHUNK": "1"})  # K-H's placeholder name stays refused (also under the real flag)
    with expect_error(NotImplementedError, match="not under this name"):
        WideMixers.check({"QWEN4_GDN_CHUNK": "1", "QWEN4_WIDE_GDN": "chunk"})
    WideMixers.check({"QWEN4_GDN_CHUNK": "0"})
    good = {**CHUNK_ENV, "QWEN4_GDN_CHUNK_OPT": "127"}
    WideMixers.check(good)
    for drop in ("QWEN4_GDN_COMMIT_WIDE", "QWEN4_WIDE_TIMING_ONLY", "QWEN4_GDN_TAPS_PACKED"):
        with expect_error(ValueError):
            WideMixers.check({k: v for k, v in good.items() if k != drop})
    with expect_error(ValueError, match="'chunked': one of"):
        WideMixers.check({"QWEN4_WIDE_GDN": "chunked"})


def test_the_stub_is_timing_only_until_the_real_kernel_flag(env, monkeypatch, expect_error):
    good = {k: v for k, v in {**CHUNK_ENV, "QWEN4_GDN_CHUNK_OPT": "127"}.items() if k != "QWEN4_WIDE_TIMING_ONLY"}
    monkeypatch.setattr(gs, "KERNEL_REAL", False)
    with expect_error(ValueError, match="QWEN4_WIDE_TIMING_ONLY=1"):
        WideMixers.check(good)
    monkeypatch.setattr(gs, "KERNEL_REAL", True)  # G-A1: the real kernel needs no acknowledgement
    WideMixers.check(good)
    with expect_error(ValueError, match="OPT & 3 == 3"):
        WideMixers.check({**good, "QWEN4_GDN_CHUNK_OPT": "1"})


# ---- the layer: enable_chunk allocates, mixer_chunk launches ----------------------------------------------------------------------------------------------
class FakeTensor:
    def __init__(self, shape, dtype, layout, device, mc):
        self.shape, self.dtype, self.layout, self.device, self.mc = tuple(shape), dtype, layout, device, mc

    def __repr__(self):
        return f"FakeTensor{self.shape}"


def shard(rows=4, packed=True):
    sh = L.GdnShard.__new__(L.GdnShard)
    sh.mesh, sh.rows = "mesh", rows
    sh.ring = tuple(f"ring{i}" for i in range(4))
    sh.taps, sh.constants, sh.norm, sh.state, sh.out = "taps", "const", "norm", "state", "out"
    sh.packed_taps = "packed" if packed else None
    sh.ring_stack, sh.table = "stack", "table"
    return sh


def patch_alloc(monkeypatch, log):
    monkeypatch.setattr(ttnn, "ReplicateTensorToMesh", lambda mesh: ("rep", mesh))

    def from_torch(t, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None):
        assert device == "mesh" and mesh_mapper == ("rep", "mesh") and memory_config == L.DRAM
        x = FakeTensor(t.shape, dtype, layout, device, memory_config)
        log.append(x)
        return x

    monkeypatch.setattr(ttnn, "from_torch", from_torch)


@pytest.mark.parametrize("B,W", [(4, 4), (4, 5), (4, 6), (4, 8), (8, 4)])
def test_enable_chunk_allocates_the_committer_layout(monkeypatch, B, W):
    log = []
    patch_alloc(monkeypatch, log)
    sh = shard(B)
    vk = SimpleNamespace(W=W, k=W - 1)
    sh.enable_chunk(vk)
    assert (sh.W, sh.k, sh.vk, sh.snaps) == (W, W - 1, vk, None)
    assert len(log) == 2 and log == [sh.ring_stack, sh.rec]
    assert sh.ring_stack.shape == (1, 1, 32 * I.ring_pages(W), 2048)  # K-B1's GdnCommitWide validates this exactly
    assert (sh.ring_stack.dtype, sh.ring_stack.layout) == (ttnn.bfloat16, ttnn.TILE_LAYOUT)
    assert (
        sh.rec.shape == CP.rec_shape(B) == (B * 8 * I.MAX_W, 1, 1, 272)
    )  # the records of the widest round: any width fits
    assert (sh.rec.dtype, sh.rec.layout) == (ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    assert not hasattr(sh, "wk")  # no per-page roles / dense snapshots: V2 moves no state


def test_enable_chunk_refuses_a_shape_the_kernel_cannot_run(monkeypatch, expect_error):
    patch_alloc(monkeypatch, [])
    for rows, W in ((8, 8), (4, 9), (4, 1)):
        with expect_error(ValueError):
            shard(rows).enable_chunk(SimpleNamespace(W=W, k=W - 1))


def patch_mixer(monkeypatch, sh, log):
    proj = SimpleNamespace(shape=(32, 3136))
    sh.project = lambda block: log.append(("project", block)) or proj
    sh.out_project = lambda both=None: log.append(("out_project",)) or "res"
    monkeypatch.setattr(ttnn, "Shape", lambda dims: tuple(dims))
    monkeypatch.setattr(ttnn, "reshape", lambda t, *shapes: log.append(("reshape", t, shapes)) or "view")
    monkeypatch.setattr(ttnn, "deallocate", lambda t: log.append(("deallocate", t)))

    def run(*args, **kw):
        log.append(
            (
                "run",
                args,
                kw,
                {
                    k: os.environ.get(k)
                    for k in (
                        "QWEN4_GDN_ROWS_STUB",
                        "QWEN4_GDN_ROWS_CHUNKED_STUB",
                        "QWEN4_GDN_REC_STRIDE",
                        "QWEN4_GDN_CHUNK_REAL",
                    )
                },
            )
        )

    monkeypatch.setattr(L.gs, "run", run)
    monkeypatch.setattr(
        ttnn, "from_torch", lambda *a, **k: pytest.fail("mixer_chunk allocates (a trace capture would see it)")
    )
    monkeypatch.setattr(ttnn, "zeros", lambda *a, **k: pytest.fail("mixer_chunk allocates"))
    monkeypatch.setattr(ttnn, "empty", lambda *a, **k: pytest.fail("mixer_chunk allocates"), raising=False)
    return proj


@pytest.mark.parametrize("w,packed", [(8, True), (6, True), (4, False)])
def test_mixer_chunk_is_one_launch_in_the_chunk_round(env, monkeypatch, w, packed):
    monkeypatch.setattr(gs, "KERNEL_REAL", False)  # the census stub's operands (the old ring slots)
    sh = shard(4, packed)
    sh.rec = "rec"
    log = []
    proj = patch_mixer(monkeypatch, sh, log)
    assert sh.mixer_chunk("block", w) == "res"
    assert [e[0] for e in log] == ["project", "reshape", "run", "deallocate", "out_project"]
    _, t, shapes = log[1]
    assert (
        t is proj and shapes[0] == (1, 1, 4 * w, 3136) and shapes[1] == (1, 1, L.ROWS, 3136)
    )  # B w rows of the stub's lane x row blocks, in the 32-row tile
    _, args, kw, seen = log[2]
    assert args == ("view", ["ring0", "ring1", "ring2"], "ring3", "taps", "const", "norm", "state", "out")
    assert kw == dict(rec="rec", **({"packed_taps": "packed"} if packed else {}))
    assert seen == {
        "QWEN4_GDN_ROWS_STUB": str(w),
        "QWEN4_GDN_ROWS_CHUNKED_STUB": "1",
        "QWEN4_GDN_REC_STRIDE": "8",
        "QWEN4_GDN_CHUNK_REAL": "0",
    }
    assert log[3] == ("deallocate", proj)
    assert all(
        os.environ.get(k) is None
        for k in ("QWEN4_GDN_ROWS_STUB", "QWEN4_GDN_ROWS_CHUNKED_STUB", "QWEN4_GDN_REC_STRIDE")
    )


@pytest.mark.parametrize("w", [8, 5, 4])
def test_the_real_mixer_chunk_launches_on_the_stacked_ring_and_the_commit_table(env, monkeypatch, w):
    """G-A1: no old ring slots (``older`` / ``newest`` are None), the stacked ring and the committer's table are the operands, the projection view is the same B w carrier rows, the launch is built as REAL."""
    monkeypatch.setattr(gs, "KERNEL_REAL", True)
    sh = shard(4)
    sh.rec = "rec"
    log = []
    patch_mixer(monkeypatch, sh, log)
    assert sh.mixer_chunk("block", w) == "res"
    assert [e[0] for e in log] == ["project", "reshape", "run", "deallocate", "out_project"]
    assert log[1][2][0] == (1, 1, 4 * w, 3136)
    _, args, kw, seen = log[2]
    assert args == ("view", None, None, "taps", "const", "norm", "state", "out")
    assert kw == dict(rec="rec", packed_taps="packed", ring_stack="stack", table="table")
    assert seen["QWEN4_GDN_CHUNK_REAL"] == "1" and seen["QWEN4_GDN_ROWS_STUB"] == str(w)
    assert os.environ.get("QWEN4_GDN_CHUNK_REAL") is None


def test_the_real_mixer_chunk_needs_the_commit_table(env, monkeypatch, expect_error):
    monkeypatch.setattr(gs, "KERNEL_REAL", True)
    sh = shard(4)
    sh.rec, sh.table = "rec", None
    patch_mixer(monkeypatch, sh, [])
    with expect_error(RuntimeError, match="commit table of GdnCommitWide"):
        sh.mixer_chunk("block", 8)
    assert os.environ.get("QWEN4_GDN_CHUNK_REAL") is None


def test_mixer_chunk_restores_the_environment_when_the_launch_raises(env, monkeypatch, expect_error):
    sh = shard(4)
    sh.rec = "rec"
    log = []
    patch_mixer(monkeypatch, sh, log)
    env.setenv("QWEN4_GDN_ROWS_STUB", "3")  # a user's own value comes back
    monkeypatch.setattr(L.gs, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with expect_error(RuntimeError):
        sh.mixer_chunk("block", 8)
    assert os.environ["QWEN4_GDN_ROWS_STUB"] == "3" and "QWEN4_GDN_REC_STRIDE" not in os.environ


def test_reset_zeroes_the_stacked_ring_only_when_it_exists(monkeypatch):
    sh = L.GdnShard.__new__(L.GdnShard)
    zeroed = []
    monkeypatch.setattr(L.reset_fast, "device", lambda: True)
    monkeypatch.setattr(L.reset_fast, "zero_", lambda t: zeroed.append(t))
    sh._zero_chunk()  # the serial shard has no ring_stack: nothing happens
    assert zeroed == []
    sh.ring_stack = "stack"
    sh._zero_chunk()
    assert zeroed == ["stack"]  # the records are NOT reset: the commit table's lane word 0 is "no replay"
    # reset() calls it on both paths (the device zero path returns early)
    sh.state, sh.ring, sh.rows = "state", ("r0", "r1", "r2", "r3"), 4
    zeroed.clear()
    sh.reset()
    assert zeroed == ["state", "r0", "r1", "r2", "r3", "stack"]


# ---- ConverterLayer: enable_vk(vk, chunk) / mixer_chunk ----------------------------------------------------------------------------------------------------
def gdn_layer(mix):
    lb = model_build.ConverterLayer.__new__(model_build.ConverterLayer)
    lb.kind, lb.mix, lb.hc = "gdn", mix, {}
    return lb


def test_converter_layer_dispatches_the_chunk_enable_and_keeps_the_serial_call(expect_error):
    got = []
    mix = SimpleNamespace(
        enable_vk=lambda *a, **kw: got.append(("vk", a, kw)),
        enable_chunk=lambda *a, **kw: got.append(("chunk", a, kw)),
        mixer_chunk=lambda b, w: got.append(("mixer_chunk", b, w)) or "o",
    )
    lb = gdn_layer(mix)
    vk = SimpleNamespace(live_rows=20)
    lb.set_hc_live_rows = lambda n: got.append(("live_rows", n))
    lb.enable_vk(vk)
    assert got == [("live_rows", 20), ("vk", (vk,), {})]  # flags off: K-H's call, one positional argument
    got.clear()
    lb.enable_vk(vk, chunk=True)
    assert got == [("live_rows", 20), ("chunk", (vk,), {})]
    got.clear()
    assert lb.mixer_chunk("blk", "ctx", 7) == "o" and got == [("mixer_chunk", "blk", 8)]  # k + 1 rows per user
    q = model_build.ConverterLayer.__new__(model_build.ConverterLayer)
    q.kind, q.mix, q.hc = (
        "qsa",
        SimpleNamespace(enable_lanes=lambda *a: got.append(("lanes", a)), pair=1, perm_in=object()),
        {},
    )
    got.clear()
    q.enable_vk(SimpleNamespace(lane_perms=lambda pair, canonical=False: (pair, canonical, "ckc")), chunk=True)
    assert got == [("lanes", (1, True, "ckc"))]  # QSA layers are not touched by the GDN flag


# ---- the committer: PENDING under the flag, K-H's call without it ---------------------------------------------------------------------------------------------
class FakeCommitWide:
    calls = []

    def __init__(self, *a, **kw):
        FakeCommitWide.calls.append((a, kw))


def committer_model(chunk_stack=True):
    m = MtpWideModel.__new__(MtpWideModel)
    ring = {"ring_stack": "stack"} if chunk_stack else {}
    m.layers = [
        SimpleNamespace(kind="gdn", mix=SimpleNamespace(**ring)),
        SimpleNamespace(kind="qsa", mix=SimpleNamespace()),
        SimpleNamespace(kind="gdn", mix=SimpleNamespace(**ring)),
    ]
    m.mesh, m.W = "mesh", 8
    return m


@pytest.fixture
def fake_commit_wide(monkeypatch):
    import models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit.wide as W

    FakeCommitWide.calls = []
    monkeypatch.setattr(W, "GdnCommitWide", FakeCommitWide)
    return FakeCommitWide


def test_committer_is_pending_under_the_chunk_flag(env, fake_commit_wide):
    env.setenv("QWEN4_GDN_COMMIT_WIDE", "1")
    env.setenv("QWEN4_WIDE_GDN", "chunk")
    m = committer_model()
    assert isinstance(m._make_committer(), FakeCommitWide)
    ((args, kw),) = fake_commit_wide.calls
    assert (
        len(args) == 3 and len(args[0]) == 2 and args[1:] == ("mesh", 8) and kw == {"mode": C.PENDING}
    )  # the two GDN shards only


def test_committer_call_is_khs_without_the_flag(env, fake_commit_wide):
    env.setenv("QWEN4_GDN_COMMIT_WIDE", "1")
    for flag in (None, "serial"):
        fake_commit_wide.calls.clear()
        if flag:
            env.setenv("QWEN4_WIDE_GDN", flag)
        committer_model()._make_committer()
        ((args, kw),) = fake_commit_wide.calls
        assert len(args) == 3 and kw == {}  # the default mode is SNAPSHOT: the call is argument for argument K-H's


def test_committer_refusals_and_the_default(env, fake_commit_wide, expect_error):
    assert committer_model()._make_committer() is None  # QWEN4_GDN_COMMIT_WIDE unset: the where-chain
    env.setenv("QWEN4_GDN_COMMIT_WIDE", "1")
    with expect_error(NotImplementedError, match="ring_stack"):
        committer_model(chunk_stack=False)._make_committer()  # the serial layers (enable_vk) have no stack


# ---- commit_wide: ADV once per round, with the live mask ------------------------------------------------------------------------------------------------------
class FakeCommitter:
    def __init__(self):
        self.calls = []

    def set_adv(self, *a, **kw):
        self.calls.append((a, kw))

    def run(self):
        self.calls.append("run")


def pending_model(trace=False):
    m = make_model(B=4, W=8, trace=trace)
    m.committer = FakeCommitter()
    m._pending, m._pending_w = True, 8
    m.dev.round_tokens = np.zeros((4, 8), dtype=np.int64)  # the fake device's pending round
    m._ph = lambda name, tp: tp
    m._commit_body = lambda w: m.committer.run()
    return m


def test_commit_wide_forwards_adv_and_live_once(env):
    m = pending_model()
    adv = np.array([1, 8, 3, 2])
    m.commit_wide(np.zeros(4, dtype=np.int64), adv)
    ((a, kw),) = m.committer.calls[:1]
    assert np.array_equal(a[0], adv) and kw == {}  # flags off / no mask: set_adv(adv), exactly as K-H
    m = pending_model()
    live = np.array([True, True, False, True])
    m.commit_wide(np.zeros(4, dtype=np.int64), adv, live=live)
    ((a, kw),) = m.committer.calls[:1]
    assert np.array_equal(a[0], adv) and np.array_equal(kw["live"], live)
    assert (
        m.committer.calls.count("run") == 1
    )  # one committer launch per round (after the last layer), none from commit_wide's ADV upload


def test_commit_wide_refuses_a_second_commit_and_bad_adv(env, expect_error):
    m = pending_model()
    with expect_error(ValueError, match="advance index must be 4 values in 1..8"):
        m.commit_wide(np.zeros(4, dtype=np.int64), np.array([1, 9, 1, 1]))
    m.commit_wide(np.zeros(4, dtype=np.int64), np.array([1, 2, 3, 4]))
    with expect_error(RuntimeError, match="no uncommitted round"):
        m.commit_wide(np.zeros(4, dtype=np.int64), np.array([1, 2, 3, 4]))


def test_reset_state_clears_the_replay_table_only_in_chunk_mode(env, monkeypatch):
    seen = []
    monkeypatch.setattr(mtp_wide.Qwen4Model, "reset_state", lambda self: seen.append("base"))
    m = make_model(ple=False)
    m.committer = FakeCommitter()
    del m.reset_state  # the fake's lambda shadows the class method
    m.chunk = False
    MtpWideModel.reset_state(m)
    assert m.committer.calls == [] and seen == ["base"]
    m.chunk = True
    m._pending = True
    MtpWideModel.reset_state(m)
    ((a, kw),) = m.committer.calls
    assert not np.asarray(a[0]).any() and not np.asarray(kw["live"]).any() and len(a[0]) == 4 and m._pending is False
    m = make_model(ple=False)
    del m.reset_state
    m.committer = None
    m.chunk = True
    MtpWideModel.reset_state(m)  # chunk without a committer cannot happen at build (check_flags), but must not crash


# ---- the constructor: order (buffers before capture) and flags-off identity ---------------------------------------------------------------------------------------
def src_ctor():
    import inspect

    return " ".join(inspect.getsource(MtpWideModel.__init__).split())


def test_constructor_checks_then_allocates_then_builds_the_committer():
    s = src_ctor()
    i_check, i_build, i_enable, i_commit = (
        s.index("WideMixers.check()"),
        s.index("CP.check_build(gdn_step, B, w)"),
        s.index("layer.enable_vk(self.vk, chunk=True) if self.chunk else layer.enable_vk(self.vk)"),
        s.index("self.committer = self._make_committer()"),
    )
    assert (
        i_check < s.index("Qwen4Model.__init__") < i_build < i_enable < i_commit
    )  # refusals before the multi-minute build; L1 contract before the buffers
    assert i_commit < s.index("hc_taps.install_from_env") < s.index("self._cm = {}")
    assert (
        "driver.capture" not in s and "begin_trace" not in s
    )  # no trace is opened in the constructor: every persistent buffer exists before the first capture
    assert s.count("self.chunk = CP.active()") == 1


def test_the_committers_table_reaches_every_gdn_layer_and_the_live_mask_is_the_chunk_models():
    s = src_ctor()
    i = s.index("self.committer = self._make_committer()")
    assert (
        "layer.mix.table, layer.mix.committer = self.committer.table, self.committer" in s[i : i + 400]
        and "CP.active() and self.committer is not None" in s[i : i + 200]
    )
    m = MtpWideModel.__new__(MtpWideModel)
    m.committer = None
    assert MtpWideModel.commit_live.fget(m) is False


def test_commit_live_follows_the_flag_and_the_committer(env):
    m = MtpWideModel.__new__(MtpWideModel)
    m.committer = object()
    assert m.commit_live is False  # serial: K-H's call, two arguments
    env.setenv("QWEN4_WIDE_GDN", "chunk")
    assert m.commit_live is True
    m.committer = None
    assert m.commit_live is False


def test_no_allocation_in_the_round_paths():
    import inspect

    for fn in (L.GdnShard.mixer_chunk, MtpWideModel._commit_body, WideMixers.gdn):
        src = inspect.getsource(fn)
        assert not any(n in src for n in ("from_torch", "ttnn.zeros", "ttnn.empty", "allocate_tensor")), fn.__qualname__


def test_lever_defaults_are_untouched_without_the_flag(env, monkeypatch):
    def run(extra):
        e = {"QWEN4_B": "4", **extra}
        monkeypatch.setattr(os, "environ", e)
        monkeypatch.setattr(model, "_PRINTED", set())
        ret = model.apply_lever_defaults(live=4, v2=True, ring=True)
        return dict(e), ret

    base_env, base_ret = run({})
    off_env, off_ret = run({"QWEN4_WIDE_GDN": "serial"})
    assert {k: v for k, v in off_env.items() if k != "QWEN4_WIDE_GDN"} == base_env and off_ret == base_ret
    wide_env, _ = run({"QWEN4_WIDE": "8"})  # K-H's wide flag alone: the chunk contract is NOT applied
    assert "QWEN4_GDN_CHUNK_OPT" not in wide_env and "QWEN4_GDN_DEPTH_OUT" not in wide_env
    on_env, _ = run({"QWEN4_WIDE": "8", "QWEN4_WIDE_GDN": "chunk"})
    assert (
        on_env["QWEN4_GDN_CHUNK_OPT"] == "127"
        and on_env["QWEN4_GDN_DEPTH_OUT"] == "1"
        and on_env["QWEN4_GDN_FILL_UNROLL"] == "1"
    )
    assert on_env["QWEN4_GDN_TAPS_PACKED"] == "1" and on_env["QWEN4_GDN_DEPTH_IN_ITEMS"] == "1"


def test_k_a_names_do_not_leak_into_the_serial_sources():
    """Flags off, the gdn_step / layer sources differ from K-H's only by code that is behind the new methods: the serial mixers and the existing kernels' defaults are not edited."""
    import inspect

    for fn in (L.GdnShard.mixer_vk, L.GdnShard.commit_vk, L.GdnShard.enable_vk):
        src = inspect.getsource(fn)
        assert "chunk" not in src.lower() and "rec_stride" not in src, fn.__qualname__
