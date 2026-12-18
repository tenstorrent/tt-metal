# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device): DSV41_PFSHORT_TRACE, the trace keys of a cold partial chunk whose served snapshot starts below 0 (cap < 128)."""

import types

import pytest

from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT
from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

OK = dict(
    acks=False,
    vis=False,
    gap_feed=False,
    keep_last_out=True,
    first_layer=0,
    host_ids=True,
    dev_ids=False,
    trace_safe=True,
    engram_ok=True,
    win_sig=((), ()),
)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("DS41_KV_BLOCK_SIZE", raising=False)
    monkeypatch.delenv("DSV41_PFSHORT_TRACE_FILE", raising=False)
    monkeypatch.setenv("PONE_P_TRACE_B", "1")
    return monkeypatch


def _key(start, end, chunk=1024):
    short = AD._short_cap(start, end, chunk)
    snap = AD._snap_outside(start, end, chunk) and short is None
    return PT.chunk_key(chunk, 32, start, end, True, False, snap_outside=snap, short_cap=short, **OK)


def test_off_by_default_short_chunks_stay_eager(env):
    env.delenv("DSV41_PFSHORT_TRACE", raising=False)
    for e in (1, 18, 63, 64, 100, 127):
        assert AD._short_cap(0, e, 1024) is None
        key, why = _key(0, e)
        assert key is None and why.startswith("partial chunk whose snapshot starts before it"), (e, why)
    key, why = _key(0, 128)
    assert key is not None and key.kind == "zone_p_cold+out"


def test_short_classes_by_cap(env):
    env.setenv("DSV41_PFSHORT_TRACE", "1")
    kinds = {}
    for e in range(1, 1024):
        key, why = _key(0, e)
        assert key is not None, (e, why)
        kinds.setdefault(key.kind, []).append(e)
    assert kinds["zone_p_cold+out+s0"] == list(range(1, 64))
    assert kinds["zone_p_cold+out+s64"] == list(range(64, 128))
    assert kinds["zone_p_cold+out"] == list(range(128, 1024))  # (unchanged: the snapshot is the chunk's own)
    assert set(kinds) == {"zone_p_cold+out+s0", "zone_p_cold+out+s64", "zone_p_cold+out"}
    # (5120: the same classes)
    assert _key(0, 18, 5120)[0].kind == "zone_p_cold+out+s0"


def test_only_cold_chunks(env):
    """a partial chunk at start > 0 whose snapshot reaches before it reads rows an earlier chunk wrote: still eager"""
    env.setenv("DSV41_PFSHORT_TRACE", "1")
    assert AD._short_cap(4096, 4096 + 100, 1024) is None
    key, why = _key(4096, 4096 + 100)
    assert key is None and why.startswith("partial chunk whose snapshot starts before it")
    assert AD._short_cap(0, 1024, 1024) is None  # (full)


def test_kv_block_32(env):
    env.setenv("DSV41_PFSHORT_TRACE", "1")
    env.setenv("DS41_KV_BLOCK_SIZE", "32")
    caps = sorted({AD._short_cap(0, e, 1024) for e in range(1, 128)})
    assert caps == [0, 32, 64, 96]


def test_live_switch_file(env, tmp_path):
    env.setenv("DSV41_PFSHORT_TRACE", "1")
    f = tmp_path / "sw"
    env.setenv("DSV41_PFSHORT_TRACE_FILE", str(f))
    assert PT.pfshort_trace_on()  # (no file yet: the boot value)
    f.write_text("0\n")
    assert not PT.pfshort_trace_on() and AD._short_cap(0, 18, 1024) is None
    f.write_text("1\n")
    assert PT.pfshort_trace_on() and AD._short_cap(0, 18, 1024) == 0


def test_kept_output_and_fin_kinds(env):
    env.setenv("DSV41_PFSHORT_TRACE", "1")
    key, _ = _key(0, 100)
    assert AD._keeps_out(key.kind) and AD._keeps_out(key.kind + "+fin")


def test_lane_requests_add_a_cap0_request(env):
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW

    env.setenv("DSV41_PONE_LANE", "1")
    be = types.SimpleNamespace(
        sizes=(5120, 1024), LANE_REQUESTS=PW.PoneBackend.LANE_REQUESTS, SHORT_REQUESTS=PW.PoneBackend.SHORT_REQUESTS
    )
    env.delenv("DSV41_PFSHORT_TRACE", raising=False)
    assert PW.PoneBackend._lane_requests(be) == (1024, 724, 100)
    env.setenv("DSV41_PFSHORT_TRACE", "1")
    got = PW.PoneBackend._lane_requests(be)
    assert got == (1024, 724, 100, 40)
    assert {AD._short_cap(0, n, 1024) for n in got} == {None, 64, 0}
    be.sizes = (5120,)
    assert PW.PoneBackend._lane_requests(be) == ()


def test_call_profiler_file_trigger(tmp_path, monkeypatch):
    import os

    from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

    monkeypatch.setattr(PD, "gen_log", lambda m: None)
    prof = PD._CallProf(str(tmp_path))
    calls = []
    assert prof.run("short", lambda: calls.append(1) or 7) == 7 and prof.left == 0  # (no start file: not profiled)
    (tmp_path / "start").write_text("3 eager\n")
    for k in range(3):
        prof.run("short" if k else "other", lambda: calls.append(1))
    assert (tmp_path / "done_eager").exists() and prof.left == 0
    assert sorted(p.name for p in tmp_path.glob("pfprof_*.pstats")) == [
        "pfprof_eager_other.pstats",
        "pfprof_eager_short.pstats",
    ]
    prof.run("short", lambda: calls.append(1))  # (the same start file: no new round)
    assert prof.left == 0 and len(calls) == 5
    (tmp_path / "start").write_text("1 traced\n")
    os.utime(tmp_path / "start", ns=(1, 10**18))
    prof.run("short", lambda: calls.append(1))
    assert (tmp_path / "done_traced").exists() and (tmp_path / "pfprof_traced_short.pstats").exists()


def _scalars_with_fake_ttnn(monkeypatch, log):
    """tt/chunk_scalars.py loaded fresh with a fake ttnn that keeps each device tensor's value (allocation included)"""
    import importlib.util
    import os
    import sys

    import torch

    class T:
        def __init__(self, v):
            self.value = v

        def buffer_address(self):
            return id(self)

    m = types.ModuleType("ttnn")
    m.uint32, m.float32, m.ROW_MAJOR_LAYOUT, m.TILE_LAYOUT, m.DRAM_MEMORY_CONFIG = "u32", "f32", "rm", "tile", "dram"
    m.PlacementReplicate = lambda: "rep"
    m.MeshMapperConfig = lambda placements: ("cfg", tuple(placements))
    m.create_mesh_mapper = lambda mesh, cfg: ("mapper", cfg)
    m.from_torch = lambda t, dtype, layout, mesh_mapper: ("host", t.to(torch.float64).reshape(-1).tolist())

    def to_device(h, mesh, memory_config):
        log.append("alloc")
        return T(h[1])

    def copy_host_to_device_tensor(h, t):
        log.append("h2d")
        t.value = h[1]

    m.to_device, m.copy_host_to_device_tensor = to_device, copy_host_to_device_tensor
    monkeypatch.setitem(sys.modules, "ttnn", m)
    p = os.path.join(os.path.dirname(__file__), "..", "tt", "chunk_scalars.py")
    spec = importlib.util.spec_from_file_location("pfshort_chunk_scalars", p)
    cs_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs_mod)
    return cs_mod


@pytest.mark.parametrize("cache", ["0", "1"])
def test_scalar_cache_skips_only_unchanged_writes(monkeypatch, cache):
    """DSV41_PFSHORT_SCALAR_CACHE=1: a chunk whose scalar / table values equal the last written ones writes nothing for them; every device
    value after every chunk is what the uncached path leaves"""
    log = []
    CS = _scalars_with_fake_ttnn(monkeypatch, log)
    monkeypatch.setenv("PONE_P_TRACE", "1")
    monkeypatch.setenv("DSV41_PFSHORT_SCALAR_CACHE", cache)
    cs = CS.instance(object())
    a = cs.declare(("ix_start", 2), CS.ix_start_rows(2))
    e = cs.declare("end")
    f = cs.declare_f32("valid_f32", lambda c: float(c["end"] - c["start"]))
    seq = [(0, 1024, 18), (0, 1024, 18), (0, 1024, 363), (0, 1024, 363), (1024, 1024, 2048), (0, 1024, 18)]
    n = []
    for start, chunk, end in seq:
        log.clear()
        words = cs.begin_chunk(start, chunk, end=end)
        n.append(log.count("h2d"))
        assert cs.table.value == [float(w) for w in words]
        assert a.value == [start // 2] and e.value == [end] and f.value == [float(end - start)]
    if cache == "1":
        assert n[1] == 0 and n[3] == 0  # (the same chunk again: nothing written)
        assert n[2] == 3  # (end changed: the table, the end scalar, the f32 one)
        assert cs.skipped > 0
    else:
        assert n == [4] * len(seq)


def test_scalar_cache_live_switch_never_skips_an_unseen_value(monkeypatch, tmp_path):
    """switched off, values keep being recorded: switched on again, a value changed meanwhile is written"""
    log = []
    CS = _scalars_with_fake_ttnn(monkeypatch, log)
    monkeypatch.setenv("PONE_P_TRACE", "1")
    monkeypatch.setenv("DSV41_PFSHORT_SCALAR_CACHE", "1")
    sw = tmp_path / "sw"
    monkeypatch.setenv("DSV41_PFSHORT_SCALAR_CACHE_FILE", str(sw))
    cs = CS.instance(object())
    e = cs.declare("end")
    sw.write_text("1\n")
    cs.begin_chunk(0, 1024, end=18)
    sw.write_text("0\n")
    log.clear()
    cs.begin_chunk(0, 1024, end=18)
    assert log.count("h2d") == 2  # (off: the table and the scalar written again)
    cs.begin_chunk(0, 1024, end=363)
    sw.write_text("1\n")
    log.clear()
    cs.begin_chunk(0, 1024, end=363)
    assert log.count("h2d") == 0 and e.value == [363]
    log.clear()
    cs.begin_chunk(0, 1024, end=18)
    assert log.count("h2d") == 2 and e.value == [18]
