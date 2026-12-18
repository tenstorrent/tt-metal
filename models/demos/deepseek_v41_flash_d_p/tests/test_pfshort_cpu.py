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
