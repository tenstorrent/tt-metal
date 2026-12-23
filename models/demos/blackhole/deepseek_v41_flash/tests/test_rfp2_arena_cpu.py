# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_RFP2_ARENA_BYTES (rf-pstep2, CPU only): the MoE combine's arena pinned (CombineConfig.arena_bytes) instead of
sized from the largest free L1 block at P's build (d_p tt/combine_arena.py, tt/moe_block_v2_adapter.py block()).

* unset / "" / "0": the block is built exactly as before (no combine= argument, no L1 query);
* a pin: CombineConfig.arena_bytes = the pin at every chunk size; above the auto plan of the LFB -> raises; below the
  chunk's worst-case routed rows (or a block that falls back to splits) -> raises; the messages name the flag, the LFB,
  the auto plan and the pin;
* the arithmetic: LFB 1,334,656 -> combine 1,298,432 / spec 1,318,912 (measured); the logged B=8 plan (combine 1258 KB,
  spec 1278 KB, A 24 D 3, relay rings at arena offset 718,464).

ttnn.bringup is not built on a CPU host: the adapter's _mb / _ForkMoEBlock / _l1_largest_free are replaced by fakes.

Run: PYTHONPATH=$PWD python -m pytest -q --noconftest -p no:cacheprovider -o addopts='' <this file>
"""

from __future__ import annotations

import types

import pytest

from models.demos.deepseek_v41_flash_d_p.tt import combine_arena as CA
from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as AD

raises = pytest.raises  # allow-pytest.raises: run with --noconftest (CPU, no repo conftest fixtures)
LFB = 1_334_656  # measured: auto combine 1,298,432 B, spec 1,318,912 B a bank
PIN = 1_277_952
N, W, A = 32, 5120, 24  # P's 4x8 mesh, DeepSeek-V4.1-Flash's routed row (10,240 B), the logged accumulators


class _Cfg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _CombineConfig:  # (the nanobind class: a no-arg init, fields set after)
    def __init__(self):
        self.accumulator_count, self.arena_bytes, self.depth = None, 0, 8


def _fake_mb():
    return types.SimpleNamespace(
        MoEBlockConfig=_Cfg,
        MoEBlockResources=lambda *a, **k: types.SimpleNamespace(),
        FlatLayoutOptions=_Cfg,
        CombineConfig=_CombineConfig,
    )


@pytest.fixture
def build(monkeypatch):
    """build(chunk, lfb=LFB, splits=1, fail=None) -> (the kwargs the block got, the L1 queries made)"""
    monkeypatch.delenv(CA.FLAG, raising=False)
    monkeypatch.setattr(AD, "_BLOCKS", {})
    monkeypatch.setattr(AD, "_mb", _fake_mb)

    def run(chunk, lfb=LFB, splits=1, fail=None):
        seen, queries = {}, []

        def fork(mesh, res, **kw):
            seen.update(kw)
            if fail:
                raise RuntimeError(fail)
            spec = types.SimpleNamespace(
                memory_config=types.SimpleNamespace(shard_spec=types.SimpleNamespace(shape=[1, 32]))
            )
            return types.SimpleNamespace(accumulators=A, splits=splits, row_blocks=1, pad_rows=0, arena_spec=spec,
                                         expert_kw={"layout": kw["layout"]},
                                         plan=types.SimpleNamespace(l1=types.SimpleNamespace(head_cb_floor=0)))  # fmt: skip

        monkeypatch.setattr(AD, "_ForkMoEBlock", fork)
        monkeypatch.setattr(AD, "_l1_largest_free", lambda mesh: queries.append(mesh) or lfb)
        layer = object.__new__(AD.TtMoEBlockV2Layer)
        layer.mesh = types.SimpleNamespace(shape=(4, 8))
        layer.chunk, layer.ring, layer.dims, layer.dtypes = chunk, 0, None, None
        layer.cfg = types.SimpleNamespace(dim=W)
        layer.block()
        return seen, queries

    return run


# ---- off: today's build ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value", [None, "", "0"])
@pytest.mark.parametrize("chunk", [5120, 1024])
def test_unset_leaves_the_block_config_untouched(build, monkeypatch, value, chunk):
    if value is not None:
        monkeypatch.setenv(CA.FLAG, value)
    kw, queries = build(chunk)
    assert set(kw) == {"dtypes", "max_tokens_per_expert", "layout"}  # (no combine=: MoEBlock's own CombineConfig())
    assert queries == []


# ---- the pin -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("chunk", [5120, 1024])
def test_pin_is_passed_through(build, monkeypatch, chunk):
    monkeypatch.setenv(CA.FLAG, str(PIN))
    kw, queries = build(chunk)
    assert kw["combine"].arena_bytes == PIN and kw["combine"].accumulator_count is None and kw["combine"].depth == 8
    assert len(queries) == 1
    assert CA.spec_bytes(PIN) == 1_298_432  # (what the block allocates a bank)


def test_pin_above_the_auto_plan_raises(build, monkeypatch):
    over = CA.auto_arena_bytes(LFB) + 2048
    monkeypatch.setenv(CA.FLAG, str(over))
    with raises(ValueError) as e:
        build(5120)
    msg = str(e.value)
    assert CA.FLAG in msg and f"LFB {LFB} B" in msg and "auto would plan combine 1298432 B" in msg and str(over) in msg
    # (the pin equal to the auto plan is allowed; above it raises at chunk 1024 too)
    monkeypatch.setenv(CA.FLAG, "1298432")
    build(5120)
    monkeypatch.setenv(CA.FLAG, str(over))
    with raises(ValueError, match=CA.FLAG):
        build(1024)
    # (a smaller LFB at the build - decode's L1 grew - moves the bound with it)
    monkeypatch.setenv(CA.FLAG, str(PIN))
    with raises(ValueError, match="above the auto plan"):
        build(5120, lfb=CA.exchange_reserve(0) + CA.spec_bytes(PIN) - 2048)


def test_pin_below_the_worst_case_rows_raises(build, monkeypatch):
    need = CA.row_need(N, 5120 // N, W, A)
    assert need["pin_min"] == 1_226_752
    monkeypatch.setenv(CA.FLAG, str(need["pin_min"] - 2048))
    with raises(ValueError) as e:
        build(5120)
    msg = str(e.value)
    assert CA.FLAG in msg and f"LFB {LFB} B" in msg and "1298432" in msg and "needs >= 1226752 B" in msg
    build(1024)  # (chunk 1024's rows need less: 2 fp32 rows an accumulator, not 7)
    monkeypatch.setenv(CA.FLAG, str(need["pin_min"]))
    build(5120)
    # (a pin the block only plans as splits)
    monkeypatch.setenv(CA.FLAG, str(PIN))
    with raises(ValueError, match="block splits 2"):
        build(5120, splits=2)


def test_pin_build_failure_names_the_flag(build, monkeypatch):
    monkeypatch.setenv(CA.FLAG, str(PIN))
    with raises(RuntimeError, match=f"{CA.FLAG}={PIN}: the MoE block does not plan at chunk 5120 .*LFB {LFB} B"):
        build(5120, fail="routed_experts_combine: no room for the accumulators' local ring")
    monkeypatch.delenv(CA.FLAG)
    with raises(RuntimeError, match="^routed_experts_combine"):
        build(5120, fail="routed_experts_combine: no room for the accumulators' local ring")


@pytest.mark.parametrize("value", ["1277951", "1000", "-2048", "12k", "1.2e6"])
def test_bad_values_raise(value):
    with raises(ValueError, match=CA.FLAG):
        CA.pin_from_env({CA.FLAG: value})


def test_env_values():
    assert CA.pin_from_env({}) is None and CA.pin_from_env({CA.FLAG: " 0 "}) is None
    assert CA.pin_from_env({CA.FLAG: "1277952"}) == CA.pin_from_env({CA.FLAG: "1_277_952"}) == PIN


# ---- the arithmetic --------------------------------------------------------------------------------------------------
def test_measured_pair():
    assert CA.TAIL_ROWS == 320 and CA.TAIL_BYTES == 20_480 and CA.exchange_reserve(0) == 15_360
    assert CA.auto_arena_bytes(LFB) == 1_298_432 and CA.spec_bytes(1_298_432) == 1_318_912
    # (the 32-row floor: every LFB in [1,334,656 - 384, 1,334,656 + 1,664) plans the same; static CBs up to 384 B too)
    assert {CA.auto_arena_bytes(LFB + d) for d in range(-384, 1664, 64)} == {1_298_432}
    assert CA.auto_arena_bytes(LFB, static_cb_bytes=384) == 1_298_432
    assert CA.auto_arena_bytes(LFB + 1664) == 1_298_432 + 2048 and CA.auto_arena_bytes(LFB - 448) == 1_298_432 - 2048
    # (the pin vs the failing arms' plan: 20,480 B a bank)
    assert CA.spec_bytes(1_298_432) - CA.spec_bytes(PIN) == 20_480


def test_plan_model_matches_the_logged_b8_plan():
    """rel_b8 / c_b8 (2026-12-23): combine arena 1258 KB, spec 1278 KB, A 24 D 3, relay rings at arena offset 718,464"""
    assert CA.row_slot(W) == (10_240, 5, 10_304)
    assert 1_288_192 >> 10 == 1258 and CA.spec_bytes(1_288_192) >> 10 == 1278
    p = CA.plan(N, 5120 // N, W, A, 1_288_192)
    assert (p["D"], p["landing"], p["local"], p["injection"]) == (3, 93, 8, 64)
    # (the ports' end -> the relay rings' offset: injection ring, accumulator table, CB_TAB)
    st = CA.state_bytes(N, A, relay1d=True)
    assert CA.align64(CA.align64(st + 64 * 10_304) + CA.align64(2 * N * A)) + CA.KTAB_CB == 718_464


def test_pin_rows():
    """the pin at chunk 5120 / 1024: D stays 3; the rows the 20,480 B take, and the worst case's margin"""
    S5, S1 = 5120 // N, 1024 // N
    fail, pin = CA.plan(N, S5, W, A, 1_298_432), CA.plan(N, S5, W, A, PIN)
    assert (fail["landing"], fail["local"], fail["slots"]) == (94, 8, 102)
    assert (pin["D"], pin["landing"], pin["local"], pin["slots"]) == (
        3,
        98,
        2,
        100,
    )  # (2 slots fewer; local ring 8 -> 2)
    assert CA.plan(N, S5, W, A, 1_288_192)["local"] == 8 and CA.plan(N, S5, W, A, 1_286_144)["local"] == 2
    f1, p1 = CA.plan(N, S1, W, A, 1_298_432), CA.plan(N, S1, W, A, PIN)
    assert (f1["landing"], f1["local"]) == (104, 8) and (p1["D"], p1["landing"], p1["local"]) == (3, 102, 8)
    n5, n1 = CA.row_need(N, S5, W, A), CA.row_need(N, S1, W, A)
    assert (n5["fp32_rows"], n5["landing_slots"], n5["bytes"]) == (7, 93, 1_224_832)
    assert (n1["fp32_rows"], n1["landing_slots"], n1["bytes"]) == (2, 93, 1_122_432)
    assert PIN - n5["bytes"] == 53_120 and PIN - n1["bytes"] == 155_520
    # (the need is the model's D 3 edge: one 2048 B step below it the plan drops to D 2)
    assert CA.plan(N, S5, W, A, n5["pin_min"])["D"] == 3 and CA.plan(N, S5, W, A, n5["pin_min"] - 2048)["D"] == 2
