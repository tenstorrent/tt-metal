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
