# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul's 1D activation-multicast mode (C++ device/mode1d, priced by device/model/cost1d.cpp): forced plan "1D"
on the shapes where tt-metal's 1D config won (L1-interleaved input, M = 64-256), DRAM and L1 I/O, both in0 senders and
sender placements, fused activations, odd N / M, the plain-ttnn-weight layouts, program reuse, and the planner switch
AMM_1D."""
import math
import os

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
PCC = {"bf16": 0.999, "bf8": 0.998, "bf4": 0.99}
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def torch_act(y, act):
    if act is None:
        return y
    return {"relu": torch.relu, "silu": torch.nn.functional.silu, "gelu": torch.nn.functional.gelu}[act](y)


def run(device, M, K, N, wdt, fid, io="dram", act=None, plan="1D", calls=1, w=None, w_t=None):
    torch.manual_seed(0)
    if w is None:
        w_t = torch.randn(K, N) / math.sqrt(K)
        w = amm.prepare_weight(device, w_t, dtype=DTYPES[wdt], math_fidelity=fid)
    in_mc = L1 if io in ("l1", "l1in") else DRAM
    out_mc = L1 if io == "l1" else DRAM
    for i in range(calls):
        a_t = torch.randn(1, 1, M, K) * 0.5
        a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc)
        y = amm.matmul(a, w, plan=plan, activation=act, memory_config=out_mc)
        assert list(y.shape) == [1, 1, M, N]
        info = w.last_info or {}
        if plan == "1D":
            assert info.get("mode") == "1D", info
        got = ttnn.to_torch(y).float()
        ref = torch_act(a_t.float() @ w_t.float(), act)
        p = pcc(got, ref)
        assert p >= PCC[wdt], f"call {i}: PCC {p:.5f} < {PCC[wdt]} ({info})"
        ttnn.deallocate(y)
        ttnn.deallocate(a)
    return w


# (name, K, N, wdt, fid, M): the 11 L1-input points where tt-metal's 1D config beat automatmul (13 Nov CSV)
LOSERS = [
    ("gdn_inproj_bf16", 2560, 4160, "bf16", "HiFi2", 256),
    ("gdn_inproj_bf8", 2560, 4160, "bf8", "HiFi2", 128),
    ("lm_head", 2560, 8192, "bf8", "HiFi2", 256),
    ("lmh_odd", 4096, 8000, "bf8", "LoFi", 256),
    ("ff2_70b_tp8", 3584, 8192, "bf8", "LoFi", 256),
    ("ple_key", 2560, 2560, "bf16", "HiFi4", 128),
    ("k512", 512, 4096, "bf8", "HiFi2", 128),
    ("qsa_qg", 2560, 3072, "bf8", "HiFi2", 64),
    ("sq4k", 4096, 4096, "bf8", "LoFi", 128),
    ("qsa_merged", 2560, 2048, "bf8", "HiFi2", 128),
    ("gdn_out", 1024, 2560, "bf8", "HiFi2", 128),
]



def dram_sharded(device, w_t, dtype=ttnn.bfloat8_b):
    """tt-metal's DRAM-sharded weight [1, 1, K, N] (WIDTH_SHARDED over the 8 banks, N = 8 equal shards), as models build
    it for ttnn.linear; automatmul reads it in place"""
    K, N = w_t.shape
    assert N % 256 == 0, N
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                           ttnn.ShardSpec(grid, (K, N // 8), ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.from_torch(w_t.reshape(1, 1, K, N), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)

@pytest.mark.parametrize("name, K, N, wdt, fid, M", LOSERS, ids=[c[0] for c in LOSERS])
@pytest.mark.parametrize("io", ["dram", "l1"])
def test_1d_losers(device, name, K, N, wdt, fid, M, io):
    run(device, M, K, N, wdt, fid, io)


@pytest.mark.parametrize("in0", ["tt", "amm"])
@pytest.mark.parametrize("corner", ["0", "1"])
@pytest.mark.parametrize("io", ["dram", "l1"])
def test_1d_senders(device, monkeypatch, in0, corner, io):
    """Both in0 senders at both placements (tt-metal's NW corner and NoC1's start corner)."""
    monkeypatch.setenv("AMM_1D_IN0", in0)
    monkeypatch.setenv("AMM_1D_CORNER", corner)
    monkeypatch.setenv("AMM_1D_PLACE", "blind")  # tt-metal's NW-corner layout is a row-major placement
    w = run(device, 256, 2560, 4160, "bf8", "HiFi2", io)
    # Under the fabric bit (AMM_DEBUG FABRIC_BIT=1) with a DRAM activation the planner also offers the amm sender's
    # dedicated-core variant (DESIGN.md: il_q27_inproj_m128, Cfg::ded; cost1d.cpp ded_ok is built only from an in0=amm
    # candidate), reported as in0 "ded" and picked by price: AMM_1D_IN0=amm is honoured either way (REL3 2026-12-19).
    fab = "FABRIC_BIT=1" in os.environ.get("AMM_DEBUG", "").replace(" ", "").split(",")
    ok_in0 = (in0, "ded") if (in0 == "amm" and io == "dram" and fab) else (in0,)
    assert w.last_info["in0"] in ok_in0 and w.last_info["corner"] == (corner == "1")


@pytest.mark.parametrize("place", ["blind", "near", "rows"])
@pytest.mark.parametrize("K, N, M", [(2560, 4160, 256), (2560, 1000, 128), (4096, 8000, 64), (4096, 4096, 128),
                                     (8192, 2048, 64)])
def test_1d_placement(device, monkeypatch, place, K, N, M):
    """N slices row-major (tt-metal's order), each next to its DRAM bank, or each bank's slices in its endpoint row
    (non-rectangular core set; any core may hold any slice)."""
    monkeypatch.setenv("AMM_1D_PLACE", place)
    w = run(device, M, K, N, "bf8", "HiFi2", "l1")
    assert w.last_info["place"] == place


@pytest.mark.parametrize("ibw, sub", [(4, "1x2"), (10, "2x2"), (2, "4x1"), (16, "1x1")])
def test_1d_blocks(device, monkeypatch, ibw, sub):
    """K blocks (1, 2 and many slots' worth) and tall / wide / single-tile output subblocks."""
    monkeypatch.setenv("AMM_1D_IBW", str(ibw))
    monkeypatch.setenv("AMM_1D_SUB", sub)
    w = run(device, 128, 2560, 4160, "bf16", "HiFi2", "l1")
    assert w.last_info["ibw"] == ibw and "x".join(map(str, w.last_info["sub"])) == sub


@pytest.mark.parametrize("K, N", [(2560, 1000), (2560, 2880), (1024, 520), (4096, 8000), (2048, 96)])
@pytest.mark.parametrize("M", [64, 100, 512])
def test_1d_odd_shapes(device, K, N, M):
    """N not a multiple of 32 / of the core count (padded last core), M not a multiple of 32, M at the top of the
    range."""
    run(device, M, K, N, "bf8", "LoFi", "dram")


@pytest.mark.parametrize("act", ["relu", "silu", "gelu"])
@pytest.mark.parametrize("io", ["dram", "l1"])
def test_1d_activation(device, act, io):
    run(device, 128, 2560, 4160, "bf8", "HiFi2", io, act=act)


@pytest.mark.parametrize("wdt, fid", [("bf16", "HiFi4"), ("bf8", "HiFi4"), ("bf4", "LoFi"), ("bf16", "LoFi")])
def test_1d_precisions(device, wdt, fid):
    run(device, 128, 2560, 3072, wdt, fid, "l1")


def test_1d_program_reuse(device):
    """Second call with new tensors: the cached program's addresses are patched."""
    run(device, 128, 2560, 4160, "bf8", "HiFi2", "l1", calls=3)


@pytest.mark.parametrize("layout", ["dram_sharded", "interleaved"])
def test_1d_ttnn_weights(device, layout):
    """In-place DRAM-sharded and DRAM-interleaved (column-permuted output) weights."""
    torch.manual_seed(0)
    K, N, M = 2560, 4096, 128
    w_t = torch.randn(K, N) / math.sqrt(K)
    if layout == "dram_sharded":
        w = amm.prepare_weight(device, dram_sharded(device, w_t), math_fidelity="HiFi2")
    else:
        t = ttnn.from_torch(w_t.reshape(1, 1, K, N), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                            memory_config=DRAM)
        w = amm.prepare_weight(device, t, math_fidelity="HiFi2")
        assert w.out_perm
    run(device, M, K, N, "bf8", "HiFi2", "l1", w=w, w_t=w_t)
    # the in-place interleaved weight is read tile by tile in natural column order (tt-metal's read), no permutation
    assert w.last_info["w_read"] == ("interleaved" if layout == "interleaved" else "strips")


def test_1d_planner_switch(device, monkeypatch):
    """1D can be forced for M = 33-512 and never above, both with AMM_1D=1 and by default (on since 2026-11-18);
    AMM_1D=0 leaves it out of the planner. (Whether 1D appears among the auto planner's candidates depends on the die:
    losing candidates are pruned by the bound, and on some dies, e.g. qb2-120-p11t03, 1D never wins at this shape.)"""
    torch.manual_seed(0)
    w = amm.prepare_weight(device, torch.randn(2560, 4160) / 50, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    for on in ("1", None):
        if on is None:
            monkeypatch.delenv("AMM_1D", raising=False)
        else:
            monkeypatch.setenv("AMM_1D", on)
        p, cands = w.plan(1024, io="l1")
        assert all(c.mode != "1D" for c in cands)
        with pytest.raises(ValueError):
            w.plan(1024, force="1D")
        p1, _ = w.plan(256, force="1D", io="l1")
        assert p1.mode == "1D" and p1.t_us > 0
    monkeypatch.setenv("AMM_1D", "0")
    for M in (64, 128, 256, 512):
        p, cands = w.plan(M, io="l1")
        assert all(c.mode != "1D" for c in cands)


@pytest.mark.parametrize("M", [64, 128, 256, 512])
def test_1d_planner_pick_runs(device, monkeypatch, M):
    """Whatever the planner picks with 1D on (L1 I/O) runs and is correct."""
    monkeypatch.setenv("AMM_1D", "1")
    run(device, M, 2560, 4160, "bf16", "HiFi2", "l1", plan=None)
