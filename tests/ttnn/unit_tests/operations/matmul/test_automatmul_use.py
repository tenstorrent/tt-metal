# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul as a drop-in (USE, DESIGN.md §2.40): trace capture of an unwarmed signature, warmup(), the plan cache on
whole tiles and its LRU bound, the opt-in fallback, ttnn.linear's in0_column_offset / prefetcher_pipes, activations run
after the call, core_grid and a program_config grid smaller than the device refused, the argument-table store's
reserve / release, the hardware guard."""
import math
import time

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
TM = ttnn.TensorMemoryLayout
BT = ttnn.BufferType
K0, N0 = 1024, 1024


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def weight(device, K=K0, N=N0, seed=0):
    torch.manual_seed(seed)
    w_t = torch.randn(K, N) / math.sqrt(K)
    return w_t, amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")


def raw_weight(device, K=K0, N=N0, seed=0, mc=None):
    torch.manual_seed(seed)
    w_t = torch.randn(K, N) / math.sqrt(K)
    t = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.to_torch(t).float().reshape(K, N), t


def act(device, M, K=K0, seed=1, mc=None):
    torch.manual_seed(seed)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
    return a, ttnn.to_torch(a).float()


def planned():
    return amm.stats()["planned"]


# ---------------------------------------------------------------------------------------------- trace capture
@pytest.mark.parametrize("device_params", [{"trace_region_size": 8 << 20}], indirect=True)
def test_use_trace_unwarmed(device):
    """a signature first seen inside a capture raises ValueError naming the warm-up (no fallback, even when asked);
    a second weight of a warmed shape (a plan-cache miss, a program-cache hit) and a warmup()-ed signature capture and
    replay bit-identically to the eager call"""
    w_t, w = weight(device)
    a32, _ = act(device, 32)
    a64, a64_q = act(device, 64)
    amm.linear(a32, w)  # M 32 warmed, M 64 not
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        with pytest.raises(ValueError, match="trace capture.*warm"):
            amm.linear(a64, w)
        with pytest.raises(ValueError, match="trace capture"):
            amm.linear(a64, w, fallback=True)
        assert amm._N.automatmul_capturing(device)
        with pytest.raises(ValueError, match="warmup"):
            amm.warmup(w, [64])
        with pytest.raises(ValueError, match="trace capture"):
            amm.release(device)
    finally:
        ttnn.end_trace_capture(device, tid, cq_id=0)
        ttnn.release_trace(device, tid)
    assert not amm._N.automatmul_capturing(device)

    # a second weight of the warmed shape: planned afresh (host only), its program already cached
    w2_t, w2 = weight(device, seed=5)
    ref2 = ttnn.to_torch(amm.linear(a32, w)).float()  # (keeps M 32 warm on w)
    p0 = planned()
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    y2 = amm.linear(a32, w2)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    assert planned() - p0 == 1
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    got2 = ttnn.to_torch(y2).float()
    ttnn.release_trace(device, tid)
    assert torch.equal(got2, ttnn.to_torch(amm.linear(a32, w2)).float())
    assert not torch.equal(got2, ref2)

    # warmup() then capture: replays the eager result
    r = amm.warmup(w, [64, 96])
    assert [x["M"] for x in r] == [64, 96] and all(x["mode"] for x in r), r
    ref = ttnn.to_torch(amm.linear(a64, w)).float()
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    y = amm.linear(a64, w)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    for _ in range(2):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        assert torch.equal(ttnn.to_torch(y).float(), ref)
    ttnn.release_trace(device, tid)
    assert pcc(ref, a64_q @ w_t) >= 0.998


# ---------------------------------------------------------------------------------------------- plan cache, first call
def test_use_plan_cache_tiles(device):
    """plans are keyed on whole input tiles: M 33..64 share one plan (one planned), M <= 16 and 17..32 of 32-row tiles
    are two classes; every M's result is right; first-call cost recorded (plan / table write / rest)"""
    w_t, w = weight(device, seed=2)
    rows = []
    for M, new in ((33, True), (64, False), (40, False), (16, True), (8, False), (17, True), (32, False)):
        a, a_q = act(device, M)
        s0 = amm.stats(device)
        t0 = time.perf_counter()
        y = amm.linear(a, w)
        ttnn.synchronize_device(device)
        t1 = time.perf_counter()
        amm.linear(a, w)
        ttnn.synchronize_device(device)
        t2 = time.perf_counter()
        s1 = amm.stats(device)
        assert (s1["planned"] - s0["planned"] == 1) == new, (M, s1["planned"] - s0["planned"])
        assert list(y.shape) == [1, 1, M, N0]
        assert pcc(ttnn.to_torch(y).float(), a_q @ w_t) >= 0.998, M
        rows.append(dict(M=M, first_ms=1e3 * (t1 - t0), second_ms=1e3 * (t2 - t1),
                         plan_ms=1e-6 * (s1["plan_ns"] - s0["plan_ns"]),
                         table_ms=1e-6 * (s1["store_write_ns"] - s0["store_write_ns"]),
                         table_writes=s1["store_writes"] - s0["store_writes"], mode=w.last_info["mode"]))
    for r in rows:
        print("FIRSTCALL", r)


def test_use_plan_cache_lru(device):
    """the per-weight plan cache is bounded (least recently used out): with the bound lowered to 2, a third signature
    evicts the oldest, which is planned again on its next call"""
    old = amm._N.automatmul_plan_cache_limit()
    assert old == 256
    try:
        amm._N.automatmul_plan_cache_limit(2)
        w_t, w = weight(device, seed=3)
        acts = {M: act(device, M) for M in (32, 64, 96)}
        for M in (32, 64, 96):
            amm.linear(acts[M][0], w)
        e0, p0 = amm.stats()["evicted"], planned()
        y = amm.linear(acts[96][0], w)  # still cached
        assert planned() == p0
        y = amm.linear(acts[32][0], w)  # evicted by 96: planned again, evicts 64
        assert planned() == p0 + 1 and amm.stats()["evicted"] == e0 + 1
        assert pcc(ttnn.to_torch(y).float(), acts[32][1] @ w_t) >= 0.998
    finally:
        amm._N.automatmul_plan_cache_limit(old)


# ---------------------------------------------------------------------------------------------- fallback
def test_use_fallback(device, monkeypatch):
    """opt-in fallback: a refused call runs ttnn.linear / ttnn.matmul with the caller's arguments, recorded in
    last_info with the refusal; off by default; AMM_FALLBACK=1 turns it on; a prepared strip weight cannot fall back"""
    monkeypatch.delenv("AMM_FALLBACK", raising=False)
    cg = ttnn.CoreGrid(y=4, x=8)
    w_q, t = raw_weight(device, seed=4)
    a, a_q = act(device, 32)
    # core_grid: refused (automatmul plans its own grid), served by ttnn with fallback
    with pytest.raises(ValueError, match="core_grid.*sub_device_id"):
        amm.linear(a, t, core_grid=cg)
    y = amm.linear(a, t, core_grid=cg, fallback=True)
    li = amm.last_info(t)
    assert li["mode"] == "ttnn.linear" and "core_grid" in li["fallback"], li
    assert pcc(ttnn.to_torch(y).float(), a_q @ w_q) >= 0.99
    y = amm.matmul(a, t, core_grid=cg, fallback=True)
    assert amm.last_info(t)["mode"] == "ttnn.matmul"
    assert pcc(ttnn.to_torch(y).float(), a_q @ w_q) >= 0.99
    monkeypatch.setenv("AMM_FALLBACK", "1")
    amm.linear(a, t, core_grid=cg)
    assert amm.last_info(t)["mode"] == "ttnn.linear"
    with pytest.raises(ValueError, match="core_grid"):
        amm.linear(a, t, core_grid=cg, fallback=False)  # the argument wins over the environment
    monkeypatch.delenv("AMM_FALLBACK")
    y = amm.linear(a, t)  # the next call is automatmul's again
    assert amm.last_info(t)["mode"] != "ttnn.linear" and "fallback" not in amm.last_info(t)
    assert pcc(ttnn.to_torch(y).float(), a_q @ w_q) >= 0.998
    t2 = t
    # unknown keyword arguments: TypeError without fallback
    with pytest.raises(TypeError, match="unknown argument"):
        amm.linear(a, t2, not_an_argument=1)
    # a weight in automatmul's own layout cannot be read by ttnn
    _, wp = weight(device)
    with pytest.raises(ValueError, match="fallback"):
        amm.linear(a, wp, core_grid=ttnn.CoreGrid(y=4, x=8), fallback=True)
    # a prepared weight read in place falls back with its ttnn tensor
    wi = amm.prepare_weight(device, t2, math_fidelity="HiFi2")
    amm.linear(a, wi, core_grid=ttnn.CoreGrid(y=4, x=8), fallback=True)
    assert wi.last_info["mode"] == "ttnn.linear"


def test_use_linear_arguments(device):
    """ttnn.linear's in0_column_offset (NAT5: read in place, nothing converted) and prefetcher_pipes (empty:
    accepted) are no TypeError;
    a non-empty prefetcher_pipes without tt-metal's 1D config is refused (as by tt-metal; GCB3 serves it with one)"""
    w_t, w = weight(device, seed=6)
    torch.manual_seed(7)
    wide_t = torch.randn(1, 1, 64, K0 + 128) * 0.5
    wide = ttnn.from_torch(wide_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    wq = ttnn.to_torch(wide).float()
    y = amm.linear(wide, w, in0_column_offset=96)
    assert pcc(ttnn.to_torch(y).float(), wq[..., 96:96 + K0] @ w_t) >= 0.998
    assert w.last_info["io"] == [], w.last_info
    with pytest.raises(ValueError, match="in0_column_offset"):
        amm.linear(wide, w, in0_column_offset=16)  # not tile-aligned
    a, a_q = act(device, 32)
    y = amm.linear(a, w, prefetcher_pipes=[])
    assert pcc(ttnn.to_torch(y).float(), a_q @ w_t) >= 0.998
    with pytest.raises(ValueError, match="prefetcher_pipes"):
        amm.linear(a, w, prefetcher_pipes=[object()])


@pytest.mark.parametrize("name, ref", [("exp", torch.exp), ("mish", lambda x: x * torch.tanh(torch.nn.functional.softplus(x))),
                                       ("square", torch.square)])
def test_use_trailing_activation(device, name, ref):
    """ttnn.linear's other activations (run by ttnn.linear as a trailing ttnn.unary_chain) are fused after the bias
    (NAT12: tt-metal's SFPU op on the final Dst tiles): no op after the call; an unknown name still raises"""
    w_t, w = weight(device, seed=8)
    a, a_q = act(device, 64)
    b = ttnn.from_torch(torch.randn(1, 1, 1, N0) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.linear(a, w, bias=b, activation=name)
    exp = ref(a_q @ w_t + ttnn.to_torch(b).float().reshape(1, 1, 1, N0))
    assert pcc(ttnn.to_torch(y).float(), exp) >= 0.99
    assert not any("unary_chain" in s for s in (w.last_info.get("io") or [])), w.last_info  # NAT12: fused
    y = amm.linear(a, w, activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE) if name == "square" else name)
    with pytest.raises(ValueError, match="not supported"):
        amm.linear(a, w, activation="not_an_activation")


def _pc1d(grid, act=None, untilize_out=False):
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid, in0_block_w=4, out_subblock_h=1, out_subblock_w=1, out_block_h=1,
        out_block_w=1, per_core_M=1, per_core_N=1, fuse_batch=True, fused_activation=act, mcast_in0=True,
        untilize_out=untilize_out)


def test_use_program_config_grid(device):
    """program_config (user decision 2026-12-16): a grid smaller than the device's worker grid is refused (the cores it
    leaves free would be used; fallback=True runs ttnn on it); a whole-grid config is taken with its fused_activation and
    untilize_out, its blocking ignored; a config without a grid (DRAM-sharded) is taken"""
    w_q, t = raw_weight(device, seed=10)
    a, a_q = act(device, 32)
    g = device.compute_with_storage_grid_size()
    silu = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)
    with pytest.raises(ValueError, match="smaller than the device.*sub_device_id"):
        amm.linear(a, t, program_config=_pc1d((8, 4), silu))
    with pytest.raises(ValueError, match="smaller than the device"):
        amm.linear(a, t, program_config=_pc1d((g.x, g.y - 1)))
    y = amm.linear(a, t, program_config=_pc1d((8, 4), silu), fallback=True)
    assert amm.last_info(t)["mode"] == "ttnn.linear" and "smaller" in amm.last_info(t)["fallback"]
    assert pcc(ttnn.to_torch(y).float(), torch.nn.functional.silu(a_q @ w_q)) >= 0.99
    y = amm.linear(a, t, program_config=_pc1d((g.x, g.y), silu))  # whole grid: automatmul's, activation fused
    assert "fallback" not in amm.last_info(t)
    assert pcc(ttnn.to_torch(y).float(), torch.nn.functional.silu(a_q @ w_q)) >= 0.998
    y = amm.linear(a, t, program_config=_pc1d((g.x, g.y), untilize_out=True))
    assert y.layout == ttnn.TILE_LAYOUT  # (NAT13: ttnn.linear ignores untilize_out, as tt-metal's linear; amm.matmul honours it)
    y = amm.matmul(a, t, program_config=_pc1d((g.x, g.y), untilize_out=True))
    assert y.layout == ttnn.ROW_MAJOR_LAYOUT
    assert pcc(ttnn.to_torch(y).float(), a_q @ w_q) >= 0.998
    pcd = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(in0_block_w=4, per_core_M=1, per_core_N=4,
                                                                      fused_activation=None)
    y = amm.linear(a, t, program_config=pcd)
    assert pcc(ttnn.to_torch(y).float(), a_q @ w_q) >= 0.998


# ---------------------------------------------------------------------------------------------- store, hardware
def test_use_store_reserve_release(device):
    """the argument-table store: 16 KB per core on first sight (reserve), stats; release() frees it, later calls rebuild
    their programs with new tables (no cached program keeps a released address) and stay right"""
    w_t, w = weight(device, seed=9)
    assert amm.reserve(device) >= 16 * 1024
    s = amm.stats(device)
    assert s["store_bytes_per_core"] >= 16 * 1024 and s["store_bytes_per_core"] <= 64 * 1024
    a, a_q = act(device, 32)
    y0 = ttnn.to_torch(amm.linear(a, w)).float()
    s = amm.stats(device)
    ep = s["store_release_epoch"]
    freed = amm.release(device)
    assert freed >= 16 * 1024
    s = amm.stats(device)
    assert s["store_release_epoch"] == ep + 1 and s["store_bytes_per_core"] == 0
    w0 = s["store_writes"]
    y1 = ttnn.to_torch(amm.linear(a, w)).float()  # a new store and new tables
    assert amm.stats(device)["store_writes"] > w0 or amm.stats(device)["store_converted"] == 0
    assert torch.equal(y0, y1)
    assert pcc(y1, a_q @ w_t) >= 0.998
    assert amm.release(device) > 0 and amm.release(device) == 0  # nothing left the second time


def test_use_hardware_guard(device):
    """this Blackhole device passes the guard (8 DRAM banks, an 11 x 10 or 12 x 10 grid)"""
    amm._N.automatmul_check_supported(device)
    g = device.compute_with_storage_grid_size()
    assert g.y == 10 and g.x in (11, 12)


# ---------------------------------------------------------------------------------------------- pinned clock (CLK)
def test_use_pinned_clock(device):
    """CLK (DESIGN.md §2.47): amm.set_clock(device, mhz) prices the device's plans at a pinned AICLK. The same signatures
    at 800 and 1350 MHz: every price rises at the lower clock by at most the clock ratio (cycle terms scale, the GDDR
    channel's own time does not; 1 % slack), the pick moves (the 1D configuration at M 128 / 192 on every QB2 die harvest of the
    release suite), the pin is in the plan-cache key (a switch back is a cache hit), None restores the contour's plan,
    and an out-of-range clock is a ValueError. The device's clock itself is not touched."""
    K = N = 5120
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")

    def call(M):
        a, a_q = act(device, M, K)
        y = amm.matmul(a, w)
        info = dict(w.last_info)
        p = pcc(ttnn.to_torch(y).float().reshape(M, N), a_q.reshape(M, K) @ w_t)  # (bf8 weight against fp32)
        ttnn.deallocate(y)
        ttnn.deallocate(a)
        assert p >= 0.99, (M, p, info)
        return info

    def cfg(info):
        return {k: v for k, v in info.items() if k not in ("t_us", "io")}

    for bad in (799, 1351, float("nan")):
        with pytest.raises(ValueError, match="AICLK range"):
            amm.set_clock(device, bad)
    base = {M: call(M) for M in (128, 192)}
    assert amm.clock(device)["source"] == "contour"
    try:
        got, all_pinned = {}, True
        for f in (1350, 800):
            amm.set_clock(device, f)
            c = amm.clock(device)
            assert c["pin_mhz"] == f and c["source"] == "amm.set_clock", c
            # (a device whose process model also saw unpinned dies, e.g. one die of a Galaxy, which opens all 32: the
            # pin only caps the contour, so on a 75 W Galaxy, whose contour sits at the 800 MHz floor, neither pin
            # changes the price; NAT5, Galaxy 290751)
            all_pinned = all_pinned and bool(c.get("model_all_pinned", True))
            got[f] = {M: call(M) for M in (128, 192)}
        n0 = planned()
        amm.set_clock(device, 1350)
        again = {M: call(M) for M in (128, 192)}
        assert planned() == n0, "a switch back to an earlier pin re-planned (the pin is in the plan-cache key)"
        moved = 0
        for M in (128, 192):
            t8, t13 = got[800][M]["t_us"], got[1350][M]["t_us"]
            print(f"PIN M={M}: 1350 MHz {t13:.3f} us {cfg(got[1350][M])} | 800 MHz {t8:.3f} us {cfg(got[800][M])} | "
                  f"contour {base[M]['t_us']:.3f} us")
            assert again[M] == got[1350][M]
            if all_pinned:
                assert 1.0 < t8 / t13 <= 1350 / 800 * 1.01, (M, t8, t13)  # (1 %: DESIGN.md §2.47, a 1D term off a + b / f)
            else:  # the pins cap the contour: 800 can only slow it, by at most the clock ratio
                assert 1.0 <= t8 / t13 <= 1350 / 800 * 1.01, (M, t8, t13)
            moved += cfg(got[800][M]) != cfg(got[1350][M])
        assert moved >= 1 or not all_pinned, "no pick moved between 800 and 1350 MHz"
    finally:
        amm.set_clock(device, None)
    assert amm.clock(device)["source"] == "contour"
    back = {M: call(M) for M in (128, 192)}
    assert back == base, (back, base)


# ------------------------------------------------------------------------------- per-device clock models (CAL)
def _cfg(info):
    return {k: v for k, v in info.items() if k not in ("t_us", "io")}


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_use_mesh_independent_plans(mesh_device):
    """CAL (DESIGN.md §2.57): each MeshDevice has its own clock model. A model that splits its mesh into submeshes plans
    on the first; a second submesh appearing afterwards, pinned to another clock (amm.set_clock) and called, leaves the
    first one's plans as they were: no re-plan (the plan cache is not cleared when a new device appears), the same
    configurations, and its contour id and pin do not move. The submeshes' TDP caps are their own dies'. (Only the
    submeshes run: tt-metal refuses to close a submesh once its parent's command queue has been used.)"""
    K = N = 2048
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    Ms = (32, 128, 512, 2048)

    def call(dev, wt, M):
        a, a_q = act(dev, M, K)
        y = amm.matmul(a, wt)
        assert pcc(ttnn.to_torch(y).float().reshape(M, N), a_q.reshape(M, K) @ w_t) >= 0.99
        ttnn.deallocate(y)
        ttnn.deallocate(a)
        return _cfg(dict(wt.last_info))

    s0, s1 = mesh_device.create_submeshes(ttnn.MeshShape(1, 1))[:2]
    w0 = amm.prepare_weight(s0, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    c0 = amm.clock(s0)
    assert len(c0["tdps_w"]) == 1, c0
    print(f"CAL submesh 0 clock: {c0}")
    base = {M: call(s0, w0, M) for M in Ms}
    n0 = planned()
    try:
        c1 = amm.clock(s1)  # the second device's first sight (a model of its own; the same contour has the same id)
        assert c1["pin_mhz"] is None, c1
        amm.set_clock(s1, 800)  # (before CAL: the process model, so every device's plans moved)
        w1 = amm.prepare_weight(s1, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
        for M in (128, 2048):
            call(s1, w1, M)
        assert amm.clock(s1)["pin_mhz"] == 800
        n1 = planned()
        assert n1 > n0  # (the second submesh planned for itself)
        again = {M: call(s0, w0, M) for M in Ms}
        assert planned() == n1, "submesh 0 re-planned after submesh 1 appeared (the plan cache was cleared)"
        assert again == base, (again, base)
        c2 = amm.clock(s0)
        assert c2["contour_id"] == c0["contour_id"] and c2["pin_mhz"] is None, (c2, c0)
    finally:
        amm.set_clock(s1, None)


def test_use_calibrate_roles(device, monkeypatch, tmp_path):
    """CAL-1 (DESIGN.md §2.57 item 5): amm.calibrate(device, role=...) runs each role-pure probe on the contour probe's
    program factory (DRAM tile / strip reads, NoC L1 reads near / far, a starved FPU, the SFPU epilogue, the activation
    in fp32 / bf8 / bf4, CAL2: the K block 4 / 16 wide) at one core count: a clock between the floor and the cap, the cycles per pair the role implies,
    and nothing written or installed."""
    monkeypatch.setenv("AMM_CACHE_DIR", str(tmp_path))
    c0 = amm.clock(device)
    prec = [("bf8", "LoFi")]
    base = amm.calibrate(device, precisions=prec, cores=[32], write=False, install=False)["points"]["bf8|LoFi"][0]
    out = {}
    for role in ("dram_tile:16384", "dram_strip:16384", "noc_near:16384", "noc_far:8192", "duty:10340", "sfpu_last",
                 "sfpu_all", "in0:fp32", "in0:bf8", "in0:bf4", "blk:4", "blk:16"):
        rec = amm.calibrate(device, precisions=prec, cores=[32], role=role)
        assert rec["role"] == role, rec
        n, f, cyc = rec["points"]["bf8|LoFi"][0]
        out[role] = (f, cyc)
        assert n == 32 and 0.78 <= f <= 1.37, (role, rec["points"])
        if role.startswith("blk"):  # CAL2: the same tile pairs per pass in 16 / 4 K blocks: within the block costs
            assert base[2] * 0.85 <= cyc <= base[2] * 1.3, (role, cyc, base)
        if role.startswith(("dram", "noc", "in0:bf")):  # the extra traffic fits in a block: the compute not stalled
            assert cyc <= base[2] * 1.1, (role, cyc, base)
        if role.startswith("duty"):  # 2 x the block's compute: the FPU busy about half the time
            assert cyc >= base[2] * 1.5, (role, cyc, base)
    print(f"CAL1 roles at 32 cores (f GHz, cycles per pair): base {base[1:]} {out}")
    assert not list(tmp_path.iterdir()), list(tmp_path.iterdir())  # nothing written
    assert amm.clock(device)["contour_id"] == c0["contour_id"]  # nothing installed


def test_use_calibrate(device, monkeypatch, tmp_path):
    """CAL (DESIGN.md §2.57): amm.calibrate(device) measures the contour with the C++ probe (one precision, two core
    counts here), writes the cache record under AMM_CACHE_DIR and installs it for the device (its plans re-derive);
    re-reading the sources with the cache present uses the record (same plans as right after calibrate); without it the
    plans are the ones from before calibrate (nothing else changed)."""
    empty = tmp_path / "empty"
    cache = tmp_path / "cache"
    empty.mkdir()
    monkeypatch.setenv("AMM_CACHE_DIR", str(empty))
    amm._op().automatmul_reload_contour(device)
    K = N = 4096
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    Ms = (128, 1024, 4096)

    def call(M):
        a, a_q = act(device, M, K)
        y = amm.matmul(a, w)
        p = pcc(ttnn.to_torch(y).float().reshape(M, N), a_q.reshape(M, K) @ w_t)
        info = dict(w.last_info)
        ttnn.deallocate(y)
        ttnn.deallocate(a)
        assert p >= 0.99, (M, p, info)
        return _cfg(info)

    try:
        c0 = amm.clock(device)
        base = {M: call(M) for M in Ms}
        g = device.compute_with_storage_grid_size()
        top = 120 if g.x > 11 else 110
        monkeypatch.setenv("AMM_CACHE_DIR", str(cache))
        t0 = time.time()
        rec = amm.calibrate(device, precisions=[("bf8", "HiFi2")], cores=[32, top], verbose=True)
        print(f"CAL calibrate {time.time() - t0:.1f} s: {rec['points']} tdp {rec['tdp_w']} fw {rec['fw']}")
        pts = rec["points"]["bf8|HiFi2"]
        assert [p[0] for p in pts] == [32, top], pts
        for n, f, cyc in pts:
            assert 0.78 <= f <= 1.37, pts  # AICLK in GHz (the firmware's floor and cap, within the probe's +-1.5 %)
            assert 30 <= cyc <= 50, pts  # cycles per bf8 HiFi2 tile pair (42.3 on p03t08, 36.2 on a Galaxy chip)
        assert pts[0][1] >= pts[1][1] - 0.01, pts  # more cores, more power: never a higher clock
        if rec.get("key"):
            assert (cache / f"contour_{rec['key']}.json").exists(), rec.get("path")
        c1 = amm.clock(device)
        assert c1["contour_id"] != c0["contour_id"] and "calibrated" in c1["contour"], c1
        after = {M: call(M) for M in Ms}
        if rec.get("key"):  # the cache used: the record's contour, the same plans
            amm._op().automatmul_reload_contour(device)
            c2 = amm.clock(device)
            assert "cache record" in c2["contour"] and c2["measured"], c2
            assert {M: call(M) for M in Ms} == after
        monkeypatch.setenv("AMM_CACHE_DIR", str(empty))  # no cache: the plans from before
        amm._op().automatmul_reload_contour(device)
        assert amm.clock(device)["contour"] == c0["contour"]
        assert {M: call(M) for M in Ms} == base
        print(f"CAL plans before {base} after calibrate {after}")
    finally:
        monkeypatch.setenv("AMM_CACHE_DIR", str(empty))
        amm._op().automatmul_reload_contour(device)


# ---------------------------------------------------------------------------------------------- cache key (CALFIX)
def test_use_contour_cache_path_long_key(tmp_path, monkeypatch):
    """CALFIX: a Galaxy 8 x 4 mesh's contour cache key joins 32 chip ids (543 characters); as a file name it exceeded
    the 255-byte limit and std::filesystem::exists threw ENAMETOOLONG in new_device on every 8 x 4 mesh call. A long key
    names the file by die count + hash: <= 255 bytes, distinct per mesh, and the path can be looked up. No device."""
    import os

    monkeypatch.setenv("AMM_CACHE_DIR", str(tmp_path))
    op = amm._op()
    ids32 = [0x2E6FF5B76FC85B9F + 977 * i for i in range(32)]
    p32 = op.automatmul_contour_cache_path(ids32)
    name = os.path.basename(p32)
    assert len(name.encode()) <= 255, name
    assert name.startswith("contour_mesh32_") and name.endswith(".json"), name
    assert not os.path.exists(p32)  # the lookup new_device does (no ENAMETOOLONG)
    assert op.automatmul_contour_cache_path(ids32[::-1]) != p32  # another order (another mesh): another file
    p4 = op.automatmul_contour_cache_path(ids32[:4])  # a QB2's 4 ids keep the readable name
    assert os.path.basename(p4) == "contour_" + "+".join(f"{c:016x}" for c in ids32[:4]) + ".json", p4
