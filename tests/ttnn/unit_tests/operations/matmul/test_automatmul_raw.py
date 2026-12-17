# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul with plain ttnn weights (no prepare_weight): tt-metal's DRAM-sharded weight and DRAM-interleaved weights
read in place (ceil(N / 32) % 8 == 0: the interleaved banks hold a DRAM-sharded layout up to a column permutation,
undone by the output writers), in every execution mode; ceil(N / 32) % 8 != 0 is refused with a pointer to
prepare_weight, which converts it."""
import math

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
PCC = {"bf16": 0.999, "bf8": 0.998, "bf4": 0.99}
TM = ttnn.TensorMemoryLayout
RM = ttnn.ShardOrientation.ROW_MAJOR


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def raw_weight(device, w_t, wdt, kind):
    """kind: "interleaved" ([1, 1, K, N] DRAM interleaved), "interleaved_2d" ([K, N]), "sharded" (tt-metal's
    DRAM-sharded weight: WIDTH_SHARDED over the 8 banks, N padded to 8 equal shards)."""
    K, N = w_t.shape
    if kind == "interleaved":
        return ttnn.from_torch(w_t.reshape(1, 1, K, N), dtype=DTYPES[wdt], layout=ttnn.TILE_LAYOUT, device=device,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if kind == "interleaved_2d":
        return ttnn.from_torch(w_t, dtype=DTYPES[wdt], layout=ttnn.TILE_LAYOUT, device=device,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)
    Wb = -(-(-(-N // 32)) // 8)
    Wp = torch.zeros(1, 1, K, 8 * Wb * 32)
    Wp[0, 0, :, :N] = w_t
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    mc = ttnn.MemoryConfig(TM.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(grid, (K, Wb * 32), RM))
    return ttnn.from_torch(Wp, dtype=DTYPES[wdt], layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


def width_mc(device, C, M, K, th):
    crs = ttnn.num_cores_to_corerangeset(C, device.compute_with_storage_grid_size(), True)
    Mt = -(-M // th)
    return ttnn.MemoryConfig(TM.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs, (Mt * th, -(-K // (32 * C)) * 32), RM))


def run(device, M, K, N, kind="interleaved", wdt="bf8", fid=None, in_mc=ttnn.DRAM_MEMORY_CONFIG, out_mc=None, th=32,
        plan=None, act=None, mode=None, w=None, w_t=None, calls=1, ckc=None, pcc_min=None):
    if w is None:
        torch.manual_seed(0)
        w_t = torch.randn(K, N) / math.sqrt(K)
        w = raw_weight(device, w_t, wdt, kind)
    for i in range(calls):
        torch.manual_seed(1 + i)
        a_t = torch.randn(1, 1, M, K) * 0.5
        a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc,
                            tile=ttnn.Tile((th, 32)))
        kw = {} if ckc is None else {"compute_kernel_config": ckc}
        y = amm.matmul(a, w, memory_config=out_mc, plan=plan, activation=act, math_fidelity=fid, **kw)
        n_out = y.shape[-1]
        got = ttnn.to_torch(y).float()[..., :N]
        ref = a_t.float() @ w_t.float()
        if act == "silu":
            ref = F.silu(ref)
        elif act == "relu":
            ref = torch.relu(ref)
        p = pcc(got, ref)
        info = last_info(w, ckc is None or bool(getattr(ckc, "fp32_dest_acc_en", True)))
        if mode is not None:
            assert info.get("mode") == mode, f"ran {info.get('mode')}, expected {mode}"
        lim = PCC[wdt] if pcc_min is None else pcc_min
        assert p >= lim, f"call {i}: PCC {p:.5f} < {lim} ({info.get('mode')}, N out {n_out})"
        pad = ttnn.to_torch(y).float()[..., N:]
        if kind == "sharded" and pad.numel():  # tt-metal's padded columns come out as zeros
            assert float(pad.abs().max()) == 0.0
        ttnn.deallocate(y)
        ttnn.deallocate(a)
    return w


def _is_entry_of(k, t):
    """NWT R3: _RAW's key carries the tensor's spec, not its address: k is t's entry for k's fidelity / transpose_b"""
    return k == amm._raw_key(t, k[7], k[8])


def last_info(t, dst_fp32=True):
    """last_info of a prepared weight, or of the cached wrapper of a raw weight (dst_fp32 False: its bf16-Dst copy)"""
    if not isinstance(t, amm.AutoMatmulWeight):
        ent = [w for k, w in amm._RAW.items() if _is_entry_of(k, t)]
        if not ent:
            return {}
        t = ent[-1]
    if not dst_fp32:
        t = next((c for k, c in t.__dict__.get("_dst_copies", {}).items() if not k[0]), t)  # (dst_fp32, act_exact) copies
    return dict(t.last_info or {})


# ---------------------------------------------------------------- DRAM-interleaved, in place
@pytest.mark.parametrize("K, N", [(2560, 4096), (2048, 2048), (1024, 256), (4096, 1024), (2560, 9216), (2560, 1000)])
@pytest.mark.parametrize("M", [1, 32, 128, 512])
@pytest.mark.parametrize("io", ["dram", "l1"])
def test_raw_interleaved(device, K, N, M, io):
    mc = ttnn.DRAM_MEMORY_CONFIG if io == "dram" else ttnn.L1_MEMORY_CONFIG
    run(device, M, K, N, in_mc=mc, out_mc=mc)


# every execution mode on an in-place interleaved weight (the output permutation lives in each mode's writers)
MODES = {
    "bands_dst": (1, 2560, 4096, None, 32, "BANDS"),
    "bands_tiny8": (8, 2560, 4096, None, 8, "BANDS"),
    "bands_spill": (64, 2560, 4096, "P1c1k1", 32, "BANDS"),
    "bands_p3": (320, 2560, 2048, 3, 32, "BANDS"),
    "bands_cs": (128, 2560, 4096, "P1c2k1", 32, "BANDS"),
    "bands_ks": (8, 8192, 2048, "P1c1k2", 32, "BANDS"),
    "2d": (256, 2560, 4096, "2D", 32, "2D"),
    "2d_large": (2048, 4096, 4096, "2D", 32, "2D"),
    "rows": (4096, 2560, 256, "ROWS", 32, "ROWS"),
    # N15: 1D on an interleaved weight read tile by tile, DRAM output through the NoC1 writer (no output permutation:
    # PF-8, PCC 0.03 before N14's fix)
    "1d": (512, 2560, 9216, "1D", 32, "1D"),
}


@pytest.mark.parametrize("act", [None, "silu"])
@pytest.mark.parametrize("case", list(MODES))
def test_raw_interleaved_modes(device, case, act):
    M, K, N, plan, th, mode = MODES[case]
    run(device, M, K, N, th=th, plan=plan, act=act, mode=mode)


@pytest.mark.parametrize("case", list(MODES) + ["gather", "gather_ks"])
def test_raw_bf16_dst(device, case):
    """ISR-7: a caller's compute_kernel_config with fp32_dest_acc_en=False (tt-metal's model configs) runs every mode
    with a bf16 Dst and bf16 partials (K split, spill, 2D / 1D packer L1 accumulation): the caller's accuracy choice,
    checked against the fp32 reference at the bf16-accumulation level"""
    ckc = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                 math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True)
    K = 2560
    if case == "gather":
        run(device, 32, K, 2048, in_mc=width_mc(device, 8, 32, K, 32), mode="L1S_GATHER", ckc=ckc, pcc_min=0.995)
    elif case == "gather_ks":
        run(device, 1, K, 256, in_mc=width_mc(device, 8, 1, K, 16), th=16, plan="gather:ks=2", mode="L1S_GATHER",
            ckc=ckc, pcc_min=0.995)
    else:
        M, K, N, plan, th, mode = MODES[case]
        run(device, M, K, N, th=th, plan=plan, mode=mode, ckc=ckc, pcc_min=0.995)


@pytest.mark.parametrize("case", ["gather", "gather_tiny", "gather_ks", "gather_interleaved", "fallback_2d"])
@pytest.mark.parametrize("out", ["dram", "l1_width"])
def test_raw_interleaved_l1s(device, case, out):
    """sharded L1 inputs and sharded outputs (l1s_astream.cpp writes the permuted columns into the output shards)"""
    out_mc = ttnn.DRAM_MEMORY_CONFIG if out == "dram" else ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
    K, N = 2560, 2048
    if case == "gather":
        run(device, 32, K, N, in_mc=width_mc(device, 8, 32, K, 32), out_mc=out_mc, mode="L1S_GATHER")
    elif case == "gather_tiny":
        run(device, 8, K, N, in_mc=width_mc(device, 10, 8, K, 8), out_mc=out_mc, th=8, mode="L1S_GATHER")
    elif case == "gather_ks":
        run(device, 1, K, 256, in_mc=width_mc(device, 8, 1, K, 16), out_mc=out_mc, th=16, plan="gather:ks=2",
            mode="L1S_GATHER")
    elif case == "gather_interleaved":  # the gather program on an L1-interleaved input (pull-relay removed 2026-11-18)
        if out == "l1_width":
            pytest.skip("L1-interleaved input with an interleaved output only")
        run(device, 1, K, N, in_mc=ttnn.L1_MEMORY_CONFIG, out_mc=ttnn.L1_MEMORY_CONFIG, plan="gather",
            mode="L1S_GATHER")
    else:
        run(device, 512, K, N, in_mc=width_mc(device, 8, 512, K, 32), out_mc=out_mc)


@pytest.mark.parametrize("M, plan", [(32, None), (256, "2D"), (4096, "ROWS")])
def test_raw_interleaved_column_map(device, M, plan):
    """Exact: a one-hot activation row r selects K row k_r, so output row r must equal W[k_r, :] bit for bit (bf16
    weight, HiFi4). Any error in the bank arithmetic or the column permutation moves values between columns."""
    K, N = (1024, 256) if plan == "ROWS" else (2560, 2048)  # ROWS: the bf16 weight must fit L1 next to the activation
    torch.manual_seed(0)
    w_t = torch.randn(K, N).bfloat16().float()
    t = raw_weight(device, w_t, "bf16", "interleaved")
    ks = torch.randint(0, K, (M,))
    a_t = torch.zeros(1, 1, M, K)
    a_t[0, 0, torch.arange(M), ks] = 1.0
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.matmul(a, t, plan=plan, math_fidelity="HiFi4")
    got = ttnn.to_torch(y).float()[0, 0]
    exp = w_t[ks]
    bad = (got != exp).nonzero()
    assert bad.numel() == 0, f"{bad.shape[0]} mismatches, first at (row, col) {bad[0].tolist()}"


@pytest.mark.parametrize("wdt, fid", [("bf16", "HiFi4"), ("bf4", "LoFi"), ("bf8", "LoFi")])
@pytest.mark.parametrize("M", [1, 1024])
def test_raw_interleaved_dtypes(device, M, wdt, fid):
    run(device, M, 2560, 4096, wdt=wdt, fid=fid)


def test_raw_interleaved_2d_tensor(device):
    """a [K, N] weight tensor (no leading dims)"""
    run(device, 32, 2560, 2048, kind="interleaved_2d")
    run(device, 512, 2560, 2048, kind="interleaved_2d")


# ---------------------------------------------------------------- tt-metal's DRAM-sharded weight
@pytest.mark.parametrize("N", [4096, 4160])
@pytest.mark.parametrize("M", [1, 32, 128, 1024])
@pytest.mark.parametrize("act", [None, "relu"])
def test_raw_dram_sharded(device, N, M, act):
    run(device, M, 2560, N, kind="sharded", act=act)


def test_raw_dram_sharded_l1s(device):
    run(device, 32, 2560, 4160, kind="sharded", in_mc=width_mc(device, 8, 32, 2560, 32),
        out_mc=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)


@pytest.mark.parametrize("N, sw", [(3584, 480), (1056, 160)])
@pytest.mark.parametrize("M", [32, 1024])
def test_raw_dram_sharded_uneven(device, N, sw, M):
    """a DRAM-sharded weight whose last shard is narrower than the shard width (tt-metal accepts it: N 3584 in shards of
    480 = Llama-70B's ff1 on Galaxy, 7 full shards and one of 224; N 1056 in shards of 160: 6 full, one of 96, one
    empty bank) is read in place (ISR item 3): tt-metal keeps every shard [Kt, Wb] tiles with holes past N"""
    K = 2048
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    mc = ttnn.MemoryConfig(TM.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(grid, (K, sw), RM))
    try:
        w = ttnn.from_torch(w_t.reshape(1, 1, K, N), dtype=DTYPES["bf8"], layout=ttnn.TILE_LAYOUT, device=device,
                            memory_config=mc)
    except RuntimeError as e:  # a layout this tt-metal does not build: nothing for automatmul to accept
        pytest.skip(f"tt-metal refuses the weight: {str(e)[:120]}")
    run(device, M, K, N, w=w, w_t=w_t)
    if M == 32:  # the decode layout: width-sharded L1 input and output (L1S gather)
        run(device, M, K, N, w=w, w_t=w_t, in_mc=width_mc(device, 8, M, K, 32),
            out_mc=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)


# ---------------------------------------------------------------- N % 256 != 0, caching, fidelity
@pytest.mark.parametrize("N", [4160, 352, 1056])
def test_raw_interleaved_unaligned_n(device, N):
    """an interleaved weight whose N tiles are not a multiple of 8 (N = 4160: 130 tiles, 352: 11, 1056: 33): NAT round 2
    reads it in place tile by tile (1D / 2D, as tt-metal); prepare_weight still converts it once (a strip-layout copy,
    BANDS-capable). (N = 1000 is 32 tiles: read in place through strips, test_raw_interleaved.)"""
    K, M = 2560, 32
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    t = raw_weight(device, w_t, "bf8", "interleaved")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y0 = amm.matmul(a, t)
    assert pcc(ttnn.to_torch(y0).float(), a_t @ w_t) >= PCC["bf8"]
    assert amm._raw_weight(t, None).layout.il
    w = amm.prepare_weight(device, t, math_fidelity="HiFi2")
    assert w.layout_kind == "strips" and w.wdtype == ttnn.bfloat8_b
    ttnn.deallocate(t)  # the converted copy is independent of the original
    for M_ in (32, 512):
        a_t = torch.randn(1, 1, M_, K) * 0.5
        a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        y = amm.matmul(a, w, activation="silu")
        p = pcc(ttnn.to_torch(y).float(), F.silu(a_t @ w_t))
        assert p >= PCC["bf8"], p


def test_raw_prepare_in_place(device):
    """prepare_weight on an aligned interleaved device tensor wraps it in place (no copy)"""
    K, N = 2560, 2048
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    t = raw_weight(device, w_t, "bf8", "interleaved")
    w = amm.prepare_weight(device, t, math_fidelity="HiFi2")
    assert w.layout_kind == "interleaved" and w.W is t and w.out_perm == N // 32 // 8
    run(device, 128, K, N, w=w, w_t=w_t)


def test_raw_cache(device):
    """one wrapper per (spec, fidelity); it does not keep the tensor alive between calls"""
    K, N = 2560, 2048
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    t = raw_weight(device, w_t, "bf8", "interleaved")
    # An earlier test's tensor of the same spec has the same cache entries (same key): reused here, which is the
    # documented behaviour but not what this test counts. Drop them so the test does not depend on the file's order.
    for k in [k for k in amm._RAW if _is_entry_of(k, t)]:
        del amm._RAW[k]
    n0 = len(amm._RAW)
    run(device, 32, K, N, w=t, w_t=w_t, calls=2)
    run(device, 32, K, N, w=t, w_t=w_t)
    assert len(amm._RAW) == n0 + 1
    ent = [w for k, w in amm._RAW.items() if _is_entry_of(k, t)][-1]
    assert ent.W is None and ent.fidelity == "HiFi2"  # ttnn.linear's default for a bf16 activation
    run(device, 32, K, N, w=t, w_t=w_t, fid="LoFi")
    assert len(amm._RAW) == n0 + 2


@pytest.mark.parametrize("mc", ["dram", "l1"])
def test_raw_cache_runtime_operand(device, mc):
    """NWT R3: a runtime second operand re-allocated every call at another address (attention, GDN state, MoE combine)
    is wrapped and planned once per spec: the second tensor of the same spec reuses the first one's entry and plans
    (no new plan: automatmul_matmul_stats' planned count does not move), and both results are right."""
    K, N, M = 1024, 1024, 32
    memc = ttnn.DRAM_MEMORY_CONFIG if mc == "dram" else ttnn.L1_MEMORY_CONFIG
    torch.manual_seed(0)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    keep = ttnn.from_torch(torch.zeros(64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                           memory_config=memc)  # moves the second tensor to another address
    w1_t = torch.randn(K, N) / math.sqrt(K)
    t1 = ttnn.from_torch(w1_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memc)
    y1 = amm.matmul(a, t1, math_fidelity="HiFi2")
    p1 = pcc(ttnn.to_torch(y1).float(), ttnn.to_torch(a).float() @ ttnn.to_torch(t1).float())
    n_raw = len(amm._RAW)
    stats0 = dict(amm._op().automatmul_matmul_stats()) if hasattr(amm._op(), "automatmul_matmul_stats") else None
    w2_t = torch.randn(K, N) / math.sqrt(K)
    t2 = ttnn.from_torch(w2_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memc)
    assert t2.buffer_address() != t1.buffer_address()
    y2 = amm.matmul(a, t2, math_fidelity="HiFi2")
    p2 = pcc(ttnn.to_torch(y2).float(), ttnn.to_torch(a).float() @ ttnn.to_torch(t2).float())
    assert len(amm._RAW) == n_raw, "a same-spec operand at a new address made a new wrapper entry"
    if stats0 is not None:
        stats1 = dict(amm._op().automatmul_matmul_stats())
        assert stats1.get("planned") == stats0.get("planned"), (stats0, stats1)
    assert p1 >= 0.998 and p2 >= 0.998, (p1, p2)
    for x in (y1, y2, t1, t2, keep, a):
        ttnn.deallocate(x)


def _weight(device, w_t, dtype, mc, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(w_t, dtype=dtype, layout=layout, device=device, memory_config=mc)


def _l1_ws(row, k, n):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, row), ttnn.CoreCoord(7, row))})
    return ttnn.MemoryConfig(TM.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(grid, (k, n // 8), RM))


# (A, B): each (K, N, dtype, memory config); A and B take the same bytes in every bank, so B, allocated right after A
# is freed, lands at A's address (first fit: no hole below A held A's size when A was allocated, and the call on A frees
# only what it allocated after A)
DR = ttnn.DRAM_MEMORY_CONFIG
REUSE = {
    "shape": ((2048, 2048, ttnn.bfloat8_b, DR), (4096, 1024, ttnn.bfloat8_b, DR)),  # 4096 tiles each
    "dtype": ((2048, 2048, ttnn.bfloat16, DR), (2048, 1024, ttnn.float32, DR)),  # 1 MiB per bank each
    "l1_grid": ((1024, 1024, ttnn.bfloat8_b, _l1_ws(0, 1024, 1024)), (1024, 1024, ttnn.bfloat8_b, _l1_ws(1, 1024, 1024))),
}
PCC_OF = {ttnn.bfloat8_b: 0.998, ttnn.bfloat16: 0.999, ttnn.float32: 0.999}


@pytest.mark.parametrize("case", list(REUSE))
def test_raw_cache_address_reuse(device, case):
    """A freed raw weight's address reused by a weight of another shape, dtype or L1 shard grid (same shard shape). The
    wrapper cache key (_RAW, _raw_key) and the program cache key (native_launch_hash, which carries the weight tensor's
    spec) both differ, so B is wrapped, planned and built for itself. Its results are right: a stale entry would read
    B as A. The reuse is asserted, not assumed."""
    M = 32
    torch.manual_seed(0)
    (ka, na, da, ma), (kb, nb, db, mb) = REUSE[case]
    wa_t = torch.randn(ka, na) / math.sqrt(ka)
    ta = _weight(device, wa_t, da, ma)
    addr = ta.buffer_address()
    key_a = amm._raw_key(ta, "HiFi2")
    a = ttnn.from_torch(torch.randn(1, 1, M, ka) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ya = amm.matmul(a, ta, math_fidelity="HiFi2")
    ttnn.deallocate(ya)
    ttnn.deallocate(a)
    n_prog = device.num_program_cache_entries()
    ttnn.deallocate(ta)
    wb_t = torch.randn(kb, nb) / math.sqrt(kb)
    tb = _weight(device, wb_t, db, mb)
    assert tb.buffer_address() == addr, f"B at {tb.buffer_address():#x}, not A's {addr:#x}: the test's reuse failed"
    assert amm._raw_key(tb, "HiFi2") != key_a  # the wrapper key tells the two specs apart
    a_t = torch.randn(1, 1, M, kb) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    yb = amm.matmul(a, tb, math_fidelity="HiFi2")
    p = pcc(ttnn.to_torch(yb).float()[..., :nb], a_t.float() @ wb_t.float())
    assert p >= PCC_OF[db], f"B read through A's entry? PCC {p:.5f}"
    # the program cache key tells them apart too: B's call built its own program (for l1_grid every other input of
    # the call is the same as A's, so only the weight spec in native_launch_hash can make the entry new)
    assert device.num_program_cache_entries() > n_prog


def test_raw_cache_row_major_reuse(device):
    """A TILE bf16 weight freed and a ROW_MAJOR bf16 weight of the same shape (the same bytes per bank) allocated at its
    address: still refused (the refusal checks run on a cache miss; the layout is part of the key)."""
    K, N, M = 2048, 1024, 32
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    t = _weight(device, w_t, ttnn.bfloat16, DR)
    addr = t.buffer_address()
    key_t = amm._raw_key(t, "HiFi2")
    run(device, M, K, N, w=t, w_t=w_t, wdt="bf16", fid="HiFi2")
    ttnn.deallocate(t)
    r = _weight(device, w_t, ttnn.bfloat16, DR, layout=ttnn.ROW_MAJOR_LAYOUT)
    assert r.buffer_address() == addr, f"R at {r.buffer_address():#x}, not {addr:#x}: the test's reuse failed"
    assert amm._raw_key(r, "HiFi2") != key_t
    a = ttnn.from_torch(torch.randn(1, 1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(ValueError, match="TILE layout"):
        amm.matmul(a, r, math_fidelity="HiFi2")


def test_raw_errors(device):
    K = 2560
    a = ttnn.from_torch(torch.randn(1, 1, 32, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    t_l1 = ttnn.from_torch(torch.randn(K, 256), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                           memory_config=ttnn.L1_MEMORY_CONFIG)
    # NAT-4: matmul reads an L1 weight in place tile by tile (as tt-metal's 1D / 2D read it); prepare_weight still
    # converts it once into DRAM strips (an explicit re-layout)
    y = amm.matmul(a, t_l1, math_fidelity="HiFi2")
    assert list(y.shape) == [1, 1, 32, 256]
    w_l1 = amm.prepare_weight(device, t_l1)
    assert w_l1.K == K and w_l1.N == 256 and w_l1.layout_kind == "strips"
    w = amm.prepare_weight(device, torch.randn(K, 256), dtype=ttnn.bfloat8_b, math_fidelity="LoFi")
    with pytest.raises(ValueError, match="prepared with"):
        amm.matmul(a, w, math_fidelity="HiFi4")
