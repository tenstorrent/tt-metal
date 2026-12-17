# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul activation epilogue implementations (kernels/amm_act.h; the C++ hw::act_variant: form 4 = form H with
SFPLOADMACRO co-issue and the rows form for a bf16 output; the debug hooks ACT_FAST (0 = tt-metal's fp32-accurate forms,
3 = form H) / ACT_ROWS=0 (faces 0-1) give the references):
  * accuracy of the bf16-grade forms (silu, sigmoid, gelu, gelu_tanh, SwiGLU) against fp64 torch in every mode, with
    bf16 weights at HiFi4, compared with tt-metal's fp32-accurate forms on the same inputs (bf16 ulp distance to the
    correctly rounded result: the matmul and the output rounding dominate both);
  * the rows form is an exact rearrangement: bit-identical to the faces 0-1 epilogue on every valid row;
  * form H with SFPLOADMACRO co-issue (4) is form H's arithmetic in another schedule: bit-identical to 3 everywhere;
  * an fp32 output keeps tt-metal's fp32-accurate forms;
  * pack-thread cycles per tile of every form (act_probe.cpp): the source of the C++ hw::act_ab table."""
import contextlib
import math
import os

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
TM = ttnn.TensorMemoryLayout
RM = ttnn.ShardOrientation.ROW_MAJOR


def gold64(act, y):
    """act on fp64 values (gelu_tanh as x sigmoid(2u): the same function without 1 + tanh's cancellation)"""
    y = y.double()
    if act in ("silu", "swiglu"):
        return y * torch.sigmoid(y)
    if act == "sigmoid":
        return torch.sigmoid(y)
    if act == "gelu":
        return 0.5 * y * (1 + torch.erf(y / math.sqrt(2)))
    if act == "gelu_tanh":
        return y * torch.sigmoid(2 * math.sqrt(2 / math.pi) * (y + 0.044715 * y**3))
    if act == "tanh":
        return torch.tanh(y)
    raise ValueError(act)


def ulp_stats(got, g64):
    """bf16 ulp distance of got (bf16 values) to the correctly rounded g64, over outputs with |g| > 1e-3 rms (smaller
    ones: absolute error / rms instead)"""
    ref = g64.float().bfloat16()
    gi = got.bfloat16().view(torch.int16).long()
    ri = ref.view(torch.int16).long()
    key = lambda b: torch.where(b < 0, -(b & 0x7FFF), b)
    rms = float(g64.pow(2).mean().sqrt())
    sel = g64.abs() > 1e-3 * rms
    u = (key(gi) - key(ri)).abs()[sel]
    small = (got.double() - g64).abs()[~sel]
    return dict(
        n=int(sel.sum()),
        exact=float((u == 0).double().mean()),
        ulp1=float((u == 1).double().mean()),
        max_ulp=int(u.max()) if u.numel() else 0,
        small_abs_over_rms=float(small.max() / rms) if small.numel() else 0.0,
        rel_rms=float((got.double() - g64).pow(2).mean().sqrt() / rms),
        nonfinite=int((~torch.isfinite(got)).sum()),
    )


def _switches(**kv):
    """the AMM_1D* planner switches for a block (none: a no-op block)"""
    from ttnn._experimental.automatmul import _debug

    return _debug.switches(**kv) if kv else contextlib.nullcontext()


def _pin_1d(info):
    """AMM_1D_* switches that make the 1D planner take the config a call ran (its last_info)"""
    sub = tuple(int(v) for v in str(info["sub"]).strip("()").split(","))
    return dict(AMM_1D_IBW=str(info["ibw"]), AMM_1D_IN0=str(info["in0"]),
                AMM_1D_CORNER="1" if str(info["corner"]) == "True" else "0", AMM_1D_PLACE=str(info["place"]),
                AMM_1D_SUB=f"{sub[0]}x{sub[1]}")


def Env(fast=None, rows=None):
    """force the epilogue form (ACT_FAST) / the rows form (ACT_ROWS) for a block: debug hooks, which the activation key
    carries (plans and programs are keyed on it); force() also starts a new call-cache generation"""
    from ttnn._experimental.automatmul import _debug

    kv = {}
    if fast is not None:
        kv["ACT_FAST"] = fast
    if rows is not None:
        kv["ACT_ROWS"] = rows
    return _debug.force(**kv)


_W = {}
_SEEN = set()

# IO-6 (NAT, 2026-12-04): the weight caches below are keyed by id(device). The device / mesh_device fixtures are
# function-scoped, so in one pytest process a later test's device can be allocated at a closed device's address: the
# same id() then returned the closed device's prepared weight (freed buffers: a segfault in matmul_reduce_scatter after
# 25 ccl cases). The cache now lives exactly as long as the test's device: cleared before the device closes.
@pytest.fixture(autouse=True)
def _weights_live_with_the_device(device):
    import os

    log = os.environ.get("AMM_IO6_LOG")
    if log:
        with open(log, "a") as f:
            f.write(f"{__name__} {id(device)} {'REUSED' if id(device) in _SEEN else 'new'}\n")
    _SEEN.add(id(device))
    yield
    _W.clear()



def weights(device, K, N, pair=False):
    key = (id(device), K, N, pair)
    if key not in _W:
        torch.manual_seed(0)
        if pair:
            g, u = (torch.randn(K, N) / math.sqrt(K) for _ in range(2))
            g, u = g.bfloat16().float(), u.bfloat16().float()
            _W[key] = ((g, u), amm.prepare_weight(device, (g, u), dtype=ttnn.bfloat16, math_fidelity="HiFi4", swiglu=True))
        else:
            w = (torch.randn(K, N) / math.sqrt(K)).bfloat16().float()
            _W[key] = (w, amm.prepare_weight(device, w, dtype=ttnn.bfloat16, math_fidelity="HiFi4"))
    return _W[key]


def run_act(device, act, M, K, N, plan=None, th=32, scale=1.0, mc=None, out_mc=None, seed=1, dtype=None):
    """one call; -> (output as float, fp64 golden, info)"""
    pair = act == "swiglu"
    wt, w = weights(device, K, N, pair)
    torch.manual_seed(seed)
    a_t = (torch.randn(1, 1, M, K) * scale).bfloat16().float()
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG, tile=ttnn.Tile((th, 32)))
    y = amm.matmul(a, w, activation=act, plan=plan, memory_config=out_mc, dtype=dtype)
    got = ttnn.to_torch(y).float().reshape(M, -1)
    info = dict(w.last_info or {})
    ttnn.deallocate(y)
    ttnn.deallocate(a)
    a64 = a_t.reshape(M, K).double()
    if pair:
        g = gold64("silu", a64 @ wt[0].double()) * (a64 @ wt[1].double())
    else:
        g = gold64(act, a64 @ wt.double())
    return got, g, info


# (M, K, N, plan, tile height): every compute path of the epilogue
CASES = {
    "bands_dst_m1": (1, 2560, 2048, None, 32),  # decode: rows form (4 of 32 SFPU rows)
    "bands_dst_m8": (8, 2560, 2048, None, 32),
    "bands_tiny16": (16, 2560, 1024, None, 16),
    "bands_spill": (64, 2560, 2080, "P1c1k1", 32),
    "bands_ks": (8, 8192, 1024, "P1c1k2", 32),
    "bands_p2": (128, 2560, 2080, 2, 32),
    "1d": (128, 2560, 2048, "1D", 32),
    "2d": (256, 2560, 2080, "2D", 32),
}
FAST_ACTS = ["silu", "sigmoid", "gelu", "gelu_tanh", "swiglu"]


@pytest.mark.parametrize("fast", [3, 4])
@pytest.mark.parametrize("act", FAST_ACTS)
@pytest.mark.parametrize("case", list(CASES))
def test_fast_accuracy(device, case, act, fast):
    """bf16-grade forms (rows form on) as accurate as tt-metal's fp32 forms on the same inputs: correctly rounded share
    within 2.5 points, rms error within 12 %, max ulp within 2 of it (ulps on |y| > 1e-3 rms), nothing non-finite"""
    M, K, N, plan, th = CASES[case]
    if act == "swiglu":
        N //= 2
    st = {}
    for f in (0, fast):
        with Env(fast=f, rows=1):
            got, g, info = run_act(device, act, M, K, N, plan, th, scale=2.0)
        st[f] = ulp_stats(got, g)
    a, s = st[0], st[fast]
    print(f"ACC {case} {act} {info.get('mode')}: accurate {a} fast{fast} {s}")
    assert s["nonfinite"] == 0, s
    assert s["exact"] >= a["exact"] - 0.025, (a, s)
    assert s["rel_rms"] <= a["rel_rms"] * 1.12, (a, s)
    assert s["max_ulp"] <= a["max_ulp"] + 2, (a, s)


@pytest.mark.parametrize("act", ["silu", "gelu", "sigmoid", "gelu_tanh", "swiglu"])
@pytest.mark.parametrize("fast", [0, 3, 4])
def test_fast_edge_values(device, act, fast):
    """saturation and tiny inputs: the matmul output is the input itself (identity weight), values from -1e4 to 1e4"""
    vals = torch.tensor([-1e4, -300, -100, -89, -88.5, -88, -87, -60, -20, -10, -5, -3, -1, -0.1, -1e-3, -1e-20, 0.0,
                         1e-20, 1e-3, 0.1, 1, 3, 5, 10, 20, 60, 87, 88, 88.5, 89, 100, 300])
    K = 256
    pair = act == "swiglu"
    N = 2 * K if pair else K
    eye = torch.eye(K)
    if pair:  # gate = x, up = 1: silu(x)
        w = amm.prepare_weight(device, (eye, torch.zeros(K, K)), dtype=ttnn.bfloat16, math_fidelity="HiFi4", swiglu=True)
    else:
        w = amm.prepare_weight(device, eye, dtype=ttnn.bfloat16, math_fidelity="HiFi4")
    x = vals.repeat(32 * K // vals.numel()).reshape(32, K).bfloat16().float()
    a = ttnn.from_torch(x.reshape(1, 1, 32, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with Env(fast=fast, rows=1):
        y = amm.matmul(a, w, activation=act)
    got = ttnn.to_torch(y).float().reshape(32, -1)
    ttnn.deallocate(y)
    ttnn.deallocate(a)
    assert int((~torch.isfinite(got)).sum()) == 0, got
    if pair:
        assert float(got.abs().max()) == 0.0  # up = 0: silu(x) * 0
        return
    g = gold64(act, x.double())
    err = (got.double() - g).abs()
    tol = torch.maximum(g.abs() * 2.0**-7, torch.full_like(g, 1e-5))  # tails: absolute (tt-metal's own: 3e-7 off at -5)
    bad = err > tol
    assert not bool(bad.any()), list(zip(x[bad][:8].tolist(), got[bad][:8].tolist(), g[bad][:8].tolist()))


@pytest.mark.parametrize("fast", [0, 3, 4])
@pytest.mark.parametrize("act", ["silu", "gelu", "swiglu", "tanh"])
@pytest.mark.parametrize("M, th", [(1, 32), (3, 32), (5, 32), (8, 32), (13, 32), (16, 32), (4, 16), (16, 16)])
def test_rows_form_identical(device, act, fast, M, th):
    """the rows form (SFPU on the valid rows only) gives exactly the faces 0-1 epilogue's values on every valid row
    (same SFPU code on fewer rows)"""
    K, N = 2560, 1024
    if act == "swiglu":
        N //= 2
    outs = []
    for rows in (0, 1):
        with Env(fast=fast, rows=rows):
            got, _, info = run_act(device, act, M, K, N, None, th, scale=2.0)
        outs.append(got)
    assert torch.equal(outs[0], outs[1]), (act, M, th, (outs[0] - outs[1]).abs().max())


@pytest.mark.parametrize("act", FAST_ACTS)
@pytest.mark.parametrize("case", list(CASES))
def test_lm_identical(device, case, act):
    """form H with SFPLOADMACRO co-issue (AMM_ACT_FAST=4) gives exactly form H's values (3): the same instructions in
    another schedule (kernels/amm_act.h amm_lm_*), on every path, whole tiles, faces 0-1 and the rows form. SwiGLU's
    schedule multiplies (silu-sigmoid s * up) * gate instead of (gate * s) * up (it keeps the store in the gate row):
    there, at most 1 bf16 ulp on at most 1e-4 of the outputs"""
    M, K, N, plan, th = CASES[case]
    if act == "swiglu":
        N //= 2
    outs = []
    pin = {}
    for f in (3, 4):
        # the planner prices the two forms differently and may pick another 1D config for each (QB2 11x10: ibw 10 for
        # form 3, 8 for form 4: another K blocking, another fp32 summation order); the test checks the schedule, so the
        # second run takes the first run's 1D config (AMM_1D_* switches, _debug.switches)
        with Env(fast=f, rows=1), _switches(**pin):
            got, _, info = run_act(device, act, M, K, N, plan, th, scale=4.0)
        outs.append(got)
        if not pin and info.get("mode") == "1D":
            pin = _pin_1d(info)
    d = (outs[0] != outs[1])
    print(f"LMID {case} {act} {info.get('mode')}: differ {int(d.sum())} of {d.numel()}")
    if act == "swiglu":
        b = [o.bfloat16().view(torch.int16).long() for o in outs]
        ulp = (b[0] - b[1]).abs().max()
        assert int(d.sum()) <= 1e-4 * d.numel() and int(ulp) <= 1, (case, int(d.sum()), int(ulp))
        return
    assert torch.equal(outs[0], outs[1]), (case, act, int(d.sum()), outs[0][d][:8], outs[1][d][:8])


@pytest.mark.parametrize("act", ["silu", "gelu", "swiglu"])
def test_fp32_out_keeps_accurate(device, act):
    """dtype=float32: the fp32-accurate forms whatever ACT_FAST says (the key's P2 has no fast bits); the result is
    within TF32 of fp64"""
    key = amm._op().automatmul_act_key  # the C++ op's hw::act_key / act_variant

    p2 = key(act, variant=True)[3]
    assert (p2 & 3) | (4 if p2 & 8 else 0) == 4  # the default form for a bf16 output (hw::act_fast)
    with Env(fast=3, rows=1):
        assert key(act, ttnn.float32, variant=True)[3] & 3 == 0
        assert key(act, ttnn.bfloat16, variant=True)[3] & 3 == 3
        got, g, _ = run_act(device, act, 32, 2560, 1024 if act != "swiglu" else 512, dtype=ttnn.float32, scale=2.0)
    rel = float((got.double() - g).pow(2).mean().sqrt() / g.pow(2).mean().sqrt())
    print(f"FP32OUT {act} rel_rms {rel:.3e}")
    assert rel < 1e-3, rel


# ---------------------------------------------------------------------------------------------- cycle probe
def probe_cycles(device, defs, R, pack=False):
    """pack-thread AICLK cycles of R passes over 8 Dst tiles (kernels/act_probe.cpp, runtime R)"""
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(32, 256) * 2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(torch.zeros(1, 512), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [x.buffer_address(), out.buffer_address()]
    io = ttnn.KernelDescriptor(
        kernel_source=os.path.join(amm.KDIR, "act_probe_io.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core,
        compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args()
        + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    cc = ttnn.ComputeConfigDescriptor()
    cc.math_fidelity, cc.fp32_dest_acc_en, cc.dst_full_sync_en, cc.math_approx_mode = (
        ttnn.MathFidelity.HiFi2, True, True, False)
    crt = ttnn.RuntimeArgs()
    crt[0][0] = [R]
    ck = ttnn.KernelDescriptor(
        kernel_source=os.path.join(amm.KDIR, "act_probe.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core,
        compile_time_args=[0],
        defines=list(defs) + [("AMM_PROBE_RT", "1")] + ([("AMM_PROBE_PACK", "1")] if pack else []),
        runtime_args=crt,
        config=cc,
    )
    cbs = [
        ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)]),
        ttnn.CBDescriptor(total_size=4096, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.float32, page_size=4096)]),
        ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=17, data_format=ttnn.bfloat16, page_size=2048)]),
    ]
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=[io, ck], semaphores=[], cbs=cbs))
    v = ttnn.to_torch(out).reshape(-1)[:2].contiguous().view(torch.int32)
    lo, hi = int(v[0]) & 0xFFFFFFFF, int(v[1]) & 0xFFFFFFFF
    ttnn.deallocate(x)
    ttnn.deallocate(out)
    return (hi << 32) | lo


def per_tile(device, defs, pack=False, r1=8, r2=136):
    c = [probe_cycles(device, defs, r, pack) for r in (r1, r2)]
    return (c[1] - c[0]) / ((r2 - r1) * 8)


def probe_defs(act, fast=0, rows=0):
    """act_probe defines for an activation name, a fast form (0 .. 4) and the rows covered (0: whole tile): the C++
    op's hw::act_key / act_defines"""
    if act is None:
        return []
    op = amm._op()
    k = op.automatmul_act_key(act)
    k = "KEY:%s:%d:%d:%d" % (k[0], k[1], k[2], (fast & 3) | (8 if fast & 4 else 0))
    return [d for d in op.automatmul_act_defines(k, rows or 0) if d[0] != "AMM_PACK_RELU"]


PROBE_FORMS = {"silu": (0, 3, 4), "sigmoid": (0, 3, 4), "gelu": (0, 3, 4), "gelu_tanh": (0, 3, 4), "swiglu": (0, 3, 4)}


def test_act_fast_cycles(device):
    """pack-thread cycles per output tile: SFPU only (whole tile, faces 0-1, rows 8, rows 4) and the epilogue with its
    packs over the packs alone (whole tile), every form; prints ACTCYC lines (the source of the C++ hw::act_ab table)"""
    base = per_tile(device, [])
    pack0 = per_tile(device, [], pack=True)
    print(f"ACTCYC base sfpu_pass {base:.2f} pack_only {pack0:.2f}")
    for act, forms in PROBE_FORMS.items():
        for f in forms:
            for rows in (0, 16, 8, 4):
                c = per_tile(device, probe_defs(act, f, rows)) - base
                print(f"ACTCYC {act} fast{f} rows{rows or 32} sfpu {c:.2f}")
                assert 1 < c < 6000, (act, f, rows, c)
            c = per_tile(device, probe_defs(act, f, 0), pack=True) - pack0
            print(f"ACTCYC {act} fast{f} rows32 over_pack {c:.2f}")


def test_act_selu_softplus_cycles(device):
    """NAT round 3: pack-thread cycles per tile of tt-metal's SELU / SOFTPLUS forms (whole tile and faces 0-1), the
    measurement the C++ hw::act_ab entries for them come from; prints ACTCYC lines"""
    base = per_tile(device, [])
    for act in ("selu", "softplus"):
        full = per_tile(device, probe_defs(act, 0, 0)) - base
        half = per_tile(device, probe_defs(act, 0, 16)) - base
        print(f"ACTCYC {act} fast0 rows32 sfpu {full:.2f} rows16 sfpu {half:.2f}")
        assert 1 < full < 20000, (act, full)


@pytest.mark.parametrize("M", [1, 32, 512])
@pytest.mark.parametrize("wdt, fid", [("bf4", "LoFi"), ("bf8", "HiFi2")])
def test_swiglu_matches_unfused(device, M, wdt, fid):
    """the SwiGLU fold is right: fused silu(a @ Wg) * (a @ Wu) against the unfused gate (fused silu) and up calls on
    weights quantized the same way, multiplied in torch (only the fold's bf16 roundings differ)"""
    dt = {"bf4": ttnn.bfloat4_b, "bf8": ttnn.bfloat8_b}[wdt]
    K, n = 5120 if wdt == "bf4" else 2560, 1024
    torch.manual_seed(0)
    g, u = torch.randn(K, n) / math.sqrt(K), torch.randn(K, n) / math.sqrt(K)
    wp = amm.prepare_weight(device, (g, u), dtype=dt, math_fidelity=fid, swiglu=True)
    wg = amm.prepare_weight(device, g, dtype=dt, math_fidelity=fid)
    wu = amm.prepare_weight(device, u, dtype=dt, math_fidelity=fid)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    fused = ttnn.to_torch(amm.matmul(a, wp, activation="swiglu")).float()
    sg = ttnn.to_torch(amm.matmul(a, wg, activation="silu", dtype=ttnn.float32)).float()
    up = ttnn.to_torch(amm.matmul(a, wu, dtype=ttnn.float32)).float()
    ref = sg * up
    d = (fused.double() - ref.double()).flatten()
    rel = float(d.norm() / ref.double().norm())
    print(f"SWIGLU_FOLD {wdt} M={M}: rel {rel:.2e}")
    assert rel < 4e-3, rel  # bf16 output rounding (~1.7e-3 rms) + the fast sigmoid


# ---------------------------------------------------------------------------------------------- math_approx_mode (CLK)
@pytest.mark.parametrize("act", ["silu", "sigmoid", "gelu"])
@pytest.mark.parametrize("M", [32, 256])
@pytest.mark.parametrize("approx", [False, True])
def test_math_approx_mode(device, act, M, approx):
    """CLK task 2 (DESIGN.md §2.47): compute_kernel_config.math_approx_mode is honoured for a fused activation on a bf16
    output. False runs tt-metal's fp32-accurate forms (the ACT_FAST=0 program: bit-identical to it); True runs form H
    (the default program: bit-identical to a call without a config). Each against ttnn.linear with the same config on
    the same tensors: automatmul as accurate or more (bf16 ulps against the fp64 golden, as test_fast_accuracy)."""
    K, N = 2560, 2048  # N tiles % 8 == 0: the plain DRAM-interleaved bf16 weight is read in place
    torch.manual_seed(0)
    w_t = (torch.randn(K, N) / math.sqrt(K)).bfloat16().float()
    t = ttnn.from_torch(w_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    torch.manual_seed(1)
    a_t = (torch.randn(1, 1, M, K) * 2.0).bfloat16().float()
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ckc = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 math_approx_mode=approx, fp32_dest_acc_en=True, packer_l1_acc=True)
    g = gold64(act, a_t.reshape(M, K).double() @ w_t.double())

    def amm_call(**kw):
        y = amm.linear(a, t, activation=act, **kw)
        out = ttnn.to_torch(y).float().reshape(M, -1)
        ttnn.deallocate(y)
        return out

    got = amm_call(compute_kernel_config=ckc)
    yt = ttnn.linear(a, t, activation=act, compute_kernel_config=ckc)
    tt = ttnn.to_torch(yt).float().reshape(M, -1)
    ttnn.deallocate(yt)
    ckc_o = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                   math_approx_mode=not approx, fp32_dest_acc_en=True, packer_l1_acc=True)
    yo = ttnn.linear(a, t, activation=act, compute_kernel_config=ckc_o)
    tt_same = torch.equal(tt, ttnn.to_torch(yo).float().reshape(M, -1))  # (information: does ttnn.linear's differ?)
    ttnn.deallocate(yo)
    # the form that ran: the same program as the debug hook's reference (ACT_FAST=0) or the default (form H), both
    # with the config's fidelity and Dst and math_approx_mode=True (no layout copy)
    ckc_h = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                   math_approx_mode=True, fp32_dest_acc_en=True, packer_l1_acc=True)
    ref_h = amm_call(compute_kernel_config=ckc_h)
    with Env(fast=0):
        ref_0 = amm_call(compute_kernel_config=ckc_h)
    ref, other = (ref_h, ref_0) if approx else (ref_0, ref_h)
    w = amm._raw_weight(t, "HiFi4")
    copies = w.__dict__.get("_dst_copies", {})
    assert (copies.get((True, True)) is not None) == (not approx), copies
    if not approx:
        assert copies[(True, True)].layout.act_exact
    s, r, q = ulp_stats(got, g), ulp_stats(ref, g), ulp_stats(tt, g)
    print(f"APPROX {act} M={M} approx={approx}: amm {s} | ref form {r} | ttnn.linear {q} | ttnn.linear same bits "
          f"under the other math_approx_mode: {tt_same}")
    assert torch.equal(got, ref), f"math_approx_mode={approx} did not run the expected form"
    assert not torch.equal(got, other), "form H and tt-metal's form gave the same bits: the forms were not told apart"
    assert s["nonfinite"] == 0, s
    assert s["exact"] >= q["exact"] - 0.025, (s, q)
    assert s["rel_rms"] <= q["rel_rms"] * 1.12, (s, q)
    assert s["max_ulp"] <= q["max_ulp"] + 2, (s, q)
    ttnn.deallocate(a)
