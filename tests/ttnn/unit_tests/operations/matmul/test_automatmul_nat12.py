# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""NAT12 (DESIGN.md "Native epilogue"): every ttnn unary activation ttnn.linear accepts is fused into automatmul's
programs (tt-metal's own SFPU op on the final Dst tiles, after the bias): no ttnn.unary_chain after the call. Checks,
per activation x plan class x output dtype x activation tile: PCC against torch (where torch has the op) and against
tt-metal's own unary op on the unactivated result (ttnn.unary_chain on a float32 matmul output); last_info()["io"]
records no op after the call. test_unary_cycles: the math-thread SFPU cycles per tile and per application
(kernels/act_probe.cpp AMM_MATH_ACT) that hw::unary_cycles' table holds (printed as UNARY_CYC lines)."""
import math
import os

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "fp32": ttnn.float32}
PCC_TT = {"bf16": 0.999, "bf8": 0.995, "fp32": 0.9999}
PCC_TORCH = {"bf16": 0.998, "bf8": 0.99, "fp32": 0.999}
U = ttnn.UnaryOpType

# ttnn.linear's activation strings automatmul had run as a trailing ttnn.unary_chain before NAT12, with the torch golden
# (None: tt-metal's own op is the only reference) and whether the op needs positive inputs
TRAIL = {
    "exp": (torch.exp, False), "sqrt": (torch.sqrt, True), "rsqrt": (torch.rsqrt, True),
    "recip": (torch.reciprocal, True), "log": (torch.log, True), "log1p": (torch.log1p, True),
    "log2": (torch.log2, True), "log10": (torch.log10, True), "sin": (torch.sin, False), "cos": (torch.cos, False),
    "sinh": (torch.sinh, False), "cosh": (torch.cosh, False), "abs": (torch.abs, False), "sign": (torch.sign, False),
    "square": (torch.square, False), "xielu": (None, False), "hardmish": (None, False), "mish": (F.mish, False),
    "mish_approx": (F.mish, False),
}
# other ttnn.UnaryWithParam ops (the C++ key KEY:UNARY:...): (UnaryWithParam, torch golden or None, positive inputs)
OTHER = {
    "leaky_relu": (lambda: ttnn.UnaryWithParam(U.LEAKY_RELU, 0.1), lambda x: F.leaky_relu(x, 0.1), False),
    "elu": (lambda: ttnn.UnaryWithParam(U.ELU, 1.0), F.elu, False),
    "hardswish": (lambda: ttnn.UnaryWithParam(U.HARDSWISH), F.hardswish, False),
    "softsign": (lambda: ttnn.UnaryWithParam(U.SOFTSIGN), F.softsign, False),
    "erf": (lambda: ttnn.UnaryWithParam(U.ERF), torch.erf, False),
    "exp2": (lambda: ttnn.UnaryWithParam(U.EXP2), torch.exp2, False),
    "expm1": (lambda: ttnn.UnaryWithParam(U.EXPM1), torch.expm1, False),
}
# (M, K, N, plan, tile height, expected mode)
PLANS = {
    "bands": (32, 2560, 4160, None, 32, "BANDS"),
    "bands_spill": (64, 2560, 4160, "P1c1k1", 32, "BANDS"),
    "bands_tiny16": (16, 2560, 1024, None, 16, "BANDS"),
    "1d": (128, 2048, 4096, "1D", 32, "1D"),
    "2d": (256, 2560, 4160, "2D", 32, "2D"),
    "2d_1blk": (128, 256, 1024, "2D", 32, "2D"),
    "rows": (4096, 2560, 256, "ROWS", 32, "ROWS"),
}

_W = {}


@pytest.fixture(autouse=True)
def _weights_live_with_the_device(device):
    yield
    _W.clear()


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    ok = torch.isfinite(a) & torch.isfinite(b)
    a, b = a[ok], b[ok]
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def weight(device, K, N, pos, wdt=ttnn.bfloat8_b):
    key = (id(device), K, N, pos)
    if key not in _W:
        torch.manual_seed(0)
        w_t = torch.randn(K, N) / math.sqrt(K)
        if pos:
            w_t = w_t.abs()
        _W[key] = (w_t, amm.prepare_weight(device, w_t, dtype=wdt, math_fidelity="HiFi2"))
    return _W[key]


def act_of(name):
    if name in TRAIL:
        return name, TRAIL[name][0], TRAIL[name][1]
    mk, g, pos = OTHER[name]
    return mk(), g, pos


def run(device, name, plan_case, odt="bf16", mc=ttnn.DRAM_MEMORY_CONFIG, bias=False):
    act, golden, pos = act_of(name)
    M, K, N, plan, th, mode = PLANS[plan_case]
    w_t, w = weight(device, K, N, pos)
    torch.manual_seed(1)
    a_t = torch.randn(1, 1, M, K) * 0.5
    if pos:
        a_t = a_t.abs()
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((th, 32)))
    b_t = None
    kw = {}
    if bias:
        b_t = torch.randn(1, 1, 1, N) * 0.25
        if pos:
            b_t = b_t.abs()
        kw["bias"] = ttnn.from_torch(b_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                                     tile=ttnn.Tile((th, 32)))
    y = amm.linear(a, w, activation=act, dtype=DT[odt], memory_config=mc, plan=plan, **kw)
    info = dict(amm.last_info(w) or {})
    io = [s for s in info.get("io", []) or []]
    assert not any("unary_chain" in s for s in io), io  # NAT12: nothing after the call
    if mode is not None and plan is not None:
        assert info.get("mode") == mode, f"ran {info.get('mode')}, expected {mode}"
    got = ttnn.to_torch(y).float().reshape(1, 1, M, N)
    # tt-metal's own op on the unactivated result (float32 output, so the reference rounds only once); ttnn's unary ops
    # take 32x32 tiles only, so tiny-tile cases are checked against torch alone
    y0 = None
    if th == 32:
        y0 = amm.linear(a, w, dtype=ttnn.float32, plan=plan, **kw)
        u = act if not isinstance(act, str) else ttnn.UnaryWithParam(getattr(U, amm.TRAIL_STRINGS[act][0]),
                                                                      *amm.TRAIL_STRINGS[act][1])
        ref_tt = ttnn.to_torch(ttnn.unary_chain(y0, [u])).float().reshape(1, 1, M, N)
        p_tt = pcc(got, ref_tt)
        assert p_tt >= PCC_TT[odt], f"{name} {plan_case} {odt}: PCC vs tt-metal's op {p_tt:.5f} ({info.get('mode')})"
    elif golden is None:
        pytest.skip("no torch golden and ttnn's unary takes 32x32 tiles only")
    if golden is not None:
        pre = a_t.float() @ w_t.float() + (b_t.float() if b_t is not None else 0.0)
        p_t = pcc(got, golden(pre))
        assert p_t >= PCC_TORCH[odt], f"{name} {plan_case} {odt}: PCC vs torch {p_t:.5f} ({info.get('mode')})"
    for t in (y, y0, a):
        if t is not None:
            ttnn.deallocate(t)
    return info


ALL = list(TRAIL) + list(OTHER)


@pytest.mark.parametrize("plan_case", list(PLANS))
@pytest.mark.parametrize("name", ALL)
def test_act_every_plan(device, name, plan_case):
    run(device, name, plan_case)


@pytest.mark.parametrize("odt", ["bf8", "fp32"])
@pytest.mark.parametrize("plan_case", ["bands", "2d", "1d"])
@pytest.mark.parametrize("name", ALL)
def test_act_dtypes(device, name, plan_case, odt):
    run(device, name, plan_case, odt=odt)


@pytest.mark.parametrize("plan_case", ["bands", "2d", "1d", "bands_tiny16"])
@pytest.mark.parametrize("name", ["exp", "sqrt", "recip", "sin", "mish", "leaky_relu"])
def test_act_with_bias(device, name, plan_case):
    """act(x W + b): the bias fused, then the op (the add's post-activation path is not taken)"""
    run(device, name, plan_case, bias=True)


@pytest.mark.parametrize("name", ["exp", "recip", "mish"])
def test_act_l1_out(device, name):
    run(device, name, "2d", mc=ttnn.L1_MEMORY_CONFIG)
    run(device, name, "bands", mc=ttnn.L1_MEMORY_CONFIG)


def test_act_gather_l1s(device):
    """an L1 width-sharded decode input (the GATHER program, compute.cpp) with a trailing op"""
    M, K, N = 32, 2560, 4160
    w_t, w = weight(device, K, N, False)
    crs = ttnn.num_cores_to_corerangeset(8, device.compute_with_storage_grid_size(), True)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs, (M, K // 8), ttnn.ShardOrientation.ROW_MAJOR))
    torch.manual_seed(2)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    for name in ("exp", "sin", "elu"):
        act, golden, _ = act_of(name)
        y = amm.linear(a, w, activation=act)
        info = amm.last_info(w) or {}
        assert not any("unary_chain" in s for s in (info.get("io") or [])), info.get("io")
        p = pcc(ttnn.to_torch(y).float(), golden(a_t.float() @ w_t.float()))
        assert p >= 0.998, (name, p, info.get("mode"))
        ttnn.deallocate(y)


def test_act_program_config_fused(device):
    """program_config.fused_activation with an op tt-metal's matmul refuses in-kernel (exp): fused here"""
    M, K, N = 256, 2560, 4160
    w_t, w = weight(device, K, N, False)
    g = device.compute_with_storage_grid_size()
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(g.x, g.y), in0_block_w=2, out_subblock_h=1, out_subblock_w=1,
        out_block_h=1, out_block_w=1, per_core_M=1, per_core_N=1, transpose_mcast=False,
        fused_activation=ttnn.UnaryWithParam(U.EXP, 1.0), fuse_batch=True)
    torch.manual_seed(3)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.linear(a, w, program_config=pc)
    p = pcc(ttnn.to_torch(y).float(), torch.exp(a_t.float() @ w_t.float()))
    assert p >= 0.998, p


def test_act_planned_price(device):
    """a plan with a math-thread op is never priced below the plan without it"""
    _, w = weight(device, 2560, 4160, False)
    for M in (32, 256, 2048):
        w.act = None
        p0, _ = w.plan(M)
        w.act = amm._unary_key(ttnn.UnaryWithParam(U.EXP, 1.0))
        p1, _ = w.plan(M)
        w.act = None
        assert p1.t_us > p0.t_us, (M, p0.t_us, p1.t_us)


# ---- the price table's source: math-thread cycles per tile and per application (act_probe.cpp AMM_MATH_ACT)
def probe(device, defines, R):
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(32, 256).abs() + 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.from_torch(torch.zeros(1, 512), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [x.buffer_address(), out.buffer_address()]
    io = ttnn.KernelDescriptor(
        kernel_source=os.path.join(amm.KDIR, "act_probe_io.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=core,
        compile_time_args=ttnn.TensorAccessorArgs(x).get_compile_time_args()
        + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))
    cc = ttnn.ComputeConfigDescriptor()
    cc.math_fidelity, cc.fp32_dest_acc_en, cc.dst_full_sync_en, cc.math_approx_mode = (
        ttnn.MathFidelity.HiFi2, True, True, False)
    crt = ttnn.RuntimeArgs()
    crt[0][0] = [R]
    ck = ttnn.KernelDescriptor(  # (AMM_PROBE_RT: R a runtime argument, one binary for both pass counts)
        kernel_source=os.path.join(amm.KDIR, "act_probe.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=core, compile_time_args=[0],
        defines=defines + [("AMM_PROBE_RT", "1")], runtime_args=crt, config=cc)
    cbs = [
        ttnn.CBDescriptor(total_size=8 * 2048, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)]),
        ttnn.CBDescriptor(total_size=2048, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.float32, page_size=2048)]),
    ]
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=[io, ck], semaphores=[], cbs=cbs))
    v = ttnn.to_torch(out).reshape(-1)[:2].contiguous().view(torch.int32)
    lo, hi = int(v[0]) & 0xFFFFFFFF, int(v[1]) & 0xFFFFFFFF
    ttnn.deallocate(x)
    ttnn.deallocate(out)
    return (hi << 32) | lo


def unary_ops():
    """every UnaryWithParam the probe takes: ttnn.linear's strings, the OTHER list, and every UnaryOpType without a
    parameter that tt-metal's get_defines accepts"""
    ops = {}
    for s, (op, params) in amm.TRAIL_STRINGS.items():
        ops[op + ("" if not params else "_" + "_".join(str(p) for p in params))] = ttnn.UnaryWithParam(
            getattr(U, op), *params)
    for n, (mk, _, _) in OTHER.items():
        ops[n.upper()] = mk()
    for n in dir(U):
        if n.startswith("_") or n in ops:
            continue
        try:
            ops.setdefault(n, ttnn.UnaryWithParam(getattr(U, n)))
        except Exception:  # noqa: BLE001
            pass
    return ops


def test_unary_cycles(device):
    """UNARY_CYC <op> <tile> <call>: per 32x32 tile (fp32 Dst) and per application (the op's init + mm2d_compute's
    matmul re-init) on the math thread: c(NT) = call + NT tile from NT = 8 and NT = 2 tiles per application, each
    from R = 8 and R = 264 passes differenced"""
    op = amm._op()
    n_ok = 0
    for name, u in sorted(unary_ops().items()):
        try:
            d = [tuple(x) for x in op.automatmul_act_defines(amm._unary_key(u))]
        except Exception as e:  # noqa: BLE001 (no SFPU form in tt-metal: get_defines throws; tt's unary_chain too)
            print(f"UNARY_SKIP {name}: {str(e).splitlines()[0][:120]}")
            continue
        try:
            c = {}
            for nt in (8, 2):
                dd = d + [("AMM_PROBE_NT", str(nt)), ("AMM_PROBE_MMI", "4")]
                cyc = [probe(device, dd, R) for R in (8, 264)]
                c[nt] = (cyc[1] - cyc[0]) / 256
        except Exception as e:  # noqa: BLE001 (a kernel that does not build: recorded)
            print(f"UNARY_FAIL {name}: {str(e).splitlines()[0][:160]}")
            continue
        tile = (c[8] - c[2]) / 6
        call = c[2] - 2 * tile
        print(f"UNARY_CYC {amm._unary_key(u)} {op.automatmul_unary_name(amm._unary_key(u))} {tile:.1f} {call:.1f}")
        assert 0 < tile < 20000, (name, tile)
        n_ok += 1
    assert n_ok >= len(TRAIL)


# ---- NAT12b: a row-major output (program_config.untilize_out, a ROW_MAJOR output_tensor) written by the programs
def _pc1d_untilize(device, M, N, K):
    g = device.compute_with_storage_grid_size()
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(g.x, g.y), in0_block_w=2, out_subblock_h=1, out_subblock_w=1, out_block_h=1,
        out_block_w=1, per_core_M=-(-M // 32), per_core_N=max(1, -(-N // 32) // (g.x * g.y)), fuse_batch=True,
        mcast_in0=True, untilize_out=True)


RM_CASES = {  # (M, K, N, plan, weight in place (raw ttnn tensor: permuted output columns on strips))
    "2d": (256, 2048, 2048, "2D", False),
    "2d_ragged": (200, 1024, 1000, "2D", False),
    "1d": (128, 2048, 4096, "1D", False),
    "1d_ragged": (100, 1024, 1000, "1D", False),
    "default_m32": (32, 2048, 2048, None, False),
    "default_m1024": (1024, 2048, 2048, None, False),
    "2d_raw": (256, 2048, 4160, "2D", True),
}


def test_rm_linear_ignores_untilize_out(device):
    """ttnn.linear ignores program_config.untilize_out (its MatmulParams take untilize_out false): amm.linear too"""
    M, K, N = 64, 1024, 1024
    torch.manual_seed(7)
    a = ttnn.from_torch(torch.randn(1, 1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = amm.prepare_weight(device, torch.randn(K, N) / 32, dtype=ttnn.bfloat8_b)
    assert amm.linear(a, w, program_config=_pc1d_untilize(device, M, N, K)).layout == ttnn.TILE_LAYOUT


@pytest.mark.parametrize("out", ["dram", "l1"])
@pytest.mark.parametrize("odt", ["bf16", "fp32"])
@pytest.mark.parametrize("case", list(RM_CASES))
def test_rm_untilize_out(device, case, odt, out):
    M, K, N, plan, raw = RM_CASES[case]
    torch.manual_seed(4)
    w_t = torch.randn(K, N) / math.sqrt(K)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = (ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device) if raw else
         amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2"))
    mc = ttnn.DRAM_MEMORY_CONFIG if out == "dram" else ttnn.L1_MEMORY_CONFIG
    # (untilize_out is ttnn.matmul's: ttnn.linear ignores it, and so does amm.linear)
    y = amm.matmul(a, w, program_config=_pc1d_untilize(device, M, N, K), dtype=DT[odt], memory_config=mc, plan=plan)
    assert y.layout == ttnn.ROW_MAJOR_LAYOUT
    info = amm.last_info(w) or {}
    assert not any("to_layout" in s for s in (info.get("io") or [])), info.get("io")  # written row-major
    ref = a_t.float() @ ttnn.to_torch(w if raw else ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b,
                                                                     layout=ttnn.TILE_LAYOUT)).float()
    p = pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref)
    assert p >= 0.999, (case, odt, out, p, info.get("mode"))


@pytest.mark.parametrize("case", ["2d", "1d_ragged", "default_m32"])
def test_rm_output_tensor(device, case):
    """a ROW_MAJOR output_tensor written in place (+ bias + an activation)"""
    M, K, N, plan, _ = RM_CASES[case]
    torch.manual_seed(5)
    w_t = torch.randn(K, N) / math.sqrt(K)
    a_t = torch.randn(1, 1, M, K) * 0.5
    b_t = torch.randn(1, 1, 1, N) * 0.2
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(b_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat16, math_fidelity="HiFi4")
    out = ttnn.from_torch(torch.zeros(1, 1, M, N), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    y = amm.linear(a, w, bias=b, activation="exp", optional_output_tensor=out, plan=plan)
    info = amm.last_info(w) or {}
    assert not any("copy" in s or "to_layout" in s for s in (info.get("io") or [])), info.get("io")
    p = pcc(ttnn.to_torch(out).float(), torch.exp(a_t.float() @ w_t.float() + b_t.float()))
    assert p >= 0.999, (case, p)


def test_rm_tt_untilize_defect(device):
    """tt-metal's own untilize_out (its 1D config) on BH, for SUPPORT_MATRIX's tt defects table (printed, not gated)"""
    M, K, N = 32, 1024, 2048
    torch.manual_seed(6)
    w_t = torch.randn(K, N) / math.sqrt(K)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    try:
        y = ttnn.matmul(a, w, program_config=_pc1d_untilize(device, M, N, K))
        print(f"TT_UNTILIZE_PCC {pcc(ttnn.to_torch(y).float().reshape(1, 1, M, N), a_t.float() @ w_t.float()):.5f} "
              f"layout {y.layout}")
    except Exception as e:  # noqa: BLE001
        print(f"TT_UNTILIZE_REFUSED {str(e).splitlines()[0][:160]}")
