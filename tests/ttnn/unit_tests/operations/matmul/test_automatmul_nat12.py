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
    # (sign: against tt-metal's op only: torch's sign of the unquantized product flips the near-zero outputs, NAT13)
    "sinh": (torch.sinh, False), "cosh": (torch.cosh, False), "abs": (torch.abs, False), "sign": (None, False),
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
    # NAT13: tt-metal runs these with dedicated kernels; fused as one-tile SFPU chains (hw::unary_act_defines)
    "logsigmoid": (lambda: ttnn.UnaryWithParam(U.LOGSIGMOID), F.logsigmoid, False),
    "mac_tss": (lambda: ttnn.UnaryWithParam(U.MAC_TSS, 1.5, 0.25), lambda x: x * 1.5 + 0.25, False),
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


PAR_MARGIN = 1e-3  # NAT13: ours vs torch may trail tt-metal's own result vs torch by at most this


def CKC(device):
    return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                  fp32_dest_acc_en=True, packer_l1_acc=True, math_approx_mode=False)


def raw_weight(device, K, N, pos):
    """the same weight values as weight() as a plain ttnn bf8 tensor, for tt-metal's own ttnn.linear (NAT13)"""
    key = (id(device), K, N, pos, "raw")
    if key not in _W:
        w_t, _ = weight(device, K, N, pos)
        _W[key] = (w_t, ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device))
    return _W[key][1]


def act_of(name):
    if name in TRAIL:
        return name, TRAIL[name][0], TRAIL[name][1]
    mk, g, pos = OTHER[name]
    return mk(), g, pos


def run(device, name, plan_case, odt="bf16", mc=ttnn.DRAM_MEMORY_CONFIG, bias=False):
    if name in ("logsigmoid", "mac_tss") and not hasattr(amm, "_UNARY_AFTER"):
        pytest.skip("a tree before NAT13's dedicated-kernel ops")
    act, golden, pos = act_of(name)
    M, K, N, plan, th, mode = PLANS[plan_case]
    w_t, w = weight(device, K, N, pos)
    torch.manual_seed(1)
    a_t = torch.randn(1, 1, M, K) * 0.5
    if pos:
        # NAT13 (QB2 292986): rows scaled log-normally, so a positive output spreads over a decade: with |a| |w| alone it
        # is 16 +- 0.36 and the output's own rounding sets the PCC (sqrt 0.987, log2 0.975 for exact bf16 rounding)
        a_t = a_t.abs() * torch.exp(torch.randn(1, 1, M, 1))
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
    # NAT12: nothing after the call, unless the planner priced the op after the call cheaper (NAT13: an expensive op on
    # few output tiles per core; the head's route)
    assert not any("unary_chain" in s and "priced cheaper" not in s for s in io), io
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
        g = golden(pre)
        p_t = pcc(got, g)
        # NAT13 parity bar (coordinator 2026-12-18): tt-metal's own result on the same inputs (ttnn.linear on the raw
        # bf8 weight, the same compute config and output dtype, then its trailing ttnn.unary_chain, as ttnn.linear runs
        # the op) against torch; ours no worse than it by more than PAR_MARGIN, and the absolute floor only where tt
        # meets it. (ttnn's unary takes 32x32 tiles: tiny-tile cases keep the floor alone.)
        p_ref = None
        if th == 32:
            tt_y = ttnn.linear(a, raw_weight(device, K, N, pos), bias=kw.get("bias"), dtype=DT[odt],
                               compute_kernel_config=CKC(device))
            u = act if not isinstance(act, str) else ttnn.UnaryWithParam(getattr(U, amm.TRAIL_STRINGS[act][0]),
                                                                          *amm.TRAIL_STRINGS[act][1])
            tt_z = ttnn.unary_chain(tt_y, [u])
            p_ref = pcc(ttnn.to_torch(tt_z).float().reshape(1, 1, M, N), g)
            ttnn.deallocate(tt_y)
            ttnn.deallocate(tt_z)
            print(f"PAR {name} {plan_case} {odt} bias={int(b_t is not None)} ours {p_t:.6f} tt {p_ref:.6f}")
            assert p_t >= p_ref - PAR_MARGIN, f"{name} {plan_case} {odt}: PCC vs torch {p_t:.5f} < tt-metal's {p_ref:.5f}"
        floor = PCC_TORCH[odt] if p_ref is None else min(PCC_TORCH[odt], p_ref - PAR_MARGIN)
        assert p_t >= floor, f"{name} {plan_case} {odt}: PCC vs torch {p_t:.5f} ({info.get('mode')})"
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


@pytest.mark.parametrize("name", ["mish", "erf", "exp"])
def test_act_after_route(device, name):
    """NAT13: a UNARY op's two priced routes (fused, or the plan without it + ttnn.unary_chain over the grid): an
    expensive op on few output tiles per core (M 128, N 4096) may run after the call; either route is correct, the io
    record names the second; a forced plan always fuses"""
    act, golden, _ = act_of(name)
    M, K, N = 128, 4096, 4096
    torch.manual_seed(9)
    w_t = torch.randn(K, N) / math.sqrt(K)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    ref = golden(a_t.float() @ ttnn.to_torch(w).float())
    for plan in (None, "1D"):
        y = amm.linear(a, w, activation=act, plan=plan, compute_kernel_config=CKC(device))
        info = amm.last_info(w) or {}
        io = info.get("io") or []
        print(f"ACT_ROUTE {name} plan={plan} mode {info.get('mode')} io {io}")
        if plan is not None:
            assert not any("unary_chain" in s for s in io), io
        p = pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref)
        assert p >= 0.998, (name, plan, p)
        ttnn.deallocate(y)



@pytest.mark.parametrize("plan", [None, "1D", "2D"])
@pytest.mark.parametrize("name", ["exp", "erf", "mish", "hardswish", "mac_tss", "leaky_relu"])
def test_act_w16(device, name, plan):
    """NAT17 (head merge with NAT8): a UNARY op on a weight in 32x16 tiles (output in [32, 16] tiles: Dst faces 0-1 of
    each tile slot; tt-metal's whole-tile SFPU op runs on all four faces, faces 2-3 never packed): always fused (ttnn's
    unary_chain takes 32x32 tiles only, so the route after the call is not offered); vs torch"""
    act, golden, _ = act_of(name)
    M, K, N = 128, 1024, 2064
    torch.manual_seed(13)
    w_t = torch.randn(K, N) / math.sqrt(K)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((32, 16)))
    ref = golden(ttnn.to_torch(a).float() @ ttnn.to_torch(w).float())
    y = amm.linear(a, w, activation=act, plan=plan, compute_kernel_config=CKC(device))
    info = amm.last_info(w) or {}
    io = info.get("io") or []
    assert list(y.tile.tile_shape) == [32, 16], y.tile.tile_shape
    assert not any("unary_chain" in s for s in io), io
    p = pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref)
    print(f"ACT_W16 {name} plan={plan} mode {info.get('mode')} pcc {p:.6f}")
    assert p >= 0.998, (name, plan, p)
    ttnn.deallocate(y)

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


# NAT13: ops tt-metal's get_defines takes only with parameters (get_op_init_and_func_parameterized; float input), with
# one representative parameter set each (hw::unary_cycles prices another set of the same op at its dearest measured
# set), and the dedicated-kernel ops with parameters (unary_op_utils get_compute_kernel_path)
PARAM_OPS = {
    "FILL": (1.5,), "ROUND": (2.0,), "RELU_MAX": (1.0,), "RELU_MIN": (0.5,), "POWER": (2.5,), "POWER_ITERATIVE": (3.0,),
    "HEAVISIDE": (0.5,), "REMAINDER": (1.5,), "FMOD": (1.5,), "RDIV": (2.0, 0.0), "RSUB": (1.0,), "RPOW": (2.0,),
    "SUB_UNARY_SFPU": (1.5,), "ADD_UNARY_SFPU": (1.5,), "MUL_UNARY_SFPU": (1.5,), "DIV_UNARY_SFPU": (1.5,),
    "UNARY_NE": (0.5,), "UNARY_EQ": (0.5,), "UNARY_GT": (0.5,), "UNARY_LT": (0.5,), "UNARY_GE": (0.5,),
    "UNARY_LE": (0.5,), "PRELU_SFPU": (0.25,), "MAXIMUM": (0.5,), "MINIMUM": (0.5,), "CELU": (1.0,),
    "SOFTCAP": (30.0,), "POLYGAMMA": (1.0, 1.0), "HARDSHRINK": (0.5,), "SOFTSHRINK": (0.5,), "CLAMP_TSS": (-1.0, 1.0),
    "THRESHOLD": (0.5, 0.0), "ERFC": (0.0,), "ERF": (1.0,), "EXP": (0.0,), "LOG": (0.0,), "TANH": (1.0,),
    "WHERE_TSS": (2.0, -1.0), "MAC_TSS": (1.5, 0.25), "LOGIT": (1e-3,),
}

# NAT13: the dedicated-kernel ops' one-tile defines, mirrored from amm_unary.cpp dedicated_defines (used by the probe
# on a tree whose C++ predates them; test_dedicated_defines_mirror checks the mirror against the C++ builder)
_HARDSWISH_FUNC = (
    "MATH((_llk_math_eltwise_unary_sfpu_params_([]() { for (int d_ = 0; d_ < 8; d_++) { sfpi::vFloat x_ = "
    "sfpi::dst_reg[0]; sfpi::vFloat h_ = (x_ * sfpi::vConstFloatPrgm0) + sfpi::vConstFloatPrgm1; sfpi::dst_reg[0] = "
    "x_ * ckernel::sfpu::_relu_max_body_(h_, 1.0f); sfpi::dst_reg++; } }, i_, VectorMode::RC)));")


def _f32(x):
    return float(torch.tensor(x, dtype=torch.float32))


def _ded_chain(name, p):
    if name == "IDENTITY":
        return []
    if name == "MAC_TSS":
        return [("MUL_UNARY_SFPU", [p[0]]), ("ADD_UNARY_SFPU", [p[1]])]
    if name == "WHERE_TSS":
        d = float(torch.tensor(p[0], dtype=torch.float32) - torch.tensor(p[1], dtype=torch.float32))
        return [("UNARY_NE", [0.0]), ("MUL_UNARY_SFPU", [d]), ("ADD_UNARY_SFPU", [p[1]])]
    if name == "LOGSIGMOID":
        return [("NEG", []), ("SOFTPLUS", [1.0, 20.0]), ("NEG", [])]
    if name == "LOGIT":
        c = []
        if p and p[0] >= 0:
            e = torch.tensor(p[0], dtype=torch.float32)
            om = torch.tensor(1.0, dtype=torch.float32) - e
            c.append(("CLAMP_TSS", [float(torch.minimum(e, om)), float(torch.maximum(e, om))]))
        return c + [("RECIP", []), ("ADD_UNARY_SFPU", [-1.0]), ("LOG", []), ("NEG", [])]
    return None


def mirror_defines(op, u):
    """amm_unary.cpp's defines for a dedicated-kernel op u (None for any other op), from the C++ defines of its parts"""
    name = str(u.op_type).split(".")[-1]
    p = [_f32(x) for x in (getattr(u, "params", ()) or ())]
    if name == "HARDSWISH":
        d = {k: v for k, v in op.automatmul_act_defines(amm._unary_key(ttnn.UnaryWithParam(U.HARDSIGMOID)))}
        d["SFPU_OP_FUNC_ACTIVATION"] = _HARDSWISH_FUNC
        return d
    chain = _ded_chain(name, p)
    if chain is None:
        return None
    m, func = {}, ""
    for sub, sp in chain:
        d = {k: v for k, v in op.automatmul_act_defines(amm._unary_key(ttnn.UnaryWithParam(getattr(U, sub), *sp)))}
        func += d.pop("SFPU_OP_INIT_ACTIVATION") + " " + d.pop("SFPU_OP_FUNC_ACTIVATION") + " "
        m.update(d)
    m["SFPU_OP_INIT_ACTIVATION"] = ""
    m["SFPU_OP_FUNC_ACTIVATION"] = func
    m["AMM_MATH_ACT"] = "1"
    return m


def unary_ops():
    """every UnaryWithParam the probe takes: ttnn.linear's strings, the OTHER list, every UnaryOpType without a
    parameter that tt-metal's get_defines accepts, and PARAM_OPS (NAT13)"""
    ops = {}
    for s, (op, params) in amm.TRAIL_STRINGS.items():
        ops[op + ("" if not params else "_" + "_".join(str(p) for p in params))] = ttnn.UnaryWithParam(
            getattr(U, op), *params)
    for n, (mk, _, _) in OTHER.items():
        ops[n.upper()] = mk()
    for n, prm in PARAM_OPS.items():
        if hasattr(U, n):
            ops[n + "_" + "_".join(str(x) for x in prm)] = ttnn.UnaryWithParam(getattr(U, n), *prm)
    try:  # NAT13: TYPECAST's parameters are the input / output DataType values (float32 -> bfloat16)
        ops["TYPECAST_f32_bf16"] = ttnn.UnaryWithParam(U.TYPECAST, float(int(ttnn.float32.value)),
                                                       float(int(ttnn.bfloat16.value)))
    except Exception:  # noqa: BLE001
        pass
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
    new_cpp = hasattr(amm, "_UNARY_AFTER")  # (NAT13's C++ builds the dedicated-kernel ops' defines itself)
    for name, u in sorted(unary_ops().items()):
        if str(u.op_type).split(".")[-1] in getattr(amm, "_UNARY_AFTER", ("LGAMMA",)):
            print(f"UNARY_SKIP {name}: runs after the call (ttnn.unary_chain)")
            continue
        try:
            md = None if new_cpp else mirror_defines(op, u)
            d = list(md.items()) if md is not None else [tuple(x) for x in op.automatmul_act_defines(amm._unary_key(u))]
            if name.startswith("RDIV") and not any(k == "SFPU_OP_RDIV_INCLUDE" for k, _ in d):
                d += [("SFPU_OP_RDIV_INCLUDE", "1"), ("SFPU_OP_BINOP_WITH_SCALAR_INCLUDE", "1")]  # (NAT13: as amm_unary.cpp)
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
        # (NAT13: IDENTITY / an op with no SFPU work measures 0 to within the counter's resolution: recorded as 0)
        assert -2 < tile < 20000, (name, tile)
        tile = max(tile, 0.0)
        print(f"UNARY_CYC {amm._unary_key(u)} {op.automatmul_unary_name(amm._unary_key(u))} {tile:.1f} {call:.1f}")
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
    # NAT17 (NAT13-2): BANDS / ROWS write row pages (compute.cpp's untilize pass, astream_out)
    "bands": (32, 2048, 2048, "BANDS", False),
    "bands_raw": (64, 2048, 4096, "BANDS", True),
    "bands_ragged": (40, 1024, 1000, "BANDS", False),
    "bands_p2": (128, 2048, 4096, "P2c1k1", False),
    "bands_ks2": (32, 4096, 1024, "P1c1k2", False),
    "bands_spill": (64, 2560, 4160, "P1c1k1", False),
    "rows": (4096, 2560, 256, "ROWS", False),
    "rows_ragged": (4000, 1024, 200, "ROWS", False),
}


def test_rm_linear_ignores_untilize_out(device):
    """ttnn.linear ignores program_config.untilize_out (its MatmulParams take untilize_out false): amm.linear too"""
    M, K, N = 64, 1024, 1024
    torch.manual_seed(7)
    a = ttnn.from_torch(torch.randn(1, 1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = amm.prepare_weight(device, torch.randn(K, N) / 32, dtype=ttnn.bfloat8_b)
    assert amm.linear(a, w, program_config=_pc1d_untilize(device, M, N, K)).layout == ttnn.TILE_LAYOUT


def test_rm_w16_refused(device):
    """NAT17 (head merge with NAT8): a row-major output with a weight in 32x16 tiles is refused (the output is in
    [32, 16] tiles: the row-major pass takes 32x32 tiles, and ttnn's untilize of [32, 16] tiles is wrong on BH)"""
    M, K, N = 64, 1024, 1024
    torch.manual_seed(7)
    a = ttnn.from_torch(torch.randn(1, 1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = ttnn.from_torch(torch.randn(K, N) / 32, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((32, 16)))
    with pytest.raises(Exception, match="32x16"):
        amm.matmul(a, w, program_config=_pc1d_untilize(device, M, N, K))
    o = ttnn.from_torch(torch.zeros(1, 1, M, N), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with pytest.raises(Exception, match="32x16"):
        amm.matmul(a, w, output_tensor=o)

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
    io = info.get("io") or []
    if plan is not None:  # (a forced 1D / 2D plan: written row-major by the program)
        assert not any("to_layout" in s for s in io), io
    else:  # NAT13: the cheaper priced route, recorded (the tiled plan + to_layout when that prices lower)
        assert all("to_layout" not in s or "priced cheaper" in s for s in io), io
    ref = a_t.float() @ ttnn.to_torch(w if raw else ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b,
                                                                     layout=ttnn.TILE_LAYOUT)).float()
    p = pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref)
    assert p >= 0.999, (case, odt, out, p, info.get("mode"))


RM_NATW = {"m1024": (1024, 2560, 4096), "m512": (512, 2048, 2048), "m200": (200, 1024, 2048)}


@pytest.mark.parametrize("natw", ["1", "0"])
@pytest.mark.parametrize("epi", ["none", "bias_silu", "fp32", "l1"])
@pytest.mark.parametrize("case", list(RM_NATW))
def test_rm_natw(device, case, epi, natw):
    """NAT20: a row-major 2D output with an in-place interleaved weight (raw ttnn tensor, N % 256 == 0: strips with the
    output column map) is also planned with R2D's natural-column read (natw: whole row segments); debug hook 2D_NATW=0
    keeps the strips (one request per tile and datum row). Both correct, every epilogue / dtype / buffer"""
    from ttnn._experimental.automatmul import _debug

    M, K, N = RM_NATW[case]
    torch.manual_seed(11)
    w_t = torch.randn(K, N) / math.sqrt(K)
    a_t = torch.randn(1, 1, M, K) * 0.5
    b_t = torch.randn(N) * 0.1
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    kw = dict(program_config=_pc1d_untilize(device, M, N, K), plan="2D")
    if epi == "bias_silu":
        kw.update(bias=ttnn.from_torch(b_t.reshape(1, 1, 1, N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
                  activation="silu")
    if epi == "fp32":
        kw.update(dtype=ttnn.float32)
    if epi == "l1":
        kw.update(memory_config=ttnn.L1_MEMORY_CONFIG)
    with _debug.force(**{"2D_NATW": natw}):
        y = amm.matmul(a, w, **kw)
    assert y.layout == ttnn.ROW_MAJOR_LAYOUT
    io = (amm.last_info(w) or {}).get("io") or []
    assert not any("to_layout" in s for s in io), io
    ref = a_t.float() @ ttnn.to_torch(w).float()
    if epi == "bias_silu":
        ref = F.silu(ref + b_t.float())
    p = pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref)
    assert p >= 0.999, (case, epi, natw, p)


RM_EPI = {"2d": (256, 2048, 2048, "2D"), "1d": (128, 2048, 4096, "1D"), "bands": (32, 2048, 2048, "BANDS"),
          "bands_spill": (64, 2560, 4160, "P1c1k1"), "rows": (4096, 2560, 256, "ROWS")}
RM_ACT = {None: lambda x: x, "relu": torch.relu, "silu": torch.nn.functional.silu, "exp": torch.exp}


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("act", list(RM_ACT))
@pytest.mark.parametrize("case", list(RM_EPI))
def test_rm_bias_act(device, case, act, bias):
    """NAT19: the untilize fused into each family's final pack, with every epilogue form: none, the packer's ReLU, a
    pack-thread SFPU activation (silu), a math-thread one (exp: tt-metal's unary op), each with and without a bias"""
    M, K, N, plan = RM_EPI[case]
    torch.manual_seed(6)
    w_t = torch.randn(K, N) / math.sqrt(K)
    a_t = torch.randn(1, 1, M, K) * 0.5
    b_t = torch.randn(1, 1, 1, N) * 0.2 if bias else torch.zeros(1, 1, 1, N)
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    # (a bf8 weight: the unpacker holds its format when the untilize starts; Galaxy 295926)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    kw = dict(bias=ttnn.from_torch(b_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)) if bias else {}
    y = amm.matmul(a, w, program_config=_pc1d_untilize(device, M, N, K), activation=act, plan=plan, **kw)
    assert y.layout == ttnn.ROW_MAJOR_LAYOUT
    io = (amm.last_info(w) or {}).get("io") or []
    assert not any("to_layout" in s for s in io), io
    wq = ttnn.to_torch(ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).float()
    ref = RM_ACT[act](a_t.float() @ wq + b_t.float())
    p = pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref)
    assert p >= 0.999, (case, act, bias, p)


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
    amm.linear(a, w, bias=b, activation="exp", optional_output_tensor=out, plan=plan)
    info = amm.last_info(w) or {}
    io = info.get("io") or []
    if plan is not None:
        assert not any("copy" in s or "to_layout" in s for s in io), io
    else:  # NAT13: the cheaper priced route, recorded
        assert not any("to_layout" in s for s in io) or any("priced cheaper" in s for s in io), io
    p = pcc(ttnn.to_torch(out).float(), torch.exp(a_t.float() @ w_t.float() + b_t.float()))
    assert p >= 0.999, (case, p)


# (M, K, N, output dtype, output memory config: None interleaved DRAM / "l1" / "ws" L1 width-sharded): the cases tt-metal's
# 1D program takes with untilize_out, incl. the ones automatmul converts (sharded output, block-float out) (NAT13)
TT_RM_CASES = {"m32": (32, 1024, 2048, "bf16", None), "m256": (256, 1024, 2048, "bf16", None),
               "m32_fp32": (32, 1024, 2048, "fp32", None), "m32_l1": (32, 1024, 2048, "bf16", "l1"),
               "m32_ws": (32, 1024, 2048, "bf16", "ws"), "m32_bf8": (32, 1024, 2048, "bf8", None)}


@pytest.mark.parametrize("case", list(TT_RM_CASES))
def test_rm_tt_untilize_defect(device, case):
    """tt-metal's own untilize_out (its 1D config) on BH, for SUPPORT_MATRIX's tt defects table (printed, not gated)"""
    M, K, N, odt, mcs = TT_RM_CASES[case]
    torch.manual_seed(6)
    w_t = torch.randn(K, N) / math.sqrt(K)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    g = device.compute_with_storage_grid_size()
    mc = None
    if mcs == "l1":
        mc = ttnn.L1_MEMORY_CONFIG
    elif mcs == "ws":
        ncores = min(g.x * g.y, N // 32)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(
            ttnn.num_cores_to_corerangeset(ncores, g, True), (M, N // ncores), ttnn.ShardOrientation.ROW_MAJOR))
    try:
        y = ttnn.matmul(a, w, program_config=_pc1d_untilize(device, M, N, K), dtype=DT[odt], memory_config=mc)
        print(f"TT_UNTILIZE_PCC {case} {pcc(ttnn.to_torch(y).float().reshape(1, 1, M, N), a_t.float() @ w_t.float()):.5f} "
              f"layout {y.layout}")
    except Exception as e:  # noqa: BLE001
        print(f"TT_UNTILIZE_REFUSED {case} {str(e).splitlines()[0][:160]}")


# ---- NAT13: the dedicated-kernel ops (one-tile chains / HARDSWISH's pass / LGAMMA after the call) on controlled values
def _identity_weight(device, K=1024):
    key = (id(device), "I", K)
    if key not in _W:
        _W[key] = (torch.eye(K), amm.prepare_weight(device, torch.eye(K), dtype=ttnn.bfloat16, math_fidelity="HiFi4"))
    return _W[key]


def _values(lo, hi, M=256, K=1024, zeros=0.0, seed=11):
    torch.manual_seed(seed)
    x = (torch.rand(1, 1, M, K) * (hi - lo) + lo).bfloat16().float()
    if zeros:
        x[torch.rand_like(x) < zeros] = 0.0
    return x


def _ours_only(device, u, x, odt):
    _, w = _identity_weight(device, x.shape[-1])
    a = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.linear(a, w, activation=u, dtype=DT[odt], plan="2D")
    got = ttnn.to_torch(y).float().reshape(x.shape)
    ttnn.deallocate(y)
    ttnn.deallocate(a)
    return got


def _ours_and_tt(device, u, x, odt, tt_dt=ttnn.float32):
    """automatmul with u fused on the values x (identity weight: the fp32 Dst holds x exactly) and tt-metal's own
    ttnn.unary_chain of u on the same values (tt_dt: float32, or the output dtype for an op that runs after the call
    on our output), both as float tensors"""
    _, w = _identity_weight(device, x.shape[-1])
    a = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.linear(a, w, activation=u, dtype=DT[odt], plan="2D")
    info = dict(amm.last_info(w) or {})
    x32 = ttnn.from_torch(x, dtype=tt_dt, layout=ttnn.TILE_LAYOUT, device=device)
    t = ttnn.unary_chain(x32, [u])
    got, ref = ttnn.to_torch(y).float().reshape(x.shape), ttnn.to_torch(t).float().reshape(x.shape)
    for z in (y, a, x32, t):
        ttnn.deallocate(z)
    return got, ref, info


DED = {  # name: (UnaryWithParam, torch golden, value range, zero fraction)
    "hardswish": (lambda: ttnn.UnaryWithParam(U.HARDSWISH), F.hardswish, (-6.0, 6.0), 0.0),
    "logsigmoid": (lambda: ttnn.UnaryWithParam(U.LOGSIGMOID), F.logsigmoid, (-30.0, 30.0), 0.0),
    "mac_tss": (lambda: ttnn.UnaryWithParam(U.MAC_TSS, 1.5, 0.25), lambda x: x * 1.5 + 0.25, (-4.0, 4.0), 0.0),
    "where_tss": (lambda: ttnn.UnaryWithParam(U.WHERE_TSS, 2.0, -1.0),
                  lambda x: torch.where(x != 0, torch.tensor(2.0), torch.tensor(-1.0)), (-4.0, 4.0), 0.3),
    "logit_eps": (lambda: ttnn.UnaryWithParam(U.LOGIT, 1e-3), lambda x: torch.logit(x, 1e-3), (0.0, 1.0), 0.0),
    "logit": (lambda: ttnn.UnaryWithParam(U.LOGIT), torch.logit, (0.002, 0.998), 0.0),
    "identity": (lambda: ttnn.UnaryWithParam(U.IDENTITY), lambda x: x, (-4.0, 4.0), 0.0),
    "lgamma": (lambda: ttnn.UnaryWithParam(U.LGAMMA), torch.lgamma, (0.1, 8.0), 0.0),
}


@pytest.mark.parametrize("odt", ["bf16", "fp32"])
@pytest.mark.parametrize("name", list(DED))
def test_dedicated_ops(device, name, odt):
    """tt-metal's dedicated-kernel unary ops: fused (LGAMMA: after the call); ours vs torch no worse than tt-metal's own
    ttnn.unary_chain on the same values (max abs error, 1 % + one output rounding of slack); prints DED lines"""
    if not hasattr(amm, "_UNARY_AFTER"):
        pytest.skip("a tree before NAT13's dedicated-kernel ops")
    mk, golden, (lo, hi), zeros = DED[name]
    u = mk()
    x = _values(lo, hi, zeros=zeros)
    try:
        got, ref_tt, info = _ours_and_tt(device, u, x, odt, DT[odt] if name == "lgamma" else ttnn.float32)
    except RuntimeError as e:  # tt-metal's unary_chain refuses LOGIT without its eps (get_defines has no default form)
        if name != "logit" or "LOGIT" not in str(e):
            raise
        got, ref_tt, info = _ours_only(device, u, x, odt), None, dict(amm.last_info(_identity_weight(device)[1]) or {})
    io = info.get("io") or []
    if name == "lgamma":
        assert any("unary_chain" in s for s in io), io
    else:
        assert not any("unary_chain" in s for s in io), io
    g = golden(x.double()).float()
    ok = torch.isfinite(g)
    e_ours = float((got - g)[ok].abs().max())
    ulp = float(g[ok].abs().max()) * (2.0 ** -8 if odt == "bf16" else 2.0 ** -20)
    if ref_tt is None:  # (beyond tt-metal: its own op refuses this form; ours against torch alone)
        print(f"DED {name} {odt} max_err ours {e_ours:.3e} tt refused pcc ours {pcc(got, g):.6f}")
        # (LOGIT near x -> 1: log's error u / (1 - x) at 0.998, DESIGN §4; tt-metal's own LOGIT(eps) on the same range errs
        # 1.29e-5 in fp32, QB2 293494, so 4 x the max-magnitude bound; ours there 1.53e-5)
        assert e_ours <= 4 * ulp, (name, odt, e_ours)
        return
    e_tt = float((ref_tt - g)[ok].abs().max())
    print(f"DED {name} {odt} max_err ours {e_ours:.3e} tt {e_tt:.3e} pcc ours {pcc(got, g):.6f} tt {pcc(ref_tt, g):.6f}")
    assert e_ours <= 1.01 * e_tt + ulp, (name, odt, e_ours, e_tt)


def test_dedicated_defines_mirror(device):
    """the test's mirror of the dedicated-kernel ops' defines equals the C++ builder (the probe used it on job 292986)"""
    if not hasattr(amm, "_UNARY_AFTER"):
        pytest.skip("a tree before NAT13's dedicated-kernel ops")
    op = amm._op()
    for name, (mk, *_rest) in DED.items():
        u = mk()
        if name == "lgamma":
            with pytest.raises(Exception):
                op.automatmul_act_defines(amm._unary_key(u))
            continue
        if name.startswith("logit"):  # (the C++ builds the chain's scalars as fp32 since 293039; the mirror, which the
            continue                    # probe used for cycles only, takes bf16 bounds: the same instructions)
        m = mirror_defines(op, u)
        c = {k: v for k, v in op.automatmul_act_defines(amm._unary_key(u))}
        assert m == c, (name, m, c)


# ---- NAT13 (task 5): the in-kernel sin against tt-metal's own ttnn.sin on the same values
@pytest.mark.parametrize("odt", ["bf16", "fp32"])
@pytest.mark.parametrize("rng", [1.0, 10.0, 30.0, 100.0, 1000.0])
def test_sin_vs_ttnn_sin(device, rng, odt):
    """values uniform in [-rng, rng] (bf16), identity weight: automatmul's fused sin vs ttnn.sin (float32 input, the
    same values) vs torch (float64); prints SIN_CMP lines; parity: ours no worse than ttnn.sin (max abs error, 1 % +
    one output rounding)"""
    x = _values(-rng, rng, seed=int(rng))
    _, w = _identity_weight(device, x.shape[-1])
    a = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.linear(a, w, activation="sin", dtype=DT[odt], plan="2D")
    x32 = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    t32 = ttnn.sin(x32)
    tbf = ttnn.sin(a)
    g = torch.sin(x.double()).float()
    got = ttnn.to_torch(y).float().reshape(x.shape)
    r32 = ttnn.to_torch(t32).float().reshape(x.shape)
    rbf = ttnn.to_torch(tbf).float().reshape(x.shape)
    e = {k: float((v - g).abs().max()) for k, v in (("ours", got), ("tt32", r32), ("ttbf", rbf))}
    m = {k: float((v - g).abs().mean()) for k, v in (("ours", got), ("tt32", r32), ("ttbf", rbf))}
    print(f"SIN_CMP rng {rng:g} {odt} max_err ours {e['ours']:.3e} tt_fp32 {e['tt32']:.3e} tt_bf16 {e['ttbf']:.3e} "
          f"mean_err ours {m['ours']:.3e} tt_fp32 {m['tt32']:.3e} tt_bf16 {m['ttbf']:.3e} "
          f"pcc ours {pcc(got, g):.6f} tt_fp32 {pcc(r32, g):.6f}")
    for z in (y, a, x32, t32, tbf):
        ttnn.deallocate(z)
    ulp = 2.0 ** -8 if odt == "bf16" else 2.0 ** -20
    assert e["ours"] <= 1.01 * e["tt32"] + ulp, (rng, odt, e)


@pytest.mark.parametrize("raw", [False, True])
def test_rm_routes_priced(device, raw):
    """NAT13: a row-major output prices both routes (native 1D / 2D row-major; the best tiled plan + ttnn.to_layout) and
    runs the cheaper: a decode shape whose tiled pick is BANDS (il_head-like, wide N) and a prefill shape (2D), both
    correct, the route recorded in last_info io"""
    for M, K, N in ((32, 4096, 16384), (1024, 2048, 2048)):
        torch.manual_seed(8)
        w_t = torch.randn(K, N) / math.sqrt(K)
        a_t = torch.randn(1, 1, M, K) * 0.5
        a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        w = (ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device) if raw else
             amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2"))
        y = amm.matmul(a, w, program_config=_pc1d_untilize(device, M, N, K))
        assert y.layout == ttnn.ROW_MAJOR_LAYOUT
        info = amm.last_info(w) or {}
        print(f"RM_ROUTE M {M} K {K} N {N} raw {raw} mode {info.get('mode')} io {info.get('io')}")
        ref = a_t.float() @ ttnn.to_torch(ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).float()
        assert pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref) >= 0.999
