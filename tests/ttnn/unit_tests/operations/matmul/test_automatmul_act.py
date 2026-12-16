# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul fused activation epilogue: amm.matmul(x, w, activation=...) in every execution mode (BANDS Dst and
spill paths, column split, K split, row bands, tiny tiles; 2D with and without the partials reload; ROWS; the L1-sharded
GATHER and conversion paths), DRAM and L1 I/O, PCC against torch with the activation applied."""
import math
import os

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

GOLDEN = {
    None: lambda x: x,
    "relu": torch.relu,
    "silu": F.silu,
    "gelu": F.gelu,
    "gelu_approx": F.gelu,
    "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "sigmoid_approx": torch.sigmoid,
    "relu6": lambda x: torch.clamp(x, 0.0, 6.0),
    "hardsigmoid": F.hardsigmoid,
    "hardtanh": lambda x: torch.clamp(x, -1.0, 1.0),
}
# activations that move the output far from the plain matmul at this scale (std ~0.5): the result must be much closer
# to act(ref) than to ref, so a dropped activation cannot pass on PCC alone
DISCRIMINATING = {"relu", "silu", "gelu", "gelu_approx", "gelu_tanh", "sigmoid", "sigmoid_approx", "hardsigmoid"}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def check(got, ref, act, wdt, info):
    exp = GOLDEN[act](ref)
    p = pcc(got, exp)
    assert p >= PCC[wdt], f"{act}: PCC {p:.5f} < {PCC[wdt]} ({info})"
    if act in DISCRIMINATING:
        e_act = (got - exp).norm() / exp.norm()
        e_none = (got - ref).norm() / exp.norm()
        assert e_act < 0.5 * e_none, f"{act}: |out - act(ref)| {e_act:.4f} not << |out - ref| {e_none:.4f} ({info})"
    if act == "relu":
        assert float(got.min()) >= 0.0, f"relu output has negatives ({info})"


def width_mc(device, C, M, K, th):
    crs = ttnn.num_cores_to_corerangeset(C, device.compute_with_storage_grid_size(), True)
    Mt = -(-M // th)
    return ttnn.MemoryConfig(TM.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs, (Mt * th, -(-K // (32 * C)) * 32), RM))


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



def weight(device, K, N, wdt, fid):
    """one prepared weight per shape (the plan / program caches are keyed on the activation, so one weight serves
    every activation and checks that the keys keep them apart)"""
    key = (id(device), K, N, wdt, fid)
    if key not in _W:
        torch.manual_seed(0)
        w_t = torch.randn(K, N) / math.sqrt(K)
        _W[key] = (w_t, amm.prepare_weight(device, w_t, dtype=DTYPES[wdt], math_fidelity=fid))
    return _W[key]


def run(device, M, K, N, act, in_mc, out_mc=None, wdt="bf8", fid="HiFi2", th=32, plan=None, mode=None, calls=1):
    w_t, w = weight(device, K, N, wdt, fid)
    for i in range(calls):
        torch.manual_seed(1 + i)
        a_t = torch.randn(1, 1, M, K) * 0.5
        a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc,
                            tile=ttnn.Tile((th, 32)))
        y = amm.matmul(a, w, memory_config=out_mc, plan=plan, activation=act)
        assert list(y.shape) == [1, 1, M, N]
        info = dict(w.last_info or {})
        if mode is not None:
            assert info.get("mode") == mode, f"ran {info.get('mode')}, expected {mode}"
        got = ttnn.to_torch(y).float()
        check(got, a_t.float() @ w_t.float(), act, wdt, {k: info.get(k) for k in ("mode", "spill", "P", "cs", "ks")})
        ttnn.deallocate(y)
        ttnn.deallocate(a)
    return w


ACTS = ["relu", "silu", "gelu"]
IO = {"dram": (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG), "l1": (ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)}

# (M, K, N, plan, tile height, expected mode, what it covers)
INTERLEAVED = {
    "bands_dst": (1, 2560, 4160, None, 32, "BANDS"),  # Dst accumulation, one pack (no spill)
    "bands_tiny8": (8, 2560, 4160, None, 8, "BANDS"),  # 8-row tiles
    "bands_tiny16": (16, 2560, 1024, None, 16, "BANDS"),  # 16-row tiles
    "bands_spill": (64, 2560, 4160, "P1c1k1", 32, "BANDS"),  # fp32 partials in L1, copy-out
    "bands_p2": (128, 2560, 4160, 2, 32, "BANDS"),  # two row bands
    "bands_cs": (128, 2560, 4160, "P1c2k1", 32, "BANDS"),  # column split
    "bands_ks": (8, 8192, 2048, "P1c1k2", 32, "BANDS"),  # K split: band 0 adds band 1's partials, then the activation
    "2d": (256, 2560, 4160, "2D", 32, "2D"),  # several K blocks: partials reloaded in the last block
    "2d_1blk": (128, 256, 1024, "2D", 32, "2D"),  # one K block (no reload)
    "rows": (4096, 2560, 256, "ROWS", 32, "ROWS"),
}


@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("io", ["dram", "l1"])
@pytest.mark.parametrize("case", list(INTERLEAVED))
def test_act_interleaved(device, case, io, act):
    M, K, N, plan, th, mode = INTERLEAVED[case]
    in_mc, out_mc = IO[io]
    run(device, M, K, N, act, in_mc, out_mc, th=th, plan=plan, mode=mode)


# sharded L1 input (C cores along K) -> GATHER; L1-interleaved decode -> GATHER (pull-relay removed 2026-11-18); M = 512 -> conversion + 2D
SHARDED = {
    "gather": (32, 2560, 4160, 8, None, 32, "L1S_GATHER"),
    "gather_tiny": (8, 2560, 4160, 8, None, 8, "L1S_GATHER"),
    "gather_ks": (1, 2560, 256, 8, "gather:ks=2", 16, "L1S_GATHER"),
    "gather_mid": (128, 4096, 2048, 16, "gather", 32, "L1S_GATHER"),
    "fallback_2d": (512, 2560, 2048, 8, None, 32, None),
}


@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("out", ["dram", "l1_width"])
@pytest.mark.parametrize("case", list(SHARDED))
def test_act_sharded(device, case, out, act):
    M, K, N, C, plan, th, mode = SHARDED[case]
    out_mc = ttnn.DRAM_MEMORY_CONFIG if out == "dram" else ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
    run(device, M, K, N, act, width_mc(device, C, M, K, th), out_mc, th=th, plan=plan, mode=mode)


@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("out", ["dram", "l1"])
def test_act_gather_interleaved(device, out, act):
    """L1-interleaved decode input through the GATHER program"""
    out_mc = ttnn.DRAM_MEMORY_CONFIG if out == "dram" else ttnn.L1_MEMORY_CONFIG
    run(device, 1, 2560, 1024, act, ttnn.L1_MEMORY_CONFIG, out_mc, plan="gather", mode="L1S_GATHER")


@pytest.mark.parametrize("act", ["gelu_approx", "gelu_tanh", "tanh", "sigmoid", "sigmoid_approx", "relu6",
                                 "hardsigmoid", "hardtanh"])
@pytest.mark.parametrize("case", ["bands_dst", "bands_spill", "2d"])
def test_act_other_ops(device, case, act):
    M, K, N, plan, th, mode = INTERLEAVED[case]
    run(device, M, K, N, act, ttnn.DRAM_MEMORY_CONFIG, th=th, plan=plan, mode=mode)


@pytest.mark.parametrize("wdt, fid", [("bf16", "HiFi4"), ("bf4", "LoFi")])
@pytest.mark.parametrize("M", [1, 1024])
def test_act_precisions(device, M, wdt, fid):
    run(device, M, 2560, 4160, "silu", ttnn.DRAM_MEMORY_CONFIG, wdt=wdt, fid=fid)


def test_act_forms_and_cache(device):
    """string, ttnn.UnaryOpType and ttnn.UnaryWithParam give the same program; None / activation alternate on one
    weight (plan and program caches keyed on the activation) and every call is right; plans with an activation are
    priced (never cheaper than without)."""
    M, K, N = 32, 2560, 4160
    for act in [None, "silu", ttnn.UnaryOpType.SILU, ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU), None, "relu",
                ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 1.0), None]:
        name = act if act is None or isinstance(act, str) else ("gelu_approx" if "GELU" in str(act) else "silu")
        w_t, w = weight(device, K, N, "bf8", "HiFi2")
        torch.manual_seed(5)
        a_t = torch.randn(1, 1, M, K) * 0.5
        a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        y = amm.matmul(a, w, activation=act)
        check(ttnn.to_torch(y).float(), a_t.float() @ w_t.float(), name, "bf8", "forms")
        ttnn.deallocate(y)
        ttnn.deallocate(a)
    for M_ in (1, 128, 1024):
        w.act = None
        p0, _ = w.plan(M_)
        w.act = "gelu"
        p1, _ = w.plan(M_)
        w.act = None
        assert p1.t_us >= p0.t_us * 0.999, (M_, p0.t_us, p1.t_us)


def test_act_unsupported(device):
    _, w = weight(device, 2560, 4160, "bf8", "HiFi2")
    a = ttnn.from_torch(torch.randn(1, 1, 32, 2560), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    # (USE, DESIGN.md §2.40: "exp" and ttnn.linear's other unfused strings run after the call; an unknown name raises)
    with pytest.raises(ValueError, match="not supported|cannot be fused"):
        amm.matmul(a, w, activation="not_an_activation")


def test_act_sfpu_cycles(device):
    """Measures the SFPU cycles per output tile of the epilogue (kernels/act_probe.cpp: pack-thread SFPU on 8 fp32 Dst
    tiles, RISC wall clock = AICLK cycles, two pass counts differenced), whole tiles and faces 0-1 (AMM_ACT_HALF), and
    prints them (the source of the C++ hw::act_ab table); checks they are plausible."""
    op = amm._op()
    acts = [None, "silu", "gelu", "gelu_approx", "gelu_tanh", ("GELU_TANH", 1, 0, 0), "tanh", ("TANH", 1, 0, 0),
            "sigmoid", "sigmoid_approx", "relu6", "hardsigmoid", "hardtanh"]
    res = {}
    for act in acts:
        for half in (False, True):
            if half and not op.automatmul_act_half(amm._act_arg(act), 1, 32):
                continue
            cyc = [probe_cycles(device, act, R, half) for R in (8, 264)]
            res[(act, half)] = (cyc[1] - cyc[0]) / (256 * 8)
    base = res.pop((None, False))
    for (act, half), c in res.items():
        print(f"ACT_CYC {act}{' half' if half else ''}: {c - base:.1f} cycles/tile (pass overhead {base:.1f})")
        assert 1 < c < 5000, (act, c)


def act_defines(act, half=False):
    """the compute-kernel defines of an activation (a name or a key tuple; the C++ op's hw::act_defines); half: True
    (faces 0-1, 16 rows) or the rows covered"""
    return amm._op().automatmul_act_defines(amm._act_arg(act), 16 if half is True else int(half))


def probe_cycles(device, act, R, half=False):
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(32, 256), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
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
    ck = ttnn.KernelDescriptor(
        kernel_source=os.path.join(amm.KDIR, "act_probe.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core,
        compile_time_args=[R],
        defines=[d for d in act_defines(act, half) if d[0] != "AMM_PACK_RELU"],
        runtime_args=ttnn.RuntimeArgs(),
        config=cc,
    )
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
