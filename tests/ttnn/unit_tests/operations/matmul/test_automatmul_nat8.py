# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""NAT8 (NAT6-2, 2026-12-18; DESIGN.md §2.73): a weight in 32x16 tiles (ttnn.Tile((32, 16))) read natively by the 1D
and 2D programs, as tt-metal's matmul takes it: the output in [32, 16] tiles, every call checked against torch (PCC of the
operands as stored) and, where tt-metal serves the same call, against ttnn.matmul / ttnn.linear's own result.

Covered: weight dtypes (bf16 / bf8 / bf4 / fp32), fidelities, M (one tile, odd, prefill), K (one block to many, the
partials' spill in 32x16 tiles, a bf16 Dst), N (one 16-wide tile, N % 32 == 16, wide), weight placements (DRAM
interleaved, DRAM WIDTH_SHARDED, L1 interleaved / WIDTH_SHARDED), activation and output dtypes, fused activations
(the packer's ReLU, the bf16-grade forms on Dst faces 0-1, tt-metal's whole-tile forms), output_tensor in place,
output_tile, transpose_a, in0_column_offset, batch folding; the same values as a prepared (32x32 strip) weight; and
a fused [1, N] bias in 32x16 tiles; the refusals (another bias, transpose_b, batched, L1-sharded I/O, tiny-tile
input, a forced BANDS / ROWS plan)."""
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
TM = ttnn.TensorMemoryLayout
BT = ttnn.BufferType
RM = ttnn.ShardOrientation.ROW_MAJOR
T16 = (32, 16)
WDT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "fp32": ttnn.float32}
ACT = {None: lambda x: x, "relu": torch.relu, "silu": torch.nn.functional.silu, "gelu": torch.nn.functional.gelu,
       "selu": torch.nn.functional.selu}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def smc(layout, bt, grid, shape):
    return ttnn.MemoryConfig(layout, bt, ttnn.ShardSpec(grid, tuple(shape), RM))


def w16(device, K, N, dt="bf16", mc=None, seed=0, lead=()):
    """a [K, N] weight in 32x16 tiles and its values as stored"""
    torch.manual_seed(seed)
    w_t = torch.randn(*lead, K, N) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=WDT[dt], layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile(T16),
                        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
    return w, ttnn.to_torch(w).float()


def act_in(device, shape, dt=ttnn.bfloat16, mc=None, seed=1, scale=0.5):
    torch.manual_seed(seed)
    a = ttnn.from_torch(torch.randn(*shape) * scale, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
    return a, ttnn.to_torch(a).float()


def check16(cell, y, ref, w=None, floor=0.999, tt_out=None, modes=("1D", "2D")):
    """the output in [32, 16] tiles, PCC vs torch >= floor (and not below tt-metal's own result by more than 1e-4)"""
    assert list(y.tile.tile_shape) == [32, 16], f"{cell}: output tile {list(y.tile.tile_shape)}"
    got = ttnn.to_torch(y).float().reshape(ref.shape)
    p = pcc(got, ref)
    assert p >= floor, f"{cell}: PCC {p:.6f} < {floor}"
    if tt_out is not None:
        pt = pcc(ttnn.to_torch(tt_out).float().reshape(ref.shape), ref)
        assert p >= pt - 1e-4, f"{cell}: PCC {p:.6f} below tt-metal's {pt:.6f}"
    if w is not None:
        li = amm.last_info(w) or {}
        assert li.get("mode") in modes, f"{cell}: mode {li.get('mode')}"
        conv = [e for e in (li.get("io") or []) if "view)" not in e]  # (a batch fold is a view, not a conversion)
        assert not conv, f"{cell}: a conversion ran: {conv}"
    return p


def ckc(device, fid=ttnn.MathFidelity.HiFi2, dst32=True, approx=True):
    return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=fid, fp32_dest_acc_en=dst32,
                                                  packer_l1_acc=True, math_approx_mode=approx)


FLOOR = {"bf16": 0.9995, "bf8": 0.999, "bf4": 0.999, "fp32": 0.9995}


@pytest.mark.parametrize("wdt", ["bf16", "bf8", "bf4", "fp32"])
@pytest.mark.parametrize("M, K, N", [(32, 1024, 1024), (128, 2048, 1040), (512, 1024, 2048), (40, 256, 16)])
def test_w16_dtypes_shapes(device, wdt, M, K, N):
    """every weight dtype, M / K / N incl. one 16-wide tile and N % 32 == 16, vs torch and vs ttnn.matmul"""
    w, wq = w16(device, K, N, wdt)
    a, aq = act_in(device, (1, 1, M, K))
    y = amm.matmul(a, w)
    yt = ttnn.matmul(a, w)
    check16(f"{wdt}_m{M}_k{K}_n{N}", y, aq @ wq, w, FLOOR[wdt], yt)


@pytest.mark.parametrize("fid", ["LoFi", "HiFi2", "HiFi4"])
def test_w16_fidelity(device, fid):
    w, wq = w16(device, 2048, 1024, "bf8")
    a, aq = act_in(device, (1, 1, 256, 2048))
    y = amm.matmul(a, w, math_fidelity=fid)
    check16(f"fid_{fid}", y, aq @ wq, w, 0.995 if fid == "LoFi" else 0.999)


@pytest.mark.parametrize("K", [4096, 8192])
@pytest.mark.parametrize("dst32", [True, False])
def test_w16_spill(device, K, dst32):
    """many K blocks: the partials packed / L1-accumulated / reloaded in 32x16 tiles; fp32 and bf16 Dst"""
    w, wq = w16(device, K, 1536, "bf8")
    a, aq = act_in(device, (1, 1, 256, K))
    y = amm.matmul(a, w, compute_kernel_config=ckc(device, dst32=dst32))
    yt = ttnn.matmul(a, w, compute_kernel_config=ckc(device, dst32=dst32))
    check16(f"spill_k{K}_d{int(dst32)}", y, aq @ wq, w, 0.999, yt)


def _placements(device, K, N):
    g = device.compute_with_storage_grid_size()
    return {
        "dram_il": ttnn.DRAM_MEMORY_CONFIG,
        "dram_ws": smc(TM.WIDTH_SHARDED, BT.DRAM, crs(0, 0, 7, 0), (K, N // 8)),
        "l1_il": ttnn.L1_MEMORY_CONFIG,
        "l1_ws": smc(TM.WIDTH_SHARDED, BT.L1, crs(0, 0, g.x - 1, 0), (K, N // g.x)),
    }


@pytest.mark.parametrize("place", ["dram_il", "dram_ws", "l1_il", "l1_ws"])
def test_w16_placements(device, place):
    """the weight read in place tile by tile through its TensorAccessor wherever it lies (no conversion)"""
    g = device.compute_with_storage_grid_size()
    K, N = 512, 16 * 8 * g.x  # N splits into whole 32x16 tiles over 8 banks / a grid row
    w, wq = w16(device, K, N, "bf8", mc=_placements(device, K, N)[place])
    a, aq = act_in(device, (1, 1, 128, K))
    y = amm.matmul(a, w)
    check16(f"place_{place}", y, aq @ wq, w, 0.999)


@pytest.mark.parametrize("idt", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32])
@pytest.mark.parametrize("odt", [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_w16_io_dtypes(device, idt, odt):
    """activation dtypes unpacked as given, every output dtype packed natively in [32, 16] tiles (bf8 / bf4: 544 / 288 B
    pages at the DRAM-aligned 576 / 320 B stride in the banks, amm_out_r1.h PS; exabox 292041 before: wrong)"""
    w, wq = w16(device, 1024, 1024, "bf16")
    a, aq = act_in(device, (1, 1, 96, 1024), dt=idt)
    # NAT15 (DESIGN.md 2.75): bf8 / bf4 outputs served again (the fence's 64 B-aligned reads, AMM_OW_A64); each call
    # repeated: a landing 32 B off clobbered other tiles' exponents depending on timing (Galaxy 292436, QB2 292611)
    ys = [amm.matmul(a, w, dtype=odt) for _ in range(4)]
    assert all(y.dtype == odt for y in ys)
    floor = 0.98 if odt == ttnn.bfloat4_b else 0.999  # (bf4 rounding: tt-metal's own result 0.9844, 292611)
    yt = ttnn.matmul(a, w, dtype=odt)
    for y in ys:
        check16(f"io_{idt}_{odt}", y, aq @ wq, w, floor, yt)
    y0 = ttnn.to_torch(ys[0]).float()
    assert all(torch.equal(y0, ttnn.to_torch(y).float()) for y in ys[1:]), "repeated calls differ"


@pytest.mark.parametrize("act", ["relu", "silu", "gelu", "selu"])
@pytest.mark.parametrize("approx", [True, False])
def test_w16_activation(device, act, approx):
    """the fused epilogue on [32, 16] output tiles (Dst faces 0-1): the packer's ReLU, the bf16-grade forms on 16 rows
    of faces 0-1 (act_half), tt-metal's own whole-tile forms (math_approx_mode=False, selu); vs torch. (ttnn.linear
    refuses these calls: its activation runs as a trailing unary_chain, which takes 32x32 tiles only, exabox 292041.)"""
    w, wq = w16(device, 1024, 2048, "bf16")
    a, aq = act_in(device, (1, 1, 128, 1024))
    k = ckc(device, approx=approx)
    y = amm.linear(a, w, activation=act, compute_kernel_config=k)
    check16(f"act_{act}_{approx}", y, ACT[act](aq @ wq), w, 0.999)


def test_w16_output_tensor_in_place(device):
    """a preallocated [32, 16]-tile output written in place (no copy)"""
    w, wq = w16(device, 1024, 1024, "bf8")
    a, aq = act_in(device, (1, 1, 64, 1024))
    out = ttnn.from_torch(torch.zeros(1, 1, 64, 1024), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                          tile=ttnn.Tile(T16))
    y = amm.matmul(a, w, optional_output_tensor=out)
    assert y.buffer_address() == out.buffer_address()
    check16("out_inplace", out, aq @ wq, w, 0.999)
    # output_tile: the weight's [32, 16]; [32, 32] is not tt-metal's output tile for this weight
    y2 = amm.matmul(a, w, output_tile=ttnn.Tile(T16))
    check16("output_tile", y2, aq @ wq, w, 0.999)
    with pytest.raises(ValueError):
        amm.matmul(a, w, output_tile=ttnn.Tile((32, 32)))
    bad = ttnn.from_torch(torch.zeros(1, 1, 64, 1024), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(ValueError):
        amm.matmul(a, w, optional_output_tensor=bad)


@pytest.mark.parametrize("plan", [None, "1D", "2D"])
def test_w16_batch_fold_transpose_a_coff(device, plan):
    """input batches folded into M; in0_column_offset; transpose_a (NAT15, DESIGN.md 2.75: the in0 transpose pass
    reprograms the pack MOP between its 4-face in0 tiles and the 2-face partials, AMM_TR_TDIM)"""
    w, wq = w16(device, 512, 768, "bf16")
    a, aq = act_in(device, (3, 64, 512))
    check16("fold", amm.matmul(a, w), aq @ wq, w, 0.9995)
    kw = {"plan": plan} if plan else {}
    for M in (96, 256):
        at, atq = act_in(device, (1, 1, 512, M))
        try:
            yt = amm.matmul(at, w, transpose_a=True, **kw)
        except ValueError as e:  # no configuration of this family
            pytest.skip(f"no {plan} config: {e}")
        check16(f"tra_m{M}_{plan}", yt, atq.transpose(-1, -2) @ wq, w, 0.9995, modes=(plan,) if plan else ("1D", "2D"))
    ac, acq = act_in(device, (1, 1, 64, 512 + 256))
    check16("coff", amm.linear(ac, w, in0_column_offset=128), acq[..., 128:640] @ wq, w, 0.9995)


def test_w16_same_as_prepared(device):
    """the same values as a prepared (32x32 strips) weight: both results agree with torch and with each other"""
    w, wq = w16(device, 2048, 2048, "bf16")
    wp = amm.prepare_weight(device, wq, dtype=ttnn.bfloat16, math_fidelity="HiFi2")
    a, aq = act_in(device, (1, 1, 256, 2048))
    y16 = amm.matmul(a, w, math_fidelity="HiFi2")
    yp = amm.matmul(a, wp)
    ref = aq @ wq
    check16("vs_prepared", y16, ref, w, 0.9995)
    assert pcc(ttnn.to_torch(y16).float().reshape(ref.shape), ttnn.to_torch(yp).float().reshape(ref.shape)) > 0.9999


@pytest.mark.parametrize("plan", ["1D", "2D"])
@pytest.mark.parametrize("M, K, N", [(32, 4096, 4096), (256, 2048, 1040), (1024, 2048, 2048)])
def test_w16_forced(device, plan, M, K, N):
    """both programs that take 32x16 tiles, forced, at decode / mid / prefill M (the planner picks between them)"""
    w, wq = w16(device, K, N, "bf8")
    a, aq = act_in(device, (1, 1, M, K))
    try:
        y = amm.matmul(a, w, plan=plan)
    except ValueError as e:  # no configuration of this family fits the shape (e.g. 1D's slices at large M)
        pytest.skip(f"no {plan} config: {e}")
    check16(f"forced_{plan}_m{M}", y, aq @ wq, w, 0.999, modes=(plan,))


@pytest.mark.parametrize("plan", ["1D", "2D"])
@pytest.mark.parametrize("odt", [ttnn.bfloat8_b, ttnn.bfloat4_b])
@pytest.mark.parametrize("idt", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32])
@pytest.mark.parametrize("fence", ["pick", "0"])
@pytest.mark.parametrize("M", [96, 128])
def test_w16_bfp_out_forced(device, plan, odt, idt, fence, M):
    """block-float outputs in [32, 16] tiles through both programs and both 1D fences (fence-early lands its reads in the
    out CB's 544 / 288 B slots; FENCE_EARLY=0 the flush-first finish()), repeated: each call vs torch and tt-metal, all
    calls identical (NAT15, DESIGN.md 2.75, section 4 NAT8-2)"""
    from ttnn._experimental.automatmul import _debug
    import contextlib

    w, wq = w16(device, 1024 if M == 96 else 2048, 1024 if M == 96 else 1040, "bf16" if M == 96 else "bf8")
    a, aq = act_in(device, (1, 1, M, w.shape[-2]), dt=idt)
    ctx = _debug.force(FENCE_EARLY="0") if fence == "0" else contextlib.nullcontext()
    with ctx:
        try:
            ys = [amm.matmul(a, w, dtype=odt, plan=plan) for _ in range(6)]
        except ValueError as e:
            pytest.skip(f"no {plan} config: {e}")
    yt = ttnn.matmul(a, w, dtype=odt)
    floor = 0.98 if odt == ttnn.bfloat4_b else 0.999
    for y in ys:
        check16(f"bfp_{plan}_{odt}_{idt}_{fence}_m{M}", y, aq @ wq, w, floor, yt, modes=(plan,))
    y0 = ttnn.to_torch(ys[0]).float()
    assert all(torch.equal(y0, ttnn.to_torch(y).float()) for y in ys[1:]), "repeated calls differ"


def test_w16_planning(device):
    """1D / 2D only (BANDS / ROWS / a band count refused); planning <= 100 ms per signature"""
    w, _ = w16(device, 4096, 4096, "bf8")
    a, _ = act_in(device, (1, 1, 512, 4096))
    for p in ("BANDS", "ROWS", 2):
        with pytest.raises(ValueError):
            amm.matmul(a, w, plan=p)
    for M in (32, 96, 1024, 4096):
        a2, _ = act_in(device, (1, 1, M, 4096))
        amm.matmul(a2, w)
    s = amm.stats(device)
    assert s["plan_max_ns"] <= 100e6, f"planning {s['plan_max_ns'] / 1e6:.1f} ms"


@pytest.mark.parametrize("plan", [None, "1D", "2D"])
@pytest.mark.parametrize("act", [None, "silu"])
@pytest.mark.parametrize("bdt", [ttnn.bfloat16, ttnn.float32])
def test_w16_bias(device, plan, act, bdt):
    """a [1, N] row bias in the output's [32, 16] tiles, fused (its pages line up with the output columns), before the
    activation; vs torch and vs ttnn.linear on the same tensors"""
    w, wq = w16(device, 1024, 1040, "bf8")
    a, aq = act_in(device, (1, 1, 128, 1024))
    torch.manual_seed(7)
    b = ttnn.from_torch(torch.randn(1, 1040) * 0.5, dtype=bdt, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile(T16))
    bq = ttnn.to_torch(b).float().reshape(-1)[:1040]
    y = amm.linear(a, w, bias=b, activation=act, plan=plan)
    ref = ACT[act](aq @ wq + bq)
    check16(f"bias_{plan}_{act}_{bdt}", y, ref, w, 0.999, modes=(plan,) if plan else ("1D", "2D"))


def test_w16_refusals(device):
    """configurations not served with 32x16 weight tiles raise ValueError before any device work (DESIGN.md 2.73)"""
    w, _ = w16(device, 512, 512, "bf16")
    a, _ = act_in(device, (1, 1, 64, 512))
    b = ttnn.from_torch(torch.randn(1, 512), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(ValueError):  # a bias in 32x32 tiles (ttnn's add after would refuse the [32, 16] output)
        amm.linear(a, w, bias=b)
    b8 = ttnn.from_torch(torch.randn(1, 512), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                         tile=ttnn.Tile(T16))
    with pytest.raises(ValueError):  # a block-float bias in 32x16 tiles
        amm.linear(a, w, bias=b8)
    wt, _ = w16(device, 512, 512, "bf16")
    with pytest.raises(ValueError):
        amm.matmul(a, wt, transpose_b=True)
    wb, _ = w16(device, 512, 512, "bf16", lead=(4,))
    ab, _ = act_in(device, (4, 64, 512))
    with pytest.raises(ValueError):
        amm.matmul(ab, wb)
    a16 = ttnn.from_torch(torch.randn(1, 1, 16, 512), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                          tile=ttnn.Tile((16, 32)))  # (the 1D / 2D programs read 32-row activation tiles)
    with pytest.raises(ValueError):
        amm.matmul(a16, w)
    with pytest.raises(ValueError):
        amm.matmul(a, w, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
