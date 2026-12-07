# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 generic_ops with exact fp32 sums: the MoE router scores and the row sum of squares.

Router: logits x . g (x bf16 [1, H, R, d], gate fp32 [H, d, E]) on the matrix unit at fp32 accuracy, then sigmoid and
the expert bias. Plain split-bf16 matmuls are not fp32: the matrix unit sums each lane of 8 consecutive k after
aligning every product to the lane's largest exponent sum and keeps only 10 fractional bits of it; only the lane sums'
adds into the fp32 dest round at 23 bits. LoFi multiplies 5 bits of SrcA (in1) by 7 bits of SrcB (in0).

Block fixed point makes every lane exact: x is split into bf16 pieces on per-row grids of WX bits (|piece| <=
2^(WX-1) grid steps), the gate into pieces on per-(k group, expert) grids of WG bits, WX + WG <= 12, WX <= 7, WG <= 5.
A product of pieces is then a multiple of Gx * Gg and the lane's largest exponent sum is at most log2(Gx Gg) + WX + WG
- 2 <= log2(Gx Gg) + 10, so no product loses a bit in its lane. The logits are the sum over piece pairs (i, j) with
WX i + WG j <= DEPTH (smaller pairs are below fp32's resolution), all in one LoFi matmul over the pairs' K blocks with
fp32 dest accumulation: only the fp32 summation order differs from an fp32 reference (max error ~1e-7 of sum |x g|).

x pieces in the kernel: P = 2^floor(log2 max_k |x|) per row (exponent bits of the row max), K_0 = 1.5 * 2^23 * G_0 with
G_0 = P * 2^(2 - WX); piece_i = (r_i + K_i) - K_i rounds r_i to the grid G_i = G_0 * 2^(-WX i) (fp32 adds), r_{i+1} =
r_i - piece_i exactly. Gate pieces once on the host (float64, exact).
"""

from __future__ import annotations

import os
import zlib

import torch

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan

WX, WG, DEPTH, GROUP = 7, 5, 30, 8  # x / gate piece bits, pair depth (19 pairs), gate grid group along k
EXPERT_TILES = 4  # expert tiles per unit (gate pieces resident per core)
X_CB, K_CB, G_CB, XP_CB, B_CB, M_CB, S_CB, O_CB, O2_CB = 0, 1, 2, 3, 4, 5, 6, 16, 17
F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
_PROGRAMS: dict[tuple, tuple] = {}


def _pairs() -> list[tuple[int, int]]:
    """Piece pairs (i, j) with WX i + WG j <= DEPTH, smallest first (their sums round at their own magnitude)."""
    prs = [(i, j) for i in range(DEPTH // WX + 1) for j in range(DEPTH // WG + 1) if WX * i + WG * j <= DEPTH]
    return sorted(prs, key=lambda p: (-(WX * p[0] + WG * p[1]), p))


def split_gate_host(g: torch.Tensor, n: int) -> list[torch.Tensor]:
    """g [H, d, E] -> n float64 pieces (each exactly bf16) on per-(head, k group, expert) grids of WG bits."""
    h, d, e = g.shape
    r = g.double().reshape(h, d // GROUP, GROUP, e)
    m = r.abs().amax(2, keepdim=True)
    _, ex = torch.frexp(m)  # m = f * 2^ex, f in [0.5, 1): P = 2^(ex - 1)
    p = torch.where(m > 0, torch.ldexp(torch.ones_like(m), ex - 1), torch.zeros_like(m))
    pieces = []
    for j in range(n):
        gj = p * 2.0 ** (2 - WG - WG * j)
        safe = torch.where(gj > 0, gj, torch.ones_like(gj))
        q = torch.where(gj > 0, torch.round(r / safe) * safe, torch.zeros_like(r))
        pieces.append(q.reshape(h, d, e))
        r = r - q
    return pieces


def gate_pieces(gate: ttnn.Tensor) -> ttnn.Tensor:
    """The gate [H, d, E] fp32 (per device) as the kernel's bf16 pieces [H * NG * d, E] (row (h * NG + j) * d + k);
    reads the gate to the host once (preparation, not inside a forward)."""
    ng = max(j for _, j in _pairs()) + 1
    mesh = gate.device()
    parts = []
    for t in ttnn.get_device_tensors(gate):
        g = ttnn.to_torch(t).float()
        g = g.reshape(-1, g.shape[-2], g.shape[-1])
        parts.append(torch.stack(split_gate_host(g, ng), 1).reshape(-1, g.shape[-1]).bfloat16())  # [H * ng * d, E]
    return ttnn.from_torch(torch.cat(parts, 0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip


def router_scores(
    x_heads: ttnn.Tensor, gate_pieces_: ttnn.Tensor, bias: ttnn.Tensor
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """x_heads [1, H, R, d] bf16, gate_pieces(gate), bias [1, H, 1, E] fp32 TILE -> (sigmoid(x . g), sigmoid(x . g) +
    bias), both [1, H, R, E] fp32 (mhc_kernels/*_router_fpu.cpp)."""
    prs = _pairs()
    nx, ng = max(i for i, _ in prs) + 1, max(j for _, j in prs) + 1
    _, h, r, d = x_heads.shape
    e = bias.shape[-1]
    rp = x_heads.padded_shape[2]
    dt, et, rt = d // TILE, e // TILE, rp // TILE
    eg = EXPERT_TILES
    assert et % eg == 0, (et, eg)
    neg = et // eg
    device = x_heads.device()
    mk = lambda: ttnn.allocate_tensor_on_device(ttnn.Shape([1, h, r, e]), ttnn.float32, ttnn.TILE_LAYOUT, device,  # noqa: E731
                                                ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    out, out2 = mk(), mk()
    io = [x_heads, gate_pieces_, bias, out, out2]
    key = (id(device), h, rp, d, e)
    hit = _PROGRAMS.get(key)
    if hit is None:
        total = h * neg * rt
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(total, grid)
        ncores = min(total, grid.x * grid.y)
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
        reader_ct = [X_CB, G_CB, B_CB] + acc(x_heads) + acc(gate_pieces_) + acc(bias)
        writer_ct = [O_CB] + acc(out) + acc(out2)
        wd = [("RF_TOTAL", str(total)), ("RF_NCORES", str(ncores)), ("RF_GRID_Y", str(grid.y)), ("RF_DT", str(dt)),
              ("RF_ET", str(et)), ("RF_RT", str(rt)), ("RF_EG", str(eg)), ("RF_GR", "1"), ("RF_NEG", str(neg)),
              ("RF_NG", str(ng)), ("RF_NX", str(nx)), ("RF_WX", str(WX)),
              ("RF_PAIRS", ",".join(str((i << 8) | j) for i, j in prs))]  # fmt: skip

        def cb(index, tiles, dtype, page):
            return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])  # fmt: skip

        cbs = [cb(X_CB, 2 * dt, ttnn.bfloat16, BF16_TILE), cb(K_CB, 2, ttnn.float32, F32_TILE),
               cb(G_CB, ng * dt * eg, ttnn.bfloat16, BF16_TILE), cb(XP_CB, nx * dt, ttnn.bfloat16, BF16_TILE),
               cb(O_CB, 2 * eg, ttnn.float32, F32_TILE), cb(B_CB, eg, ttnn.float32, F32_TILE),
               cb(O2_CB, 2 * eg, ttnn.float32, F32_TILE), cb(M_CB, 2, ttnn.bfloat16, BF16_TILE),
               cb(S_CB, 1, ttnn.bfloat16, BF16_TILE)]  # fmt: skip
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True)
        cfg.dst_full_sync_en = True  # 8 fp32 dest tiles
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[K_CB] = modes[B_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_router_fpu.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 3, config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_router_fpu.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 2, config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_router_fpu.cpp"), core_ranges=cores,
                                  compile_time_args=[], runtime_args=ttnn.RuntimeArgs(), config=cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(("magi2_router_fpu",) + key[1:]).encode()) | (0x6D686360 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x_heads.buffer_address(), gate_pieces_.buffer_address(), bias.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address(), out2.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return out, out2


SQ_X, SQ_OUT = 0, 16


def row_sumsq(x: ttnn.Tensor) -> ttnn.Tensor:
    """sum over the last dim of x^2 in fp32 (one generic_op, kernels mhc_kernels/*sumsq*.cpp): x [..., R, W] bf16
    (TILE, interleaved, W a multiple of 32) -> [..., R, 1] fp32 in x's memory config. Exact fp32 SFPU arithmetic
    (squares exact, sequential sums per column, then the 32 columns pairwise), unlike ttnn.sum's FPU reduce.
    x may also be fp32 (the refiner's residual): unpacked to dest exactly, the squares rounded to fp32 as torch's
    x * x."""
    f32 = x.dtype == ttnn.float32
    assert x.dtype in (ttnn.bfloat16, ttnn.float32) and x.layout == ttnn.TILE_LAYOUT
    assert not x.memory_config().is_sharded()
    w = x.padded_shape[-1]
    assert w % TILE == 0 and w == x.shape[-1], (x.shape, x.padded_shape)
    rows = 1
    for s in list(x.padded_shape)[:-1]:
        rows *= s
    assert rows % TILE == 0, x.padded_shape
    wt, rt = w // TILE, rows // TILE
    block = next(b for b in (8, 4, 2, 1) if wt % b == 0)  # tiles per read barrier
    device = x.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x.shape)[:-1] + [1]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                         x.memory_config())  # fmt: skip
    io = [x, out]
    key = (
        ("sumsq", id(device), rt, wt) + tuple(t.memory_config().buffer_type for t in io) + ((("f32",),) if f32 else ())
    )
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        ncores = min(rt, grid.x * grid.y)
        wd = [("MHC_TOTAL", str(rt)), ("MHC_NCORES", str(ncores)), ("MHC_GRID_Y", str(grid.y))]

        def cb(index, tiles, dtype, page):
            return ttnn.CBDescriptor(
                total_size=tiles * page,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
            )

        cbs = [cb(SQ_X, 2 * block, x.dtype, F32_TILE if f32 else BF16_TILE), cb(SQ_OUT, 2, ttnn.float32, F32_TILE)]
        reader_ct = [SQ_X, wt, block] + ttnn.TensorAccessorArgs(x).get_compile_time_args()
        writer_ct = [SQ_OUT, 1, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        if f32:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[SQ_X] = ttnn.UnpackToDestMode.UnpackToDestFp32
            compute_cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_sumsq.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_sumsq.cpp"), core_ranges=cores,
                                  compile_time_args=[SQ_X, SQ_OUT, wt, block], runtime_args=ttnn.RuntimeArgs(),
                                  config=compute_cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686303 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)
