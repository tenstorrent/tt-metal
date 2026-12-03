# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""silu(causal depthwise conv1d, K=4) over the sequence, zero history, one generic_op in TILE layout.

Same contract and the same arithmetic as GatedDeltaNet.causal_conv_silu with history=None:
  x   [1, B, S, C] fp32 TILE, DRAM interleaved (S, C multiples of 32)
  out [1, B, S, C] fp32 TILE, DRAM interleaved
  out[b, t, c] = silu(((x[t-3] w0 + x[t-2] w1) + x[t-1] w2) + x[t] w3), x[t<0] = 0 per sequence.

The stock path untilizes, pads K-1 zero rows, slices the K shifted windows, tilizes each, then multiplies and
adds in fp32 (binary_ng SFPU path for fp32 operands) and runs silu: 15 DRAM round trips of the tensor. Here the
reader builds the three row-shifted tiles of each input tile in L1 from the tile and its predecessor (a shift of
an fp32 TILE by k rows is 8 contiguous row-run copies, local NoC reads: bit-exact), and the compute copies every
operand into DST unpacked to fp32 (exact) and runs the same SFPU mul, add and silu in the same order as stock.
The output is therefore expected bit-identical to the stock path; the standalone harness checks it.

Work unit: (channel tile ct, sequence b) = St consecutive tiles, units ct-major so a core reloads the four tap
tiles only when ct changes. Kernel sources: kernels/{reader,compute,writer}.cpp.
  reader  CT: St, Ct, B, BATCH | RT: x_addr, w_addr, u0, n
  compute CT: St, B, BATCH     | RT: u0, n
  writer  CT: St, Ct, B, BATCH | RT: out_addr, u0, n
Every core of the grid gets the same runtime-arg count (n = 0 for idle cores): the generic_op program cache keys
on the descriptor without runtime args.
"""

from __future__ import annotations

import os

import ttnn

KERNEL_DIR = os.path.join(
    "models", "demos", "pplx_embed_v2_context", "tt", "custom_ops", "causal_conv1d_silu", "kernels"
)
# bump on every kernel source edit: the JIT cache keys file-path kernels by path + defines
KERNEL_REV = "1"

TILE = 32
FP32_TILE_BYTES = 4096
K_TAPS = 4

CB_X = 0  # input tiles (2 batches)
CB_S = 1  # shifted tiles, 3 per input tile: x[t-1], x[t-2], x[t-3] (2 batches)
CB_W = 2  # 4 tap tiles of the current channel tile (tap row repeated over 32 rows)
CB_ZERO = 3  # reader scratch: one zero tile (the x[t<0] predecessor); never pushed
CB_OUT = 16  # output tiles (2 batches)


def tap_tiles(taps: list[ttnn.Tensor]) -> ttnn.Tensor:
    """4 x [1, 1, 1, C] fp32 tap row vectors -> [1, 1, 4 * 32, C] fp32 TILE (rows 32j..32j+31 = tap j)."""
    if len(taps) != K_TAPS:
        raise ValueError(f"expected {K_TAPS} taps, got {len(taps)}")
    rows = [ttnn.repeat(t, ttnn.Shape([1, 1, TILE, 1])) for t in taps]
    out = ttnn.concat(rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for r in rows:
        ttnn.deallocate(r)
    return out


def _batch(st: int) -> int:
    """Input tiles per reader / writer barrier: the largest of 8, 4, 2, 1 dividing St, so a batch never crosses
    a sequence and every push tiles the CB capacity (2 batches)."""
    for b in (8, 4, 2, 1):
        if st % b == 0:
            return b
    return 1


def supported(x: ttnn.Tensor) -> bool:
    if len(x.shape) != 4 or x.shape[0] != 1:
        return False
    return (
        x.dtype == ttnn.float32
        and x.layout == ttnn.TILE_LAYOUT
        and x.memory_config().buffer_type == ttnn.BufferType.DRAM
        and x.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and x.shape[2] % TILE == 0
        and x.shape[3] % TILE == 0
    )


def causal_conv1d_silu(x: ttnn.Tensor, w_tiles: ttnn.Tensor) -> ttnn.Tensor:
    """x [1, B, S, C] fp32 TILE DRAM, w_tiles from tap_tiles -> silu(causal conv) [1, B, S, C] fp32 TILE DRAM."""
    if not supported(x):
        raise ValueError(f"causal_conv1d_silu: unsupported input {tuple(x.shape)} {x.dtype} {x.layout}")
    _, b, s, c = (int(d) for d in x.shape)
    if tuple(int(d) for d in w_tiles.shape) != (1, 1, K_TAPS * TILE, c) or w_tiles.dtype != ttnn.float32:
        raise ValueError(f"causal_conv1d_silu: tap tiles {tuple(w_tiles.shape)} {w_tiles.dtype} do not match C={c}")
    st, ct = s // TILE, c // TILE
    bt = _batch(st)
    dev = x.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, b, s, c]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    grid = dev.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    cores = [(i % gx, i // gx) for i in range(gx * gy)]
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    units = ct * b
    base, extra = divmod(units, len(cores))
    rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(cores):
        u0 = i * base + min(i, extra)
        n = base + (1 if i < extra else 0)
        rr[cx][cy] = [x.buffer_address(), w_tiles.buffer_address(), u0, n]
        rc[cx][cy] = [u0, n]
        rw[cx][cy] = [out.buffer_address(), u0, n]

    def cb(idx, pages):
        return ttnn.CBDescriptor(
            total_size=pages * FP32_TILE_BYTES,
            core_ranges=crs,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=FP32_TILE_BYTES)
            ],
        )

    cbs = [cb(CB_X, 2 * bt), cb(CB_S, 2 * 3 * bt), cb(CB_W, K_TAPS), cb(CB_ZERO, 1), cb(CB_OUT, 2 * bt)]

    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (CB_X, CB_S, CB_W):  # exact fp32 copies into DST, as binary_ng / unary do for fp32 operands
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)

    defines = [("CCS_REV", KERNEL_REV)]

    def kd(name, ct_args, rt, cfg):
        return ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, f"{name}.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=ct_args,
            runtime_args=rt,
            defines=defines,
            config=cfg,
        )

    dm = lambda proc, noc: ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc)  # noqa: E731
    kernels = [
        kd("reader", [st, ct, b, bt], rr, dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default)),
        kd("compute", [st, b, bt], rc, cc),
        kd("writer", [st, ct, b, bt], rw, dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default)),
    ]
    ttnn.generic_op([x, w_tiles, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out
