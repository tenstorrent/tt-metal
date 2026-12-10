# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_conv2d — the device programs behind the two ATen entry points (Refinement 1).

- prepare_weight_device(): aten_conv2d_prepare_weight's one program. torch's weight (4-D [O, I/G, kh, kw] or 2-D
  [O, I/G*kh*kw], TILE, DRAM) -> the core's banded, tap-strided K layout (op_design.md "Prepared tensor layouts",
  conv2d_nhwc.prepare_conv2d_weights is the host reference of the same layout), kernels/aten_conv2d_prepare_weight.cpp.
- build_nchw_program() / NchwProgram: aten_conv2d's one program: the adopted core (conv2d_nhwc_program_descriptor.py)
  in its NCHW mode (ConvGeometry.nchw): x read as NCHW tiles, the output written as NCHW tiles, the [O] bias's row 0
  turned into the core's bias K-tile on the device. Built once per call signature, re-dispatched by every repeated
  call with only the buffer addresses patched (Refinement 3; aten_conv2d.py keeps the per-signature cache).

The prepared layout depends only on the weight's shape, its dtype and groups: weight_geometry() is its single source
(the geometry of a 1x1-output dummy call; the K layout never depends on N / H / W / stride / padding / dilation, and the
ATen entry always reads a TILE DRAM activation, so gather_align is the L1 alignment).
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from ttnn.operations._op_contract import UnsupportedAxisValue

from .conv2d_nhwc import conv_geometry, default_compute_kernel_config
from .conv2d_nhwc_program_descriptor import buffer_addresses, create_program_descriptor, set_buffer_addresses

KERNEL_DIR = Path(__file__).parent / "kernels"

# Preparation program knobs (L1 scratch per core): the staged source data and the output tiles of one tap batch.
PREP_STAGE_BYTES = 384 * 1024
PREP_OUT_BYTES = 128 * 1024
PREP_CB_STAGE, PREP_CB_OUT = 0, 1

# Refinement 5: math fidelity of the bfloat16 matmul. op_requirements.md "Accuracy bar since 2026-12-04": HiFi2 with
# float32 accumulation is the bfloat16 standard (math fidelity is a perf lever). Measured (trace, chip 2, every
# golden check PASS, relative RMS ~0.003): unet_l2_3x3 812 -> 659 us, unet_up0_cat1920_3x3 1267 -> 867,
# unet_up0_cat2560_3x3 2094 -> 1787, vae_512_256 5632 -> 5119, vae_256_512 6019 -> 5467; no case slower. float32 keeps
# the core's HiFi4 (Refinement 4: TF32-grade operands at the float32 bar).
BF16_MATH_FIDELITY = ttnn.MathFidelity.HiFi2


def compute_kernel_config(dtype):
    """aten_conv2d's compute config for an x of `dtype` (the core's default, HiFi2 for bfloat16)."""
    cfg = default_compute_kernel_config()
    if dtype == ttnn.bfloat16:
        cfg.math_fidelity = BF16_MATH_FIDELITY
    return cfg


def _cdiv(a, b):
    return -(-a // b)


def weight_geometry(out_channels, in_channels_per_group, kernel_size, groups, dtype):
    """The core's geometry for this weight, as every aten_conv2d call with it derives (K layout only)."""
    kh, kw = kernel_size
    return conv_geometry(
        (1, kh, kw, in_channels_per_group * groups),
        out_channels,
        (kh, kw),
        1,
        0,
        1,
        groups,
        dtype,
        ttnn.DRAM_MEMORY_CONFIG,
        ttnn.TILE_LAYOUT,
        nchw=True,
    )


def prepared_weight_shape(g):
    return [1, 1, g.num_bands * g.K_band_tiles * 32, g.N_band_tiles * 32]


def _prepare_plan(g, src_2d, kh, kw, tile_bytes, e):
    """CT sizes of the preparation kernel: tap batch, and the staged source per unit (2-D: a rectangle of source
    tiles; 4-D: q_batch x 32 plane corners). Refuses a kernel whose staging cannot fit (an extreme kernel size)."""
    num_taps = g.num_taps
    tap_batch = max(1, min(num_taps, PREP_OUT_BYTES // tile_bytes))
    p = dict(tap_batch=tap_batch, src_kt=1, rect_tiles=1, src_kht=1, src_kwt=1, compact_plane=0, corner_bytes=0)
    if src_2d:
        span = min(32, g.Cin_g) - 1  # ci_hi - ci_lo inside one 32-position slot chunk
        n_kt = (span * num_taps + tap_batch - 1 + 31) // 32 + 1
        p["src_kt"] = _cdiv(g.Cin_g * num_taps, 32)
        p["rect_tiles"] = 2 * n_kt
        stage = p["rect_tiles"] * tile_bytes
        p.update(plane_bytes=0, q_batch=32)
    else:
        kht, kwt = _cdiv(kh, 32), _cdiv(kw, 32)
        compact = kh <= 16 and kw <= 16
        corner = kh * 16 * e
        plane = _cdiv(corner, 64) * 64 if compact else kht * kwt * tile_bytes
        q_batch = max(1, min(32, PREP_STAGE_BYTES // (32 * plane)))
        stage = q_batch * 32 * plane
        p.update(src_kht=kht, src_kwt=kwt, compact_plane=int(compact), corner_bytes=corner)
        p.update(plane_bytes=plane, q_batch=q_batch)
    budget = int(ttnn.get_max_worker_l1_unreserved_size() * 0.85)
    if stage + tap_batch * tile_bytes > budget:
        raise UnsupportedAxisValue(
            f"aten_conv2d_prepare_weight: kernel {(kh, kw)} too large for the on-device preparation "
            f"({stage + tap_batch * tile_bytes} B of staging > {budget} B)"
        )
    return p, stage


def prepare_weight_device(weight, *, out_channels, in_channels_per_group, kernel_size, groups):
    """One program: torch's weight on the device -> the prepared weight tensor (the core's layout)."""
    dtype = weight.dtype
    kh, kw = kernel_size
    g = weight_geometry(out_channels, in_channels_per_group, kernel_size, groups, dtype)
    device = weight.device()
    tile_bytes = ttnn.tile_size(dtype)
    e = 4 if dtype == ttnn.float32 else 2
    src_2d = len(weight.shape) == 2
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(prepared_weight_shape(g)), dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    p, stage_bytes = _prepare_plan(g, src_2d, kh, kw, tile_bytes, e)
    num_units = g.num_bands * g.N_band_tiles * g.tap_tiles
    grid = device.compute_with_storage_grid_size()
    (_, all_cores, core_group_1, core_group_2, per_1, per_2) = ttnn.split_work_to_cores(grid, num_units, row_wise=True)
    rt = ttnn.RuntimeArgs()
    start = 0
    for group, per_core in ((core_group_1, per_1), (core_group_2, per_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            rt[core.x][core.y] = [weight.buffer_address(), out.buffer_address(), start, per_core]
            start += per_core
    assert start == num_units

    named = dict(
        src_2d=int(src_2d),
        elem_bytes=e,
        tile_bytes=tile_bytes,
        c_in=g.C_in,
        c_out=g.C_out,
        cin_g=g.Cin_g,
        cout_g=g.Cout_g,
        k_w=g.kW,
        num_taps=g.num_taps,
        band_cin=g.band_cin,
        band_cout=g.band_cout,
        tap_tiles=g.tap_tiles,
        k_band_tiles=g.K_band_tiles,
        n_band_tiles=g.N_band_tiles,
        gather_align=g.gather_align,
        cb_stage=PREP_CB_STAGE,
        cb_out=PREP_CB_OUT,
        **p,
    )

    def cb(index, total):
        return ttnn.CBDescriptor(
            total_size=total,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=total)],
        )

    ct = list(ttnn.TensorAccessorArgs(weight).get_compile_time_args())
    ct += ttnn.TensorAccessorArgs(out).get_compile_time_args()
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_conv2d_prepare_weight.cpp"),
        core_ranges=all_cores,
        compile_time_args=ct,
        named_compile_time_args=list(named.items()),
        runtime_args=rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    desc = ttnn.ProgramDescriptor(
        kernels=[kernel],
        semaphores=[],
        cbs=[cb(PREP_CB_STAGE, stage_bytes), cb(PREP_CB_OUT, p["tap_batch"] * tile_bytes)],
    )
    return ttnn.generic_op([weight, out], desc)


class NchwProgram:
    """aten_conv2d's program for one call signature (Refinement 3, host plan caching). Built once by
    build_nchw_program (the geometry, the plan solve, the descriptor); every repeated call re-dispatches it with only
    the buffer addresses patched (conv2d_nhwc_program_descriptor.set_buffer_addresses: the reader's and the writer's
    common runtime args) — no geometry, no solve, no per-core argument table. The descriptor's structural hash is
    memoized (custom_program_hash), so the program-cache lookup skips the descriptor walk as well. Holds no tensor and
    no buffer: the output and the two NHWC scratch tensors are allocated fresh per call."""

    __slots__ = ("dtype", "out_shape", "xs_shape", "ys_shape", "descriptor")

    def __init__(self, g, dtype):
        self.dtype = dtype
        self.out_shape = ttnn.Shape([g.N, g.C_out, g.H_out, g.W_out])
        # The core's NHWC TILE scratch (phases A / C convert, op_design.md "aten_conv2d NCHW entry"): op-internal, DRAM.
        self.xs_shape = ttnn.Shape([g.N, g.H, g.W, g.C_in])
        self.ys_shape = ttnn.Shape([g.N, g.H_out, g.W_out, g.C_out])
        self.descriptor = None

    def allocate(self, device, memory_config):
        """(output, input scratch, output scratch) for one call."""
        out_mem = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
        alloc, dtype, tile, dram = ttnn.allocate_tensor_on_device, self.dtype, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
        return (
            alloc(self.out_shape, dtype, tile, device, out_mem),
            alloc(self.xs_shape, dtype, tile, device, dram),
            alloc(self.ys_shape, dtype, tile, device, dram),
        )

    def launch(self, x, prepared, bias, output, xs, ys):
        io = [x, xs, prepared] + ([bias] if bias is not None else []) + [ys, output]
        return ttnn.generic_op(io, self.descriptor)

    def __call__(self, x, prepared, bias, memory_config=None):
        """A repeated call: fresh output / scratch, every buffer address patched in, one dispatch."""
        output, xs, ys = self.allocate(x.device(), memory_config)
        set_buffer_addresses(self.descriptor, buffer_addresses(xs, prepared, bias, ys, (x, output)))
        return self.launch(x, prepared, bias, output, xs, ys)


def build_nchw_program(x, prepared, bias, inputs, memory_config=None):
    """The first call of a signature: NCHW x (TILE, DRAM) convolved with the prepared weight (+ the [O] bias) -> NCHW
    output (TILE, zeros in its tile padding), one program. `inputs` = canonical_inputs (x_shape, w_shape, stride,
    padding, dilation, groups). Returns (the NchwProgram for this signature, this call's output)."""
    (N, C, H, W), (O, _, kh, kw), s, pad, d, groups = inputs
    g = conv_geometry(
        (N, H, W, C),
        O,
        (kh, kw),
        s,
        (pad[0], pad[0], pad[1], pad[1]),
        d,
        groups,
        x.dtype,
        x.memory_config(),
        ttnn.TILE_LAYOUT,
        nchw=True,
    )
    exp_w = prepared_weight_shape(g)
    if list(prepared.padded_shape) != exp_w:
        raise ValueError(f"aten_conv2d: prepared weight shape {list(prepared.padded_shape)} != {exp_w}")
    program = NchwProgram(g, x.dtype)
    output, xs, ys = program.allocate(x.device(), memory_config)
    desc = create_program_descriptor(
        g, xs, prepared, bias, ys, compute_kernel_config(x.dtype), nchw_tensors=(x, output)
    )
    desc.custom_program_hash = ttnn.compute_program_descriptor_hash(desc)
    program.descriptor = desc
    return program, program.launch(x, prepared, bias, output, xs, ys)
