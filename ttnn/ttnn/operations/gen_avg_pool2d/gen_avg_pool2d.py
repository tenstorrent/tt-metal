# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_avg_pool2d — general 2D average pooling on NHWC (channels-last) data.

One device program per call (op_design.md). Separable window sum on row-major sticks:
  R1_window : W-sum of each input row (reduce, AccumulateViaAdd + Skip) folded into rotating
              H accumulators (eltwise_chain), scaled once per output row.
  R2_global : position-wise group sums of one image (reduce COL), collapsed + scaled once.

Registry model: INPUT_TAGGERS / SUPPORTED / EXCLUSIONS / validate() (see eval/op_template.py).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .gen_avg_pool2d_program_descriptor import PoolGeometry, create_program_descriptor

# ---------------------------------------------------------------------------
# Geometry helpers (the `inputs` tuple is always in per-axis form)
#   inputs = ((N, H, W, C), (kH, kW), (sH, sW), (pT, pB, pL, pR), ceil_mode, count_include_pad, divisor)
# ---------------------------------------------------------------------------


def _pair(v):
    return (int(v), int(v)) if isinstance(v, int) else (int(v[0]), int(v[1]))


def _pad4(p):
    if isinstance(p, int):
        return (p, p, p, p)
    p = [int(x) for x in p]
    if len(p) == 2:
        return (p[0], p[0], p[1], p[1])
    if len(p) == 4:
        return tuple(p)
    raise RuntimeError(f"Pool2D: padding must have 2 or 4 elements, got {p}")


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_channel_alignment(inputs, axes):
    C = inputs[0][-1]
    if C % 32 == 0:
        return "tile_aligned"
    return "unaligned" if C >= 32 else "narrow"


def tag_window_mode(inputs, axes):
    (_, H, W, _), (kH, kW), (sH, sW), pad = inputs[0], inputs[1], inputs[2], inputs[3]
    if (kH, kW) == (H, W) and all(p == 0 for p in pad):
        return "global"
    if sH < kH or sW < kW:
        return "overlap"
    return "disjoint"


def tag_window_size(inputs, axes):
    k = inputs[1][0] * inputs[1][1]
    if k == 1:
        return "1"
    if k <= 16:
        return "2-16"
    if k <= 64:
        return "17-64"
    if k <= 1024:
        return "65-1024"
    return ">1024"


def tag_padding_mode(inputs, axes):
    if any(p > 0 for p in inputs[3]):
        return "pad_included" if inputs[5] else "pad_excluded"
    return "none"


def tag_rounding(inputs, axes):
    return "ceil" if inputs[4] else "floor"


def tag_divisor_mode(inputs, axes):
    return "window" if inputs[6] is None else "override"


INPUT_TAGGERS = {
    "channel_alignment": tag_channel_alignment,
    "window_mode": tag_window_mode,
    "window_size": tag_window_size,
    "padding_mode": tag_padding_mode,
    "rounding": tag_rounding,
    "divisor_mode": tag_divisor_mode,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED (Phase 0 + Refinement 1: TILE output, block floats, global / adaptive entries
#    + Refinement 2: HEIGHT / BLOCK sharded L1 input, own shard zero-copy + cross-core halo
#    + Refinement 4: WIDTH sharded L1 input, channel slice per core, pooling core-local)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "entry": ["avg_pool2d", "global_avg_pool2d", "adaptive_avg_pool2d"],
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
    "output_dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b],
    "layout": [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT],
    "output_layout": [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT],
    "memory_layout": [
        ttnn.TensorMemoryLayout.INTERLEAVED,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ],
    "buffer_type": [ttnn.BufferType.DRAM, ttnn.BufferType.L1],
    "input_form": ["flat", "nhwc", "hwc"],
    "channel_alignment": ["tile_aligned", "unaligned", "narrow"],
    "window_mode": ["global", "disjoint", "overlap"],
    "window_size": ["1", "2-16", "17-64", "65-1024", ">1024"],
    "padding_mode": ["none", "pad_included", "pad_excluded"],
    "rounding": ["floor", "ceil"],
    "divisor_mode": ["window", "override"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _input_form(input_tensor, N, H, W, C, entry):
    shape = tuple(int(s) for s in input_tensor.shape)
    if len(shape) == 3:
        return "hwc"
    if shape == (1, 1, N * H * W, C) and entry != "global_avg_pool2d":
        return "flat"
    return "nhwc"


def validate(input_tensor, entry, inputs, *, output_dtype, output_layout):
    N, H, W, C = inputs[0]
    mc = input_tensor.memory_config()
    axes = {
        "entry": entry,
        "dtype": input_tensor.dtype,
        "output_dtype": output_dtype,
        "layout": input_tensor.layout,
        "output_layout": output_layout,
        "memory_layout": mc.memory_layout,
        "buffer_type": mc.buffer_type,
        "input_form": _input_form(input_tensor, N, H, W, C, entry),
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_avg_pool2d: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_avg_pool2d: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Refusals (RuntimeError, exact texts) and geometry
# ---------------------------------------------------------------------------


def _check_batch(N):
    if N <= 0:
        raise RuntimeError(f"Pool2D: Batch size must be greater than 0, got {N}")


def _out_len(size, k, s, lo, hi, ceil_mode):
    span = size + lo + hi - k
    out = (-(-span // s) if ceil_mode else span // s) + 1
    if ceil_mode and (out - 1) * s >= size + lo:
        out -= 1
    return out


def _check_refusals(H, W, kernel, stride, pad4, dtype, output_layout, input_tensor, applied_shard_scheme):
    kH, kW = kernel
    sH, sW = stride
    pT, pB, pL, pR = pad4
    if sH <= 0 or sW <= 0:
        raise RuntimeError(f"Pool2D: Stride must be greater than 0 (got stride {sH}x{sW})")
    if 2 * max(pT, pB) > kH or 2 * max(pL, pR) > kW:
        raise RuntimeError(
            f"Pool2D: Padding ({pT}, {pB}, {pL}, {pR}) should not exceed half of kernel size ({kH}, {kW})"
        )
    if kH > H + pT + pB or kW > W + pL + pR:
        raise RuntimeError(
            f"Pool2D: Effective kernel size ({kH}, {kW}) cannot exceed padded input size "
            f"({H + pT + pB}, {W + pL + pR})"
        )
    if dtype not in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b):
        raise RuntimeError("Currently only BFLOAT16, BFLOAT8_B, and BFLOAT4_B output data formats are supported")
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) and output_layout == ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError("BFLOAT8_B/BFLOAT4_B output data format is not supported with ROW_MAJOR layout")
    if input_tensor.is_sharded():
        if applied_shard_scheme is not None:
            raise RuntimeError("A sharding scheme should not be specified for a sharded input tensor.")
        if input_tensor.memory_config().shard_spec.orientation != ttnn.ShardOrientation.ROW_MAJOR:
            raise RuntimeError("Only row major orientation is supported.")
        if input_tensor.memory_config().buffer_type != ttnn.BufferType.L1:
            raise RuntimeError("Pool2D: a sharded input must live in L1.")


def _run(
    input_tensor,
    geom: PoolGeometry,
    *,
    dtype,
    output_layout,
    memory_config,
    compute_kernel_config,
    deallocate_input,
    output_shape,
):
    device = input_tensor.device()
    if memory_config is None:
        bt = input_tensor.memory_config().buffer_type
        memory_config = ttnn.L1_MEMORY_CONFIG if bt == ttnn.BufferType.L1 else ttnn.DRAM_MEMORY_CONFIG
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(output_shape),
        dtype,
        output_layout,
        device,
        memory_config,
    )
    program_descriptor = create_program_descriptor(input_tensor, output_tensor, geom, compute_kernel_config)
    out = ttnn.generic_op([input_tensor, output_tensor], program_descriptor)
    if deallocate_input:
        ttnn.deallocate(input_tensor)
    return out


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def gen_avg_pool2d(
    input_tensor: ttnn.Tensor,
    batch_size: int,
    input_h: int,
    input_w: int,
    channels: int,
    kernel_size,
    stride,
    padding,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override=None,
    *,
    memory_config: ttnn.MemoryConfig = None,
    dram_slice_config=None,
    applied_shard_scheme: ttnn.TensorMemoryLayout = None,
    compute_kernel_config=None,
    deallocate_input: bool = False,
    reallocate_halo_output: bool = True,
    dtype: ttnn.DataType = ttnn.bfloat16,
    output_layout: ttnn.Layout = ttnn.ROW_MAJOR_LAYOUT,
    config_tensor_in_dram: bool = False,
) -> ttnn.Tensor:
    N, H, W, C = int(batch_size), int(input_h), int(input_w), int(channels)
    _check_batch(N)
    kernel = _pair(kernel_size)
    strides = _pair(stride)
    pad4 = _pad4(padding)
    div = None if divisor_override is None else int(divisor_override)
    inputs = ((N, H, W, C), kernel, strides, pad4, bool(ceil_mode), bool(count_include_pad), div)
    validate(input_tensor, "avg_pool2d", inputs, output_dtype=dtype, output_layout=output_layout)

    _check_refusals(H, W, kernel, strides, pad4, dtype, output_layout, input_tensor, applied_shard_scheme)
    kH, kW = kernel
    sH, sW = strides
    pT, pB, pL, pR = pad4
    Ho = _out_len(H, kH, sH, pT, pB, ceil_mode)
    Wo = _out_len(W, kW, sW, pL, pR, ceil_mode)
    geom = PoolGeometry(
        N=N,
        H=H,
        W=W,
        C=C,
        kH=kH,
        kW=kW,
        sH=sH,
        sW=sW,
        pT=pT,
        pB=pB,
        pL=pL,
        pR=pR,
        Ho=Ho,
        Wo=Wo,
        count_include_pad=bool(count_include_pad),
        divisor_override=div,
        input_form=_input_form(input_tensor, N, H, W, C, "avg_pool2d"),
    )
    return _run(
        input_tensor,
        geom,
        dtype=dtype,
        output_layout=output_layout,
        memory_config=memory_config,
        compute_kernel_config=compute_kernel_config,
        deallocate_input=deallocate_input,
        output_shape=[1, 1, N * Ho * Wo, C],
    )


def _global_nhwc(input_tensor):
    shape = [int(s) for s in input_tensor.shape]
    if len(shape) >= 4:
        return shape[-4], shape[-3], shape[-2], shape[-1]
    if len(shape) == 3:
        return 1, shape[0], shape[1], shape[2]
    return 1, shape[0], shape[1], 1


def gen_global_avg_pool2d(
    input_tensor: ttnn.Tensor,
    *,
    memory_config: ttnn.MemoryConfig = None,
    dtype: ttnn.DataType = None,
) -> ttnn.Tensor:
    N, H, W, C = _global_nhwc(input_tensor)
    _check_batch(N)
    out_dtype = ttnn.bfloat16 if dtype is None else dtype
    inputs = ((N, H, W, C), (H, W), (1, 1), (0, 0, 0, 0), False, True, None)
    validate(input_tensor, "global_avg_pool2d", inputs, output_dtype=out_dtype, output_layout=ttnn.TILE_LAYOUT)
    _check_refusals(H, W, (H, W), (1, 1), (0, 0, 0, 0), out_dtype, ttnn.TILE_LAYOUT, input_tensor, None)
    geom = PoolGeometry(
        N=N,
        H=H,
        W=W,
        C=C,
        kH=H,
        kW=W,
        sH=1,
        sW=1,
        pT=0,
        pB=0,
        pL=0,
        pR=0,
        Ho=1,
        Wo=1,
        count_include_pad=True,
        divisor_override=None,
        input_form=_input_form(input_tensor, N, H, W, C, "global_avg_pool2d"),
        global_out=True,
    )
    return _run(
        input_tensor,
        geom,
        dtype=out_dtype,
        output_layout=ttnn.TILE_LAYOUT,
        memory_config=memory_config,
        compute_kernel_config=None,
        deallocate_input=False,
        output_shape=[N, 1, 1, C],
    )


def _adaptive_axis(size, out):
    ks = [(-(-((i + 1) * size) // out)) - ((i * size) // out) for i in range(out)]
    if all(k == ks[0] for k in ks) or len(ks) < 3:
        return -(-size // out), size // out, 0, 0
    mid = ks[1]
    if ks[0] < mid or ks[-1] < mid:
        return mid, mid - 1, max(mid - ks[0], 0), max(mid - ks[-1], 0)
    return mid, size // out, 0, 0


def _verify_adaptive_axis(size, out, k, s, p_lo, p_hi):
    """Every uniform window [i*s - p_lo, +k) clipped to [0, size) must equal torch's adaptive window."""
    if _out_len(size, k, s, p_lo, p_hi, False) != out or 2 * max(p_lo, p_hi) > k:
        return False
    for i in range(out):
        a0 = i * s - p_lo
        if (max(a0, 0), min(a0 + k, size)) != ((i * size) // out, -(-((i + 1) * size) // out)):
            return False
    return True


def gen_adaptive_avg_pool2d(
    input_tensor: ttnn.Tensor,
    batch_size: int,
    input_h: int,
    input_w: int,
    channels: int,
    output_size,
    *,
    memory_config: ttnn.MemoryConfig = None,
    dram_slice_config=None,
    applied_shard_scheme: ttnn.TensorMemoryLayout = None,
    compute_kernel_config=None,
    deallocate_input: bool = False,
    reallocate_output: bool = True,
) -> ttnn.Tensor:
    N, H, W, C = int(batch_size), int(input_h), int(input_w), int(channels)
    _check_batch(N)
    oh, ow = _pair(output_size)
    if oh <= 0 or ow <= 0:
        raise RuntimeError(f"Adaptive pool output_size must be non-zero, got ({oh}, {ow})")
    kh, sh, pt, pb = _adaptive_axis(H, oh)
    kw, sw, pl, pr = _adaptive_axis(W, ow)
    inputs = ((N, H, W, C), (kh, kw), (sh, sw), (pt, pb, pl, pr), False, False, None)
    validate(
        input_tensor,
        "adaptive_avg_pool2d",
        inputs,
        output_dtype=ttnn.bfloat16,
        output_layout=ttnn.ROW_MAJOR_LAYOUT,
    )
    if not (_verify_adaptive_axis(H, oh, kh, sh, pt, pb) and _verify_adaptive_axis(W, ow, kw, sw, pl, pr)):
        raise RuntimeError(
            f"Adaptive pooling configuration not supported. Calculated pooling parameters (kernel=[{kh},{kw}], "
            f"stride=[{sh},{sw}], padding=[{pt},{pb},{pl},{pr}]) do not produce uniform pooling behavior, the "
            f"adaptive windows differ in size. Input shape: ({H},{W}), Output shape: ({oh},{ow})."
        )
    if input_tensor.is_sharded() and applied_shard_scheme is not None:
        raise RuntimeError("A sharding scheme should not be specified for a sharded input tensor.")
    geom = PoolGeometry(
        N=N,
        H=H,
        W=W,
        C=C,
        kH=kh,
        kW=kw,
        sH=sh,
        sW=sw,
        pT=pt,
        pB=pb,
        pL=pl,
        pR=pr,
        Ho=oh,
        Wo=ow,
        count_include_pad=False,
        divisor_override=None,
        input_form=_input_form(input_tensor, N, H, W, C, "adaptive_avg_pool2d"),
    )
    return _run(
        input_tensor,
        geom,
        dtype=ttnn.bfloat16,
        output_layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=memory_config,
        compute_kernel_config=compute_kernel_config,
        deallocate_input=deallocate_input,
        output_shape=[1, 1, N * oh * ow, C],
    )
