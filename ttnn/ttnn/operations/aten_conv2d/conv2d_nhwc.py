# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""conv2d_nhwc — general 2D convolution on NHWC activations (registry model).

Internal NHWC core of aten_conv2d (adopted unchanged from origin/ipotkonjak/conv2d-opgen-op 9cb3da9589e; see
op_design.md). The public op and its registry are in aten_conv2d.py; the SUPPORTED / EXCLUSIONS / validate()
below gate this internal NHWC entry only.

Native form: ttnn.aten_conv2d_nhwc (ttnn/cpp/ttnn/operations/aten_conv2d, the NHWC entry of the C++ planner and
program factory, the same kernels) runs the TILE / DRAM-interleaved part of this contract (bfloat16 | float32, the
weight's and output's dtype the input's, zeros padding, optional fused ReLU, the window and tile-direct regimes) with
the same plan, bit for bit, at a native op's host cost (its program cached, only the buffer addresses patched on a
hit); torch-tt on ttnn calls it for its 1-D convolutions. Row-major and sharded tensors, block-float or mixed dtypes,
the reflect / replicate / circular padding modes and 16-bit DEST remain this Python op's
(tests/ttnn/unit_tests/operations/aten_conv2d/test_aten_conv2d_nhwc.py compares the two).

One native dispatch per call: an on-device sliding-window gather (implicit
im2col, regimes R1 window-cache / R2 direct), tilize, a K-blocked matmul
against the op-owned banded weight layout (bias folded in as one extra
K-block), and an untilize straight into the row-major output.

Entry points: conv2d_nhwc, prepare_conv2d_weights, prepare_conv2d_bias,
default_compute_kernel_config. All derive the conv geometry through the
single shared `conv_geometry()`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue


# ---------------------------------------------------------------------------
# Argument normalization (same semantics as eval/golden_tests/conv2d_nhwc/axes.py)
# ---------------------------------------------------------------------------


def _as_pair(v):
    return (int(v), int(v)) if isinstance(v, int) else (int(v[0]), int(v[1]))


def _as_pad4(p):
    if isinstance(p, int):
        return (p, p, p, p)
    if len(p) == 2:
        return (int(p[0]), int(p[0]), int(p[1]), int(p[1]))
    return tuple(int(x) for x in p)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — read the golden geometry tuple
#    (input_shape, C_out, (kH,kW), (s_h,s_w), (t,b,l,r), (d_h,d_w), groups)
# ---------------------------------------------------------------------------


def tag_channel_alignment(inputs, axes):
    c_in_ok = inputs[0][-1] % 32 == 0
    c_out_ok = inputs[1] % 32 == 0
    if c_in_ok and c_out_ok:
        return "tile_aligned"
    if c_out_ok:
        return "c_in_unaligned"
    if c_in_ok:
        return "c_out_unaligned"
    return "both_unaligned"


def tag_kernel_mode(inputs, axes):
    k = tuple(inputs[2])
    if k == (1, 1):
        return "pointwise"
    if tuple(inputs[3]) == k:
        return "patchify"
    return "windowed"


def tag_stride_mode(inputs, axes):
    s_h, s_w = inputs[3]
    if s_h == 1 and s_w == 1:
        return "unit"
    if s_h != s_w:
        return "asymmetric"
    return "strided"


def tag_groups_mode(inputs, axes):
    groups = inputs[6]
    if groups == 1:
        return "dense"
    if groups == inputs[0][-1]:
        return "depthwise"
    return "grouped"


def tag_dilation_mode(inputs, axes):
    d_h, d_w = inputs[5]
    return "dilated" if (d_h > 1 or d_w > 1) else "unit"


INPUT_TAGGERS = {
    "channel_alignment": tag_channel_alignment,
    "kernel_mode": tag_kernel_mode,
    "stride_mode": tag_stride_mode,
    "groups_mode": tag_groups_mode,
    "dilation_mode": tag_dilation_mode,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — R1 window cache + R2 direct gather; DRAM interleaved / HEIGHT / BLOCK / WIDTH shards;
#    RM or TILE (R12) activations and outputs; float / block-float dtypes; fused ReLU;
#    zeros / reflect / replicate / circular padding (mapped coordinate read inside the gather)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b],
    "weight_dtype": [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b],
    "output_dtype": [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b],
    "layout": [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT],
    "output_layout": [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT],
    "memory_layout": [
        ttnn.TensorMemoryLayout.INTERLEAVED,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ],
    "fp32_dest_acc_en": [True, False],
    "bias_mode": ["with_bias", "no_bias"],
    "padding_mode": ["zeros", "reflect", "replicate", "circular"],
    "activation": ["none", "relu"],
    "channel_alignment": ["tile_aligned", "c_in_unaligned", "c_out_unaligned", "both_unaligned"],
    "kernel_mode": ["pointwise", "patchify", "windowed"],
    "stride_mode": ["unit", "strided", "asymmetric"],
    "groups_mode": ["dense", "depthwise", "grouped"],
    "dilation_mode": ["unit", "dilated"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = [
    # Permanent: float32 activations with a 16-bit DEST accumulator are lossy.
    {"dtype": ttnn.float32, "fp32_dest_acc_en": False},
]


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


def default_compute_kernel_config():
    """The op's default precision config (single source of truth for None)."""
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    return cfg


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _check_axes(axes, op_name="conv2d_nhwc"):
    """Gate a (possibly partial) axes dict on SUPPORTED, then EXCLUSIONS.
    Axes a caller cannot see (prepare_* has no output dtype / activation) are
    simply absent and therefore not checked."""
    for axis, allowed in SUPPORTED.items():
        if axis in axes and axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"{op_name}: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(k in axes and axes[k] == v for k, v in exc.items()):
            raise ExcludedCell(f"{op_name}: unsupported combination (refinement candidate): {exc}")


def _geometry_tuple(input_shape, out_channels, kernel_size, stride, padding, dilation, groups):
    return (
        tuple(int(d) for d in input_shape),
        int(out_channels),
        _as_pair(kernel_size),
        _as_pair(stride),
        _as_pad4(padding),
        _as_pair(dilation),
        int(groups),
    )


def _tag(axes, geom):
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(geom, axes)
    return axes


def validate(
    input_tensor,
    weight_tensor,
    kernel_size,
    *,
    out_channels,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
    padding_mode="zeros",
    activation=None,
    output_dtype=None,
    output_layout=None,
    compute_kernel_config=None,
):
    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    axes = {
        "dtype": input_tensor.dtype,
        "weight_dtype": weight_tensor.dtype,
        "output_dtype": output_dtype if output_dtype is not None else input_tensor.dtype,
        "layout": input_tensor.layout,
        "output_layout": output_layout if output_layout is not None else input_tensor.layout,
        "memory_layout": input_tensor.memory_config().memory_layout,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
        "bias_mode": "with_bias" if bias is not None else "no_bias",
        "padding_mode": padding_mode,
        "activation": "none" if activation is None else str(activation).lower(),
    }
    geom = _geometry_tuple(input_tensor.shape, out_channels, kernel_size, stride, padding, dilation, groups)
    _tag(axes, geom)
    _check_axes(axes)
    for dt, lay, what in (
        (axes["dtype"], axes["layout"], "activation"),
        (axes["output_dtype"], axes["output_layout"], "output"),
    ):
        if dt in _BLOCK_FLOAT and lay != ttnn.TILE_LAYOUT:
            raise UnsupportedAxisValue(f"conv2d_nhwc: block-float {what} dtype {dt} requires TILE layout")
    mem = input_tensor.memory_config()
    if mem.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        if mem.buffer_type != ttnn.BufferType.DRAM:
            raise UnsupportedAxisValue("conv2d_nhwc: INTERLEAVED activations are read from DRAM only")
    else:
        # Shards (HEIGHT R7, BLOCK / WIDTH R8 / R9 option A) are consumed from L1 in place.
        if mem.buffer_type != ttnn.BufferType.L1 or mem.shard_spec is None:
            raise UnsupportedAxisValue("conv2d_nhwc: sharded activations must be L1 shards with a shard spec")
        if mem.shard_spec.orientation != ttnn.ShardOrientation.ROW_MAJOR:
            raise UnsupportedAxisValue("conv2d_nhwc: only ROW_MAJOR shard orientation is supported")


def _validate_prepare(
    input_shape,
    out_channels,
    kernel_size,
    stride,
    padding,
    dilation,
    groups,
    input_dtype,
    input_layout,
    input_memory_config,
    weight_dtype,
    with_bias,
):
    axes = {
        "dtype": input_dtype,
        "weight_dtype": weight_dtype,
        "layout": input_layout,
        "memory_layout": input_memory_config.memory_layout,
        "bias_mode": "with_bias" if with_bias else "no_bias",
    }
    geom = _geometry_tuple(input_shape, out_channels, kernel_size, stride, padding, dilation, groups)
    _tag(axes, geom)
    _check_axes(axes, "prepare_conv2d")


# ---------------------------------------------------------------------------
# Derived geometry — single source of truth (op_design.md §Derived geometry)
# ---------------------------------------------------------------------------

_ELEM_BYTES = {ttnn.float32: 4, ttnn.bfloat16: 2}
_BLOCK_FLOAT = (ttnn.bfloat8_b, ttnn.bfloat4_b)


def window_dtype(input_dtype):
    """Format of the RM activation window / im2col panels: block-float activations (TILE only)
    are untilized to bfloat16 — they have no row-major form."""
    return ttnn.bfloat16 if input_dtype in _BLOCK_FLOAT else input_dtype


@dataclass(frozen=True)
class ConvGeometry:
    N: int
    H: int
    W: int
    C_in: int
    C_out: int
    kH: int
    kW: int
    s_h: int
    s_w: int
    pt: int
    pb: int
    pl: int
    pr: int
    d_h: int
    d_w: int
    G: int
    H_out: int
    W_out: int
    e_act: int
    gather_align: int
    Cin_g: int
    Cout_g: int
    groups_per_band: int
    num_bands: int
    band_cin: int
    band_cout: int
    lead: tuple
    tap_stride: int
    tap_tiles: int
    num_taps: int
    K_band_tiles: int
    N_band_tiles: int
    sharded: bool  # activation lives in L1 shards (HEIGHT / BLOCK / WIDTH): gather from shards, not DRAM
    tiled: bool  # TILE-layout activation (R12): the window is filled from untilized input tiles
    # aten_conv2d's NCHW entry (Refinement 1): the activation is torch's NCHW TILE tensor (one channel's 32x32
    # (h, w) block per tile). The window is filled from channel x pixel tiles the reader gathers from it (row r
    # of 32 channel tiles), transposed by compute's untilize; the output is written back as NCHW tiles. Implies
    # tiled. input_shape stays (N, H, W, C) everywhere in the core.
    nchw: bool = False


def conv_geometry(
    input_shape,
    out_channels,
    kernel_size,
    stride,
    padding,
    dilation,
    groups,
    input_dtype,
    input_memory_config,
    input_layout=ttnn.ROW_MAJOR_LAYOUT,
    nchw=False,
):
    N, H, W, C_in = (int(d) for d in input_shape)
    C_out = int(out_channels)
    kH, kW = _as_pair(kernel_size)
    s_h, s_w = _as_pair(stride)
    pt, pb, pl, pr = _as_pad4(padding)
    d_h, d_w = _as_pair(dilation)
    G = int(groups)
    if min(kH, kW, s_h, s_w, d_h, d_w, G) < 1 or min(pt, pb, pl, pr) < 0:
        raise ValueError("conv2d_nhwc: kernel/stride/dilation/groups must be >= 1 and padding >= 0")
    if C_in % G or C_out % G:
        raise ValueError(f"conv2d_nhwc: C_in={C_in} and C_out={C_out} must be divisible by groups={G}")
    H_out = (H + pt + pb - d_h * (kH - 1) - 1) // s_h + 1
    W_out = (W + pl + pr - d_w * (kW - 1) - 1) // s_w + 1
    if H_out < 1 or W_out < 1:
        raise ValueError(f"conv2d_nhwc: empty output ({H_out}x{W_out})")
    tiled = nchw or input_layout == ttnn.TILE_LAYOUT
    win_dtype = window_dtype(input_dtype)
    if win_dtype not in _ELEM_BYTES:
        raise UnsupportedAxisValue(f"conv2d_nhwc: activation dtype {input_dtype} not supported")
    e_act = _ELEM_BYTES[win_dtype]  # window / panel element size
    if (
        not tiled
        and input_memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and input_memory_config.buffer_type == ttnn.BufferType.DRAM
    ):
        # RM sticks are NoC-copied from DRAM into the window: DRAM alignment congruence.
        gather_align = ttnn.get_dram_alignment()
    else:
        # L1 sources (shards, or the untilized rows of a TILE input): L1 alignment congruence.
        gather_align = ttnn.get_l1_alignment()
    Cin_g, Cout_g = C_in // G, C_out // G
    groups_per_band = 1 if G == 1 else min(G, 32 // math.gcd(Cout_g, 32))
    num_bands = -(-G // groups_per_band)
    band_cin = groups_per_band * Cin_g
    band_cout = groups_per_band * Cout_g
    lead = tuple(((b * band_cin * e_act) % gather_align) // e_act for b in range(num_bands))
    tap_stride = -(-(max(lead) + band_cin) // 32) * 32
    tap_tiles = tap_stride // 32
    num_taps = kH * kW
    return ConvGeometry(
        N=N,
        H=H,
        W=W,
        C_in=C_in,
        C_out=C_out,
        kH=kH,
        kW=kW,
        s_h=s_h,
        s_w=s_w,
        pt=pt,
        pb=pb,
        pl=pl,
        pr=pr,
        d_h=d_h,
        d_w=d_w,
        G=G,
        H_out=H_out,
        W_out=W_out,
        e_act=e_act,
        gather_align=gather_align,
        Cin_g=Cin_g,
        Cout_g=Cout_g,
        groups_per_band=groups_per_band,
        num_bands=num_bands,
        band_cin=band_cin,
        band_cout=band_cout,
        lead=lead,
        tap_stride=tap_stride,
        tap_tiles=tap_tiles,
        num_taps=num_taps,
        K_band_tiles=num_taps * tap_tiles,
        N_band_tiles=-(-band_cout // 32),
        sharded=input_memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED,
        tiled=tiled,
        nchw=bool(nchw),
    )


# ---------------------------------------------------------------------------
# prepare_conv2d_weights / prepare_conv2d_bias (op-owned banded, tap-strided K layout)
# ---------------------------------------------------------------------------


def prepare_conv2d_weights(
    torch_weight,
    *,
    input_shape,
    kernel_size,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
    input_dtype,
    input_layout,
    input_memory_config,
    weight_dtype,
    device,
):
    import torch

    C_out = int(torch_weight.shape[0])
    _validate_prepare(
        input_shape,
        C_out,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        input_dtype,
        input_layout,
        input_memory_config,
        weight_dtype,
        with_bias=False,
    )
    g = conv_geometry(
        input_shape,
        C_out,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        input_dtype,
        input_memory_config,
        input_layout,
    )
    if tuple(torch_weight.shape) != (C_out, g.Cin_g, g.kH, g.kW):
        raise ValueError(
            f"prepare_conv2d_weights: weight shape {tuple(torch_weight.shape)} does not match "
            f"{(C_out, g.Cin_g, g.kH, g.kW)}"
        )
    w = torch_weight.to(torch.float32)
    K_rows = g.K_band_tiles * 32
    N_cols = g.N_band_tiles * 32
    mat = torch.zeros(g.num_bands, g.num_taps, g.tap_stride, N_cols, dtype=torch.float32)
    for b in range(g.num_bands):
        for gl in range(g.groups_per_band):
            grp = b * g.groups_per_band + gl
            if grp >= g.G:
                break
            co0 = grp * g.Cout_g
            # [Cout_g, Cin_g, kH, kW] -> [kH*kW, Cin_g, Cout_g]
            blk = w[co0 : co0 + g.Cout_g].permute(2, 3, 1, 0).reshape(g.num_taps, g.Cin_g, g.Cout_g)
            p0 = g.lead[b] + gl * g.Cin_g
            q0 = gl * g.Cout_g
            mat[b, :, p0 : p0 + g.Cin_g, q0 : q0 + g.Cout_g] = blk
    mat = mat.reshape(1, 1, g.num_bands * K_rows, N_cols)
    return ttnn.from_torch(
        mat, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def prepare_conv2d_bias(
    torch_bias,
    *,
    input_shape,
    kernel_size,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
    input_dtype,
    input_layout,
    input_memory_config,
    weight_dtype,
    device,
):
    import torch

    C_out = int(torch_bias.shape[0])
    _validate_prepare(
        input_shape,
        C_out,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        input_dtype,
        input_layout,
        input_memory_config,
        weight_dtype,
        with_bias=True,
    )
    g = conv_geometry(
        input_shape,
        C_out,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        input_dtype,
        input_memory_config,
        input_layout,
    )
    N_cols = g.N_band_tiles * 32
    mat = torch.zeros(1, 1, 32, g.num_bands * N_cols, dtype=torch.float32)
    bias = torch_bias.to(torch.float32)
    for b in range(g.num_bands):
        lo = b * g.band_cout
        hi = min(lo + g.band_cout, C_out)
        mat[0, 0, 0, b * N_cols : b * N_cols + (hi - lo)] = bias[lo:hi]
    return ttnn.from_torch(
        mat, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def conv2d_nhwc(
    input_tensor: ttnn.Tensor,
    weight_tensor: ttnn.Tensor,
    kernel_size,
    *,
    out_channels: int,
    bias: ttnn.Tensor = None,
    stride=1,
    padding=0,
    dilation=1,
    groups: int = 1,
    padding_mode: str = "zeros",
    activation: str = None,
    output_dtype: ttnn.DataType = None,
    output_layout: ttnn.Layout = None,
    memory_config: ttnn.MemoryConfig = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
) -> ttnn.Tensor:
    validate(
        input_tensor,
        weight_tensor,
        kernel_size,
        out_channels=out_channels,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        padding_mode=padding_mode,
        activation=activation,
        output_dtype=output_dtype,
        output_layout=output_layout,
        compute_kernel_config=compute_kernel_config,
    )
    from .conv2d_nhwc_program_descriptor import create_program_descriptor

    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    out_dtype = output_dtype if output_dtype is not None else input_tensor.dtype
    out_layout = output_layout if output_layout is not None else input_tensor.layout

    g = conv_geometry(
        input_tensor.shape,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        input_tensor.dtype,
        input_tensor.memory_config(),
        input_tensor.layout,
    )
    # torch's padding-mode domain: reflect pads < the dim (single reflection), circular pads <= dim.
    if padding_mode == "reflect" and (max(g.pt, g.pb) >= g.H or max(g.pl, g.pr) >= g.W):
        raise ValueError("conv2d_nhwc: reflect padding must be smaller than the input H / W")
    if padding_mode == "circular" and (max(g.pt, g.pb) > g.H or max(g.pl, g.pr) > g.W):
        raise ValueError("conv2d_nhwc: circular padding must not exceed the input H / W")
    exp_w = [1, 1, g.num_bands * g.K_band_tiles * 32, g.N_band_tiles * 32]
    if list(weight_tensor.padded_shape) != exp_w:
        raise ValueError(
            f"conv2d_nhwc: prepared weight shape {list(weight_tensor.padded_shape)} != {exp_w}; "
            "it was prepared for a different conv site"
        )
    if bias is not None:
        exp_b = [1, 1, 32, g.num_bands * g.N_band_tiles * 32]
        if list(bias.padded_shape) != exp_b or bias.dtype != weight_tensor.dtype:
            raise ValueError(
                f"conv2d_nhwc: prepared bias shape {list(bias.padded_shape)} != {exp_b} "
                "(or dtype differs from the weight)"
            )

    device = input_tensor.device()
    out_mem = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape([g.N, g.H_out, g.W_out, g.C_out]), out_dtype, out_layout, device, out_mem
    )
    fuse_relu = activation is not None and str(activation).lower() == "relu"
    desc = create_program_descriptor(g, input_tensor, weight_tensor, bias, output_tensor, cfg, fuse_relu, padding_mode)
    io = [input_tensor, weight_tensor] + ([bias] if bias is not None else []) + [output_tensor]
    return ttnn.generic_op(io, desc)
