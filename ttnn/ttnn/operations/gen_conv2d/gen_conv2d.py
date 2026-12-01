# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_conv2d — general 2D convolution on NHWC activations (registry model).

One native dispatch per call: an on-device sliding-window gather (implicit
im2col, regimes R1 window-cache / R2 direct), tilize, a K-blocked matmul
against the op-owned banded weight layout (bias folded in as one extra
K-block), and an untilize straight into the row-major output.

Entry points: gen_conv2d, prepare_conv2d_weights, prepare_conv2d_bias,
default_compute_kernel_config. All derive the conv geometry through the
single shared `conv_geometry()`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue


# ---------------------------------------------------------------------------
# Argument normalization (same semantics as eval/golden_tests/gen_conv2d/axes.py)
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
    "activation": [
        "none",
        "relu",
        "silu",
        "gelu",
        "sigmoid",
        "tanh",
        "sqrt",
        "relu6",
        "hardsigmoid",
        "exp",
        "log",
        "abs",
        "sign",
        "recip",
        "rsqrt",
        "gelu_tanh",
    ],
    "channel_alignment": ["tile_aligned", "c_in_unaligned", "c_out_unaligned", "both_unaligned"],
    "kernel_mode": ["pointwise", "patchify", "windowed"],
    "stride_mode": ["unit", "strided", "asymmetric"],
    "groups_mode": ["dense", "depthwise", "grouped"],
    "dilation_mode": ["unit", "dilated"],
}

# The native ttnn.conv2d form's own axis: how the weight reaches the call. Gated by the native form
# (gen_conv2d) only. It is NOT a registry axis in SUPPORTED: a registry axis must be tagged on every
# golden cell, which would rename every golden nodeid (the golden suite always passes op_prepared).
NATIVE_SUPPORTED = {
    "weight_form": ["raw", "op_prepared", "native_prepared"],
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


def _check_axes(axes, op_name="gen_conv2d"):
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
    _gate_cell(
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.memory_config(),
        weight_tensor.dtype,
        _geometry_tuple(input_tensor.shape, out_channels, kernel_size, stride, padding, dilation, groups),
        has_bias=bias is not None,
        padding_mode=padding_mode,
        activation=activation,
        output_dtype=output_dtype,
        output_layout=output_layout,
        compute_kernel_config=compute_kernel_config,
    )


def _gate_cell(
    in_dtype,
    in_layout,
    mem,
    weight_dtype,
    geom,
    *,
    has_bias,
    padding_mode,
    activation,
    output_dtype,
    output_layout,
    compute_kernel_config,
    weight_form=None,
    native=False,
):
    """The registry gate on the call's properties (not its tensors), so the native form can refuse a
    host input / raw weight before it uploads anything."""
    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    axes = {
        "dtype": in_dtype,
        "weight_dtype": weight_dtype,
        "output_dtype": output_dtype if output_dtype is not None else in_dtype,
        "layout": in_layout,
        "output_layout": output_layout if output_layout is not None else in_layout,
        "memory_layout": mem.memory_layout,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
        "bias_mode": "with_bias" if has_bias else "no_bias",
        "padding_mode": padding_mode,
        "activation": "none" if activation is None else str(activation).lower(),
    }
    _tag(axes, geom)
    if native and axes["dtype"] == ttnn.float32:
        # The native op runs float32 activations with a 16-bit DEST config as given (its tests compare
        # explicit fp32_dest_acc_en False against True); the registry EXCLUSION binds gen_conv2d_impl only.
        axes["fp32_dest_acc_en"] = True
    _check_axes(axes)
    if weight_form is not None and weight_form not in NATIVE_SUPPORTED["weight_form"]:
        raise UnsupportedAxisValue(
            f"gen_conv2d: weight_form={weight_form!r} not in SUPPORTED {NATIVE_SUPPORTED['weight_form']}"
        )
    for dt, lay, what in (
        (axes["dtype"], axes["layout"], "activation"),
        (axes["output_dtype"], axes["output_layout"], "output"),
    ):
        if dt in _BLOCK_FLOAT and lay != ttnn.TILE_LAYOUT:
            raise UnsupportedAxisValue(f"gen_conv2d: block-float {what} dtype {dt} requires TILE layout")
    if mem.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        # Shards (HEIGHT R7, BLOCK / WIDTH R8 / R9 option A; ROW_MAJOR or COL_MAJOR grid) are consumed
        # from L1 in place. INTERLEAVED activations (DRAM or L1) are read through the accessor.
        if mem.buffer_type != ttnn.BufferType.L1 or mem.shard_spec is None:
            raise UnsupportedAxisValue("gen_conv2d: sharded activations must be L1 shards with a shard spec")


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
    # Native flattened TILE tensors whose tiles span image rows (Refinement 8a; set by the descriptor
    # from the tensors' shapes): input / output tiles hold flat pixels (n*H + h)*W + w.
    in_flat: bool = False
    out_flat: bool = False
    # L1 fallback (Refinement 9): the flat TILE output's lead map on every flat output (any whole-row block
    # start), so blocks of one output row fit where the 32-pixel-aligned row groups do not.
    out_lead: bool = False
    # L1 fallback (Refinement 10): blocks of one output row and part of its width (narrow window).
    narrow: bool = False
    # L1 fallback (Refinement 10a): narrow blocks over a dilation-compact window (only the pixels the taps
    # read: kH x kW tap spans, not the dilated footprint), for blocks whose taps share no pixels.
    compact: bool = False
    # INTERLEAVED activation in L1 (not DRAM): the window fill reads one stick per accessor read.
    in_l1_interleaved: bool = False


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
):
    N, H, W, C_in = (int(d) for d in input_shape)
    C_out = int(out_channels)
    kH, kW = _as_pair(kernel_size)
    s_h, s_w = _as_pair(stride)
    pt, pb, pl, pr = _as_pad4(padding)
    d_h, d_w = _as_pair(dilation)
    G = int(groups)
    if min(kH, kW, s_h, s_w, d_h, d_w, G) < 1 or min(pt, pb, pl, pr) < 0:
        raise ValueError("gen_conv2d: kernel/stride/dilation/groups must be >= 1 and padding >= 0")
    if C_in % G or C_out % G:
        raise ValueError(f"gen_conv2d: C_in={C_in} and C_out={C_out} must be divisible by groups={G}")
    H_out = (H + pt + pb - d_h * (kH - 1) - 1) // s_h + 1
    W_out = (W + pl + pr - d_w * (kW - 1) - 1) // s_w + 1
    if H_out < 1 or W_out < 1:
        raise ValueError(f"gen_conv2d: empty output ({H_out}x{W_out})")
    tiled = input_layout == ttnn.TILE_LAYOUT
    win_dtype = window_dtype(input_dtype)
    if win_dtype not in _ELEM_BYTES:
        raise UnsupportedAxisValue(f"gen_conv2d: activation dtype {input_dtype} not supported")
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
        in_l1_interleaved=input_memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and input_memory_config.buffer_type == ttnn.BufferType.L1,
    )


# ---------------------------------------------------------------------------
# prepare_conv2d_weights / prepare_conv2d_bias (op-owned banded, tap-strided K layout)
# ---------------------------------------------------------------------------


def _weight_matrix(torch_weight, g):
    """OIHW [C_out, Cin_g, kH, kW] -> the op's banded, tap-strided K matrix [1, 1, num_bands*K, N] (fp32)."""
    import torch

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
    return mat.reshape(1, 1, g.num_bands * K_rows, N_cols)


def _bias_matrix(torch_bias, g):
    """[C_out] -> the op's bias K-tile [1, 1, 32, num_bands*N] (row 0 = bias, fp32)."""
    import torch

    N_cols = g.N_band_tiles * 32
    mat = torch.zeros(1, 1, 32, g.num_bands * N_cols, dtype=torch.float32)
    bias = torch_bias.reshape(-1).to(torch.float32)
    for b in range(g.num_bands):
        lo = b * g.band_cout
        hi = min(lo + g.band_cout, g.C_out)
        mat[0, 0, 0, b * N_cols : b * N_cols + (hi - lo)] = bias[lo:hi]
    return mat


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
    mat = _weight_matrix(torch_weight, g)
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
    mat = _bias_matrix(torch_bias, g)
    return ttnn.from_torch(
        mat, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


# ---------------------------------------------------------------------------
# The op's own call form (golden suite, unit tests)
# ---------------------------------------------------------------------------


def gen_conv2d_impl(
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
    return _dispatch(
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
        memory_config=memory_config,
        compute_kernel_config=compute_kernel_config,
    )


def _dispatch(
    input_tensor,
    weight_tensor,
    kernel_size,
    *,
    out_channels,
    bias,
    stride,
    padding,
    dilation,
    groups,
    padding_mode,
    activation,
    output_dtype,
    output_layout,
    memory_config,
    compute_kernel_config,
    input_shape=None,
    flat_output=False,
):
    """Build the one program and dispatch it (one generic_op). `input_shape` is the logical NHWC shape
    when the tensor carries the native flattened [1, 1, N*H*W, C] form; `flat_output` allocates the
    output in the native [1, 1, N*H_out*W_out, C_out] form. Where a flattened TILE tensor's tiles span
    image rows (W % 32 != 0) the descriptor reads / writes it through the flat tile maps."""
    from .gen_conv2d_program_descriptor import create_program_descriptor

    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    out_dtype = output_dtype if output_dtype is not None else input_tensor.dtype
    out_layout = output_layout if output_layout is not None else input_tensor.layout

    g = conv_geometry(
        input_shape if input_shape is not None else input_tensor.shape,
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
        raise ValueError("gen_conv2d: reflect padding must be smaller than the input H / W")
    if padding_mode == "circular" and (max(g.pt, g.pb) > g.H or max(g.pl, g.pr) > g.W):
        raise ValueError("gen_conv2d: circular padding must not exceed the input H / W")
    exp_w = [1, 1, g.num_bands * g.K_band_tiles * 32, g.N_band_tiles * 32]
    w_pad = list(weight_tensor.padded_shape)
    # A native-prepared weight read in place may carry extra (zero, never read) K rows past the op's K.
    if not (
        w_pad == exp_w
        or (
            _OP_PREPARED.in_place(weight_tensor)
            and w_pad[:2] == exp_w[:2]
            and w_pad[3] == exp_w[3]
            and w_pad[2] >= exp_w[2]
        )
    ):
        raise ValueError(
            f"gen_conv2d: prepared weight shape {w_pad} != {exp_w}; it was prepared for a different conv site"
        )
    if bias is not None:
        exp_b = [1, 1, 32, g.num_bands * g.N_band_tiles * 32]
        if list(bias.padded_shape) != exp_b or bias.dtype != weight_tensor.dtype:
            raise ValueError(
                f"gen_conv2d: prepared bias shape {list(bias.padded_shape)} != {exp_b} "
                "(or dtype differs from the weight)"
            )

    device = input_tensor.device()
    out_mem = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    out_shape = [1, 1, g.N * g.H_out * g.W_out, g.C_out] if flat_output else [g.N, g.H_out, g.W_out, g.C_out]
    output_tensor = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, out_layout, device, out_mem)
    act = None if activation is None or str(activation).lower() == "none" else str(activation).lower()
    desc = create_program_descriptor(g, input_tensor, weight_tensor, bias, output_tensor, cfg, act, padding_mode)
    io = [input_tensor, weight_tensor] + ([bias] if bias is not None else []) + [output_tensor]
    return ttnn.generic_op(io, desc)


# ---------------------------------------------------------------------------
# Native ttnn.conv2d form (drop-in): gen_conv2d(*, input_tensor, weight_tensor, device, ...)
# ---------------------------------------------------------------------------


class _PreparedRegistry:
    """Device tensors this op knows, keyed by (buffer address, padded shape, dtype, layout).

    An entry holds the tensor itself, so while that tensor is allocated no other tensor can sit at its
    address: a key hit on an allocated entry is the same buffer. Entries die when the tensor is
    deallocated or when nothing but the registry still references it (ttnn.Tensor takes no weakref)."""

    def __init__(self):
        self._entries = {}

    @staticmethod
    def _key(t):
        return (t.buffer_address(), tuple(t.padded_shape), t.dtype, t.layout)

    def _prune(self):
        import sys

        for k in list(self._entries):
            ref = self._entries[k][0]
            # references: the entry tuple, `ref`, getrefcount's argument
            if not ref.is_allocated() or sys.getrefcount(ref) <= 3:
                del self._entries[k]

    def add(self, t, value=None, in_place=False):
        if t is None:
            return
        self._prune()
        self._entries[self._key(t)] = (t, value, in_place)

    def _entry(self, t):
        if t is None or not ttnn.is_tensor_storage_on_device(t) or not t.is_allocated():
            return None
        e = self._entries.get(self._key(t))
        if e is not None and not e[0].is_allocated():
            del self._entries[self._key(t)]
            return None
        return e

    def get(self, t):
        """The op-ready tensor for `t` (t itself, or its converted form), or None if unknown."""
        e = self._entry(t)
        if e is None:
            return None
        return t if e[1] is None else e[1]

    def in_place(self, t):
        e = self._entry(t)
        return e is not None and e[2]


# Op-ready weights / biases: what this op returned, and native-prepared tensors read in place.
_OP_PREPARED = _PreparedRegistry()
# Native-prepared weights / biases that need a relayout -> the op-prepared tensor made from them.
_NATIVE_CONVERTED = _PreparedRegistry()
# (kind, call key) -> decoded native layout: (logical shape, flat positions, flat OIHW / C_out indices).
_NATIVE_LAYOUTS = {}

_PADDING_MODES = {"Zeros": "zeros", "Replicate": "replicate"}


def _native_arg_checks(in_channels, out_channels, batch_size, kernel_size, stride, dilation, groups, cc):
    """The native op's own argument refusals: same exception type (RuntimeError), same text."""
    s, k = _as_pair(stride), _as_pair(kernel_size)
    if s[0] <= 0 or s[1] <= 0:
        raise RuntimeError(f"stride must be greater than 0, got ({s[0]}, {s[1]})")
    if k[0] <= 0 or k[1] <= 0:
        raise RuntimeError(f"kernel_size must be greater than 0, got ({k[0]}, {k[1]})")
    if in_channels <= 0 or out_channels <= 0:
        raise RuntimeError(f"in_channels ({in_channels}) and out_channels ({out_channels}) must be greater than 0")
    if batch_size <= 0:
        raise RuntimeError("batch_size must be greater than 0")
    if groups <= 0:
        raise RuntimeError("groups must be greater than 0")
    d = _as_pair(dilation)
    if d[0] <= 0 or d[1] <= 0:
        raise RuntimeError(f"dilation must be greater than 0, got ({d[0]}, {d[1]})")
    if cc is not None:
        if cc.act_block_h_override % 32 != 0:
            raise RuntimeError(
                f"Config Error: act_block_h_override ({cc.act_block_h_override}) must be a multiple of 32 (tile height)."
            )
        if cc.act_block_w_div <= 0:
            raise RuntimeError("Config Error: act_block_w_div must be greater than 0.")


_NATIVE_ACTIVATIONS = {
    ttnn.UnaryOpType.RELU: "relu",
    ttnn.UnaryOpType.SILU: "silu",
    ttnn.UnaryOpType.GELU: "gelu",
    ttnn.UnaryOpType.SIGMOID: "sigmoid",
    ttnn.UnaryOpType.TANH: "tanh",
    ttnn.UnaryOpType.SQRT: "sqrt",
    ttnn.UnaryOpType.RELU6: "relu6",
    ttnn.UnaryOpType.HARDSIGMOID: "hardsigmoid",
    ttnn.UnaryOpType.EXP: "exp",
    ttnn.UnaryOpType.LOG: "log",
    ttnn.UnaryOpType.ABS: "abs",
    ttnn.UnaryOpType.SIGN: "sign",
    ttnn.UnaryOpType.RECIP: "recip",
    ttnn.UnaryOpType.RSQRT: "rsqrt",
    ttnn.UnaryOpType.GELU_TANH: "gelu_tanh",
}


def _native_activation(act):
    if act is None:
        return None
    if act.op_type not in _NATIVE_ACTIVATIONS:
        raise UnsupportedAxisValue(f"gen_conv2d: activation={act.op_type} not in SUPPORTED {SUPPORTED['activation']}")
    return _NATIVE_ACTIVATIONS[act.op_type]


def _native_compute_config(compute_config, device):
    """Native DeviceComputeKernelConfig (or a ComputeConfigDescriptor) -> ComputeConfigDescriptor.
    None is the native default, init_device_compute_kernel_config(arch)."""
    src = compute_config if compute_config is not None else ttnn.init_device_compute_kernel_config(device.arch())
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = src.math_fidelity
    cfg.fp32_dest_acc_en = bool(src.fp32_dest_acc_en)
    cfg.math_approx_mode = bool(src.math_approx_mode)
    return cfg


def _host_torch(t):
    return ttnn.to_torch(t).to(__import__("torch").float32)


def _padded_torch(t):
    """The whole padded tensor: native-prepared layouts keep real weights past the logical shape."""
    host = t.cpu()
    if host.dtype in _BLOCK_FLOAT:  # block-float has no row-major form: widen on the host first
        host = ttnn.to_dtype(host, ttnn.float32)
    return host.to_torch_with_padded_shape().to(__import__("torch").float32)


def _native_layout(kind, call, code_shape):
    """Decode the native prepare_conv_weights / prepare_conv_bias layout for this call: prepare an
    index-coded float32 tensor with the same arguments and read it back. Cached per call key.
    Returns (logical shape, positions, sources): native flat element `positions[i]` holds the source
    (OIHW-flat weight / C_out bias) element `sources[i]`."""
    import torch

    key = (kind, call["key"])
    if key in _NATIVE_LAYOUTS:
        return _NATIVE_LAYOUTS[key]
    total = math.prod(code_shape)
    split = 1 << 22  # float32 holds integers exactly below 2^24
    codes = torch.arange(total, dtype=torch.int64)
    parts = [codes % split + 1] + ([codes // split + 1] if total > split else [])
    cc = call["conv_config"]
    saved = cc.weights_dtype
    cc.weights_dtype = ttnn.float32
    decoded = []
    try:
        for part in parts:
            host = ttnn.from_torch(part.to(torch.float32).reshape(code_shape), ttnn.float32)
            if kind == "weight":
                dev = ttnn.prepare_conv_weights(
                    weight_tensor=host, weights_format="OIHW", has_bias=call["has_bias"], **call["prepare_kwargs"]
                )
            else:
                dev = ttnn.prepare_conv_bias(bias_tensor=host, **call["prepare_kwargs"])
            decoded.append(_padded_torch(dev))
            ttnn.deallocate(dev)
    finally:
        cc.weights_dtype = saved
    shape = (tuple(dev.shape), tuple(dev.padded_shape))
    lo = decoded[0].reshape(-1).to(torch.int64)
    positions = (lo != 0).nonzero().flatten()
    sources = lo[positions] - 1
    if len(decoded) > 1:
        sources = sources + (decoded[1].reshape(-1).to(torch.int64)[positions] - 1) * split
    _NATIVE_LAYOUTS[key] = (shape, positions, sources)
    return _NATIVE_LAYOUTS[key]


def _native_to_op(kind, t, call, g, op_dtype, device, prep_kwargs):
    """A native-prepared weight / bias -> the op-ready tensor: the tensor itself when its layout is
    the op's (read in place), else a host relayout through the op's own prepare (once per tensor)."""
    import torch

    for reg in (_OP_PREPARED, _NATIVE_CONVERTED):
        hit = reg.get(t)
        if hit is not None:
            return hit
    if kind == "weight":
        src_shape = (g.C_out, g.Cin_g, g.kH, g.kW)
        code_shape = (call["out_channels"], call["in_channels"] // g.G, g.kH, g.kW)
    else:
        src_shape = code_shape = (call["out_channels"],)
    (shape, padded), positions, sources = _native_layout(
        kind, call, code_shape if kind == "weight" else (1, 1, 1, code_shape[0])
    )
    if (tuple(t.shape), tuple(t.padded_shape)) != (shape, padded):
        raise UnsupportedAxisValue(
            f"gen_conv2d: weight_form=native_prepared {kind} of shape {list(t.shape)} cannot be mapped "
            f"(ttnn.prepare_conv_{'weights' if kind == 'weight' else 'bias'} gives {list(shape)} for this call)"
        )
    if code_shape == src_shape and t.dtype == op_dtype:
        # In place when the native matrix is the op's own: same codes in the op's K rows / N columns.
        R, Cn = padded[-2], padded[-1]
        native = torch.zeros(R * Cn, dtype=torch.int64)
        native[positions] = sources + 1
        native = native.reshape(R, Cn)
        codes = torch.arange(1, math.prod(code_shape) + 1, dtype=torch.float32).reshape(code_shape)
        own = (_weight_matrix(codes, g) if kind == "weight" else _bias_matrix(codes, g)).to(torch.int64)
        own = own.reshape(own.shape[-2], own.shape[-1])
        rows = own.shape[0] if kind == "weight" else 1  # the bias K-tile's rows 1..31 are tile padding (0)
        if Cn == own.shape[1] and R >= rows and torch.equal(native[:rows], own[:rows]):
            _OP_PREPARED.add(t, in_place=True)
            return t
    vals = _padded_torch(t).reshape(-1)
    src = torch.zeros(math.prod(code_shape), dtype=torch.float32)
    src[sources] = vals[positions]
    src = src.reshape(code_shape)
    if kind == "weight":
        if src_shape != code_shape:  # input channels padded past in_channels: zero weight rows
            src = torch.nn.functional.pad(src, (0, 0, 0, 0, 0, src_shape[1] - code_shape[1]))
        op_t = prepare_conv2d_weights(src, weight_dtype=op_dtype, **prep_kwargs)
    else:
        op_t = prepare_conv2d_bias(src.reshape(-1), weight_dtype=op_dtype, **prep_kwargs)
    _NATIVE_CONVERTED.add(t, op_t)
    return op_t


def gen_conv2d(
    *,
    input_tensor,
    weight_tensor,
    device,
    in_channels,
    out_channels,
    batch_size,
    input_height,
    input_width,
    kernel_size,
    stride=(1, 1),
    padding=(0, 0),
    dilation=(1, 1),
    groups=1,
    dtype=None,
    bias_tensor=None,
    conv_config=None,
    compute_config=None,
    memory_config=None,
    slice_config=None,
    return_output_dim=False,
    return_weights_and_bias=False,
):
    """Drop-in for ttnn.conv2d (same signature, same return forms); runs gen_conv2d_impl's one program.

    Divergences from the native op (recorded in op_requirements.md / changelog.md):
      * the output is DRAM interleaved unless `memory_config` (the native L1 path returns L1 shards);
      * the output honors conv_config.output_layout (the native DRAM path returns TILE regardless);
      * slice_config and the conv_config performance hints are accepted and ignored.
    """
    import torch

    cc = conv_config
    _native_arg_checks(in_channels, out_channels, batch_size, kernel_size, stride, dilation, groups, cc)
    N, H, W = int(batch_size), int(input_height), int(input_width)
    G = int(groups)
    activation = _native_activation(cc.activation if cc is not None else None)
    padding_mode = _PADDING_MODES[(cc.padding_mode if cc is not None else ttnn.PaddingMode.Zeros).name]
    out_layout = cc.output_layout if cc is not None else ttnn.TILE_LAYOUT
    cfg = _native_compute_config(compute_config, device)

    # --- input: 4-D NHWC or flattened [1, 1, N*H*W, C]; on device or host (uploaded DRAM interleaved)
    on_device = ttnn.is_tensor_storage_on_device(input_tensor)
    in_mem = input_tensor.memory_config() if on_device else ttnn.DRAM_MEMORY_CONFIG
    shape = [int(d) for d in input_tensor.shape]
    C = shape[-1]
    if len(shape) == 4 and shape[:3] == [N, H, W]:
        flat_in = False
    elif len(shape) == 4 and shape[:2] == [1, 1] and shape[2] == N * H * W:
        flat_in = True
    else:
        raise RuntimeError(
            f"gen_conv2d: input shape {shape} is neither [N, H, W, C] nor [1, 1, N*H*W, C] for "
            f"batch_size={N}, input_height={H}, input_width={W}"
        )
    if C < in_channels:
        raise RuntimeError(f"gen_conv2d: input has {C} channels, fewer than in_channels={in_channels}")
    if C != in_channels and G != 1:
        raise UnsupportedAxisValue("gen_conv2d: channel-padded input (C > in_channels) with groups > 1")
    if out_channels % G or in_channels % G:
        raise RuntimeError(f"gen_conv2d: in_channels / out_channels must be divisible by groups={G}")

    # --- weight / bias form
    kH, kW = _as_pair(kernel_size)
    w_on_device = ttnn.is_tensor_storage_on_device(weight_tensor)
    if not w_on_device:
        weight_form = "raw"
        if weight_tensor.layout != ttnn.ROW_MAJOR_LAYOUT or weight_tensor.dtype not in (ttnn.bfloat16, ttnn.float32):
            raise UnsupportedAxisValue(
                f"gen_conv2d: weight_form=raw needs a bfloat16 / float32 ROW_MAJOR host tensor, got "
                f"{weight_tensor.dtype} {weight_tensor.layout}"
            )
        if [int(d) for d in weight_tensor.shape] != [out_channels, in_channels // G, kH, kW]:
            raise RuntimeError(
                f"gen_conv2d: raw weight shape {list(weight_tensor.shape)} != OIHW "
                f"{[out_channels, in_channels // G, kH, kW]}"
            )
        w_dtype = cc.weights_dtype if cc is not None and cc.weights_dtype is not None else weight_tensor.dtype
    else:
        weight_form = "op_prepared" if _OP_PREPARED.get(weight_tensor) is not None else "native_prepared"
        w_dtype = weight_tensor.dtype
    if bias_tensor is not None and ttnn.is_tensor_storage_on_device(bias_tensor) != w_on_device:
        raise UnsupportedAxisValue("gen_conv2d: weight and bias must both be raw (host) or both prepared")

    out_dtype = dtype if dtype is not None else input_tensor.dtype
    if compute_config is None and input_tensor.dtype == ttnn.float32 and w_dtype == ttnn.float32:
        # The native default for float32 x float32 (get_conv_default_compute_kernel_config).
        cfg.math_fidelity, cfg.math_approx_mode, cfg.fp32_dest_acc_en = ttnn.MathFidelity.HiFi4, True, True
    geom = _geometry_tuple((N, H, W, C), out_channels, (kH, kW), stride, padding, dilation, G)
    _gate_cell(
        input_tensor.dtype,
        input_tensor.layout,
        in_mem,
        w_dtype,
        geom,
        has_bias=bias_tensor is not None,
        padding_mode=padding_mode,
        activation=activation,
        output_dtype=out_dtype,
        output_layout=out_layout,
        compute_kernel_config=cfg,
        weight_form=weight_form,
        native=True,
    )

    # --- device work starts here (every refusal above)
    dev_input = (
        input_tensor if on_device else ttnn.to_device(input_tensor, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    )
    g = conv_geometry(
        (N, H, W, C),
        out_channels,
        (kH, kW),
        stride,
        padding,
        dilation,
        G,
        dev_input.dtype,
        dev_input.memory_config(),
        dev_input.layout,
    )
    prep_kwargs = dict(
        input_shape=(N, H, W, C),
        kernel_size=(kH, kW),
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=G,
        input_dtype=dev_input.dtype,
        input_layout=dev_input.layout,
        input_memory_config=dev_input.memory_config(),
        device=device,
    )
    if weight_form == "raw":
        w_t = _host_torch(weight_tensor)
        if C != in_channels:
            w_t = torch.nn.functional.pad(w_t, (0, 0, 0, 0, 0, C - in_channels))
        op_w = prepare_conv2d_weights(w_t, weight_dtype=w_dtype, **prep_kwargs)
        op_b = None
        if bias_tensor is not None:
            op_b = prepare_conv2d_bias(
                _host_torch(bias_tensor).reshape(-1)[:out_channels], weight_dtype=w_dtype, **prep_kwargs
            )
    else:
        call = dict(
            in_channels=in_channels,
            out_channels=out_channels,
            conv_config=cc if cc is not None else ttnn.Conv2dConfig(),
            has_bias=bias_tensor is not None,
            prepare_kwargs=dict(
                input_memory_config=in_mem,
                input_layout=input_tensor.layout,
                in_channels=in_channels,
                out_channels=out_channels,
                batch_size=N,
                input_height=H,
                input_width=W,
                kernel_size=(kH, kW),
                stride=_as_pair(stride),
                padding=tuple(padding) if not isinstance(padding, int) else (padding, padding),
                dilation=_as_pair(dilation),
                groups=G,
                device=device,
                input_dtype=input_tensor.dtype,
                output_dtype=dtype,
                compute_config=compute_config,
                slice_config=slice_config,
            ),
        )
        call["prepare_kwargs"]["conv_config"] = call["conv_config"]
        call["key"] = repr(
            (
                sorted((k, repr(v)) for k, v in call["prepare_kwargs"].items() if k != "device"),
                call["has_bias"],
                repr(call["conv_config"]),
            )
        )
        op_w = _native_to_op("weight", weight_tensor, call, g, w_dtype, device, prep_kwargs)
        op_b = None
        if bias_tensor is not None:
            op_b = _native_to_op("bias", bias_tensor, call, g, w_dtype, device, prep_kwargs)
    # The native op's own validations of a prepared bias: same dtype as the weight.
    if op_b is not None and op_b.dtype != op_w.dtype:
        raise UnsupportedAxisValue(f"gen_conv2d: bias dtype {op_b.dtype} differs from weight dtype {op_w.dtype}")

    # The native [1, 1, N*H_out*W_out, C_out] form for every output: a flat TILE output whose images start
    # mid-tile is written through the lead map (Refinement 8b).
    flat_out = True
    output = _dispatch(
        dev_input,
        op_w,
        (kH, kW),
        out_channels=out_channels,
        bias=op_b,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=G,
        padding_mode=padding_mode,
        activation=activation,
        output_dtype=out_dtype,
        output_layout=out_layout,
        memory_config=memory_config,
        compute_kernel_config=cfg,
        input_shape=(N, H, W, C) if flat_in else None,
        flat_output=flat_out,
    )
    if not on_device:
        ttnn.deallocate(dev_input)
    elif cc is not None and cc.deallocate_activation and in_mem.buffer_type == ttnn.BufferType.L1:
        ttnn.deallocate(input_tensor)  # the native op frees only an L1 input (no effect on a DRAM one)

    result = [output]
    if return_output_dim:
        result.append((g.H_out, g.W_out))
    if return_weights_and_bias:
        if not _OP_PREPARED.in_place(op_w):
            _OP_PREPARED.add(op_w)
        if op_b is not None and not _OP_PREPARED.in_place(op_b):
            _OP_PREPARED.add(op_b)
        result.append((op_w, op_b))
    return result[0] if len(result) == 1 else tuple(result)
