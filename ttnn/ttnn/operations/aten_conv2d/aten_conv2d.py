# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_conv2d — torch's 2-D convolution (aten::convolution, transposed=False, two spatial dims) as ONE ttnn op with
ATen semantics: NCHW in, NCHW out, torch-layout weights, bias, stride / padding / dilation / groups.

    out[n, o, y, x] = bias[o]
                      + sum_{c < I/G, i < kh, j < kw} w[o, c, i, j] * xp[n, g*(I/G) + c, y*s_h + i*d_h, x*s_w + j*d_w]

with g = o // (O/G) and xp = x zero-padded by p_h rows above and below and p_w columns left and right. bfloat16:
float32 sums, the result rounded to bfloat16. float32: the matrix unit with float32 accumulation (TF32-grade operands)
by default, the pipeline-default tolerance of the 2026-12-04 accuracy bar; exact float32 accuracy (torch on the CPU /
a GPU with TF32 off) with TT_CONV2D_FP32_SFPU=1 (Refinement 4).

Public entry points (torch-tt on ttnn calls exactly these; anything else in this package is internal):

- aten_conv2d_prepare_weight(weight, *, groups=1, kernel_size=None) -> Conv2dWeight
    `weight` holds torch's weight [O, I/G, kh, kw] on the device: either with that 4-D shape, or as its row-major
    storage [O, I/G*kh*kw] (2-D; then kernel_size=(kh, kw) is required). TILE, DRAM interleaved, the activations'
    dtype (bfloat16 | float32). torch-tt calls it once per weight and caches the result; the result is valid for every
    aten_conv2d call with that weight and groups, whatever x's N / H / W and the stride / padding / dilation. It must
    run on the device (one program; no host round trip).
- aten_conv2d(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1, memory_config=None) -> ttnn.Tensor
    x: (N, C, H, W), TILE, DRAM interleaved, bfloat16 | float32; its tile padding may hold anything (it is never data).
    weight: the Conv2dWeight. bias: [O] (TILE, x's dtype) or None. stride / padding / dilation: int or (h, w); padding
    symmetric per spatial dim, as aten::convolution receives it. Returns (N, O, H_out, W_out), TILE, x's dtype, DRAM
    interleaved (or `memory_config`), zeros in its tile padding. One device program per call.

Errors: ValueError for a malformed call (what torch rejects: wrong ranks / channel counts / groups, mismatched dtypes,
an output smaller than 1x1, non-positive stride / dilation / groups, negative padding, a weight not prepared by
aten_conv2d_prepare_weight). NotImplementedError (ttnn.operations._op_contract.UnsupportedAxisValue / ExcludedCell)
for a well-formed call outside SUPPORTED / EXCLUSIONS, and a SupportRefusal from the plan solve when no window fits L1
(float32 at C_in ~2560 with a tall kernel): torch-tt on ttnn then keeps its composite for that call.

Both entry points are native C++ operations (ttnn/cpp/ttnn/operations/aten_conv2d: the planner, the program
factories and the kernels in device/kernels/). The convolution engine is conv2d_nhwc, run in its NCHW mode:
- aten_conv2d_prepare_weight: one device program (kernels/aten_conv2d_prepare_weight.cpp) writes the core's banded,
  tap-strided K layout from either weight form.
- aten_conv2d: one device program in three phases separated by grid barriers: A converts x's NCHW tiles into an NHWC
  tile scratch (whole-tile reads, channel x pixel tiles gathered from face rows, transposed by compute), B is the
  core on that scratch (TILE in / out), C converts the core's NHWC tile output back into NCHW tiles (transposed by
  compute, rows gathered, zeros in the tile padding). The [O] bias's row 0 becomes the core's bias K-tile on the
  device.
The program is cached in ttnn's program cache; a hit allocates the output / scratch, patches the buffer addresses
(the kernels' only per-call values, kept in their common runtime args) and dispatches.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate(). INVALID lives in
eval/golden_tests/aten_conv2d/feature_spec.py (empty), never here.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

OP = "aten_conv2d"
TILE = 32


# ---------------------------------------------------------------------------
# Argument normalization: torch's conventions, one source for validate(), the prepared weight and the golden axes.py
# ---------------------------------------------------------------------------


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def as_pair(v, name):
    """torch's int-or-pair argument as an (h, w) tuple of ints (a 1-element list expands, as ATen does)."""
    if _is_int(v):
        return (int(v), int(v))
    try:
        t = tuple(v)
    except TypeError:
        raise ValueError(f"{OP}: {name} must be an int or a pair of ints, got {v!r}") from None
    if len(t) == 1:
        t = (t[0], t[0])
    if len(t) != 2 or not all(_is_int(e) for e in t):
        raise ValueError(f"{OP}: {name} must be an int or a pair of ints, got {v!r}")
    return (int(t[0]), int(t[1]))


def conv_output_size(size, k, s, p, d):
    """torch's output extent of one spatial dim."""
    return (size + 2 * p - d * (k - 1) - 1) // s + 1


def canonical_inputs(x_shape, w_shape, stride=1, padding=0, dilation=1, groups=1):
    """The registry's `inputs` tuple of a call: (x_shape, w_shape, stride, padding, dilation, groups), with x_shape =
    torch's (N, C, H, W), w_shape = torch's weight shape (O, I/G, kh, kw), the three pairs as (h, w) tuples of ints and
    groups an int. ValueError for anything torch rejects (aten::convolution's checks)."""
    x_shape = tuple(int(d) for d in x_shape)
    w_shape = tuple(int(d) for d in w_shape)
    if len(x_shape) != 4:
        raise ValueError(f"{OP}: x must be 4-D (N, C, H, W), got shape {x_shape}")
    if len(w_shape) != 4:
        raise ValueError(f"{OP}: the weight must be 4-D (O, I/groups, kh, kw), got shape {w_shape}")
    s, p, d = as_pair(stride, "stride"), as_pair(padding, "padding"), as_pair(dilation, "dilation")
    if not _is_int(groups):
        raise ValueError(f"{OP}: groups must be an int, got {groups!r}")
    groups = int(groups)
    if min(s) < 1:
        raise ValueError(f"{OP}: non-positive stride is not supported (stride={s})")
    if min(d) < 1:
        raise ValueError(f"{OP}: dilation must be positive (dilation={d})")
    if min(p) < 0:
        raise ValueError(f"{OP}: negative padding is not supported (padding={p})")
    if groups < 1:
        raise ValueError(f"{OP}: non-positive groups is not supported (groups={groups})")
    N, C, H, W = x_shape
    O, Ig, kh, kw = w_shape
    if min(N, C, H, W, O, Ig, kh, kw) < 1:
        raise ValueError(
            f"{OP}: zero-size tensors (x {x_shape}, weight {w_shape}) are the caller's: an empty result "
            f"needs no program"
        )
    if O % groups:
        raise ValueError(
            f"{OP}: given groups={groups}, expected the weight to be divisible by {groups} at dimension 0 "
            f"(weight {w_shape})"
        )
    if Ig * groups != C:
        raise ValueError(
            f"{OP}: given groups={groups}, weight of size {list(w_shape)}, expected x {list(x_shape)} to "
            f"have {Ig * groups} channels, but got {C} channels instead"
        )
    ho = conv_output_size(H, kh, s[0], p[0], d[0])
    wo = conv_output_size(W, kw, s[1], p[1], d[1])
    if ho < 1 or wo < 1:
        raise ValueError(
            f"{OP}: calculated output size ({ho} x {wo}) is too small (x {x_shape}, kernel {(kh, kw)}, "
            f"stride {s}, padding {p}, dilation {d})"
        )
    return (x_shape, w_shape, s, p, d, groups)


def output_shape(inputs):
    """(N, O, H_out, W_out) of a canonical inputs tuple."""
    (N, _, H, W), (O, _, kh, kw), s, p, d, _ = inputs
    return (N, O, conv_output_size(H, kh, s[0], p[0], d[0]), conv_output_size(W, kw, s[1], p[1], d[1]))


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — over inputs = canonical_inputs(...) = (x_shape, w_shape, stride, padding, dilation, groups)
# ---------------------------------------------------------------------------


def tag_kernel_mode(inputs, axes):
    """pointwise (1x1) | windowed (any other kernel)."""
    _, (_, _, kh, kw), *_ = inputs
    return "pointwise" if (kh, kw) == (1, 1) else "windowed"


def tag_stride_mode(inputs, axes):
    """unit | strided (any stride > 1, either dim)."""
    return "unit" if tuple(inputs[2]) == (1, 1) else "strided"


def tag_conv_padding(inputs, axes):
    """none | padded (zero padding on either spatial dim: taps that fall outside the image read zeros)."""
    return "none" if tuple(inputs[3]) == (0, 0) else "padded"


def tag_dilation_mode(inputs, axes):
    """unit | dilated."""
    return "unit" if tuple(inputs[4]) == (1, 1) else "dilated"


def tag_groups_mode(inputs, axes):
    """dense (groups 1) | grouped (groups > 1, depthwise included)."""
    return "dense" if inputs[5] == 1 else "grouped"


def tag_channel_alignment(inputs, axes):
    """aligned when C and O are both multiples of 32 (whole tiles along the matmul's K per tap and N), else
    unaligned (e.g. SDXL's conv_in 4 -> 320 and conv_out 320 -> 4, the VAE's 128 -> 3)."""
    (_, C, _, _), (O, _, _, _), *_ = inputs
    return "aligned" if C % TILE == 0 and O % TILE == 0 else "unaligned"


def tag_spatial_alignment(inputs, axes):
    """tile_aligned when H, W, H_out and W_out are all multiples of 32 (no tile padding inside x's or the output's
    planes), else non_aligned."""
    _, _, H, W = inputs[0]
    _, _, ho, wo = output_shape(inputs)
    return "tile_aligned" if all(v % TILE == 0 for v in (H, W, ho, wo)) else "non_aligned"


INPUT_TAGGERS = {
    "kernel_mode": tag_kernel_mode,
    "stride_mode": tag_stride_mode,
    "conv_padding": tag_conv_padding,
    "dilation_mode": tag_dilation_mode,
    "groups_mode": tag_groups_mode,
    "channel_alignment": tag_channel_alignment,
    "spatial_alignment": tag_spatial_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED. One entry per TARGET axis (feature_spec.py). io_format comes first so the refusal names it.
#    - io_format: "nchw" (Refinement 1) = x read and the output written in torch's NCHW TILE form inside the op's one
#      program (the core's NCHW mode: channel x pixel tiles gathered from x, transposed into the window; output tiles
#      transposed and written as NCHW tiles), weights from aten_conv2d_prepare_weight (one device program), the [O]
#      bias's row 0 turned into the core's bias K-tile on the device (aten_conv2d_device.py).
#    - dtype: bfloat16 and float32 (Refinement 4). Both on the matrix unit with float32 accumulation by default: the
#      2026-12-04 accuracy bar (op_requirements.md: the pipeline defaults, float32 PCC >= 0.999 / relative RMS <= 0.01)
#      takes float32's TF32-grade operands (relative RMS ~1.5e-3). Exact float32 (every element within 2^-20 T, the low
#      bits kept) is the opt-in precision mode TT_CONV2D_FP32_SFPU=1: the K-block matmul on the SFPU
#      (kernels/conv2d_nhwc_sfpu_matmul.h) and every other compute stage unpacking straight into DEST, 25-35x the
#      device time. Either way a window that cannot fit L1 (float32 at C_in ~2560 with a tall kernel in the exact mode)
#      is a support refusal, not a crash.
#    - every shape facet: probed passing through the core (NHWC) on the golden shapes at the golden bounds.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "io_format": ["nchw"],
    "dtype": [ttnn.bfloat16, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "bias_mode": ["with_bias", "no_bias"],
    "kernel_mode": ["pointwise", "windowed"],
    "stride_mode": ["unit", "strided"],
    "conv_padding": ["none", "padded"],
    "dilation_mode": ["unit", "dilated"],
    "groups_mode": ["dense", "grouped"],
    "channel_alignment": ["aligned", "unaligned"],
    "spatial_alignment": ["tile_aligned", "non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# The prepared weight
# ---------------------------------------------------------------------------


# The C++ class (ttnn/cpp/ttnn/operations/aten_conv2d): a weight prepared by aten_conv2d_prepare_weight. Opaque to
# callers; `shape` is torch's logical weight shape (O, I/G, kh, kw), `tensor` the op-owned prepared device tensor.
Conv2dWeight = ttnn._ttnn.operations.aten_conv2d.Conv2dWeight


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_FLOAT_DTYPES = (ttnn.bfloat16, ttnn.float32)


def _is_dram_interleaved(memory_config):
    return (
        memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and memory_config.buffer_type == ttnn.BufferType.DRAM
    )


def _check_device_tensor(t, what):
    if not isinstance(t, ttnn.Tensor):
        raise ValueError(f"{OP}: {what} must be a ttnn.Tensor, got {type(t).__name__}")
    if t.storage_type() != ttnn.StorageType.DEVICE:
        raise ValueError(f"{OP}: {what} must be on the device")


def _refuse_outside(axes):
    """SUPPORTED, then EXCLUSIONS: UnsupportedAxisValue / ExcludedCell (both NotImplementedError)."""
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            hint = ""
            raise UnsupportedAxisValue(f"{OP}: {axis}={axes[axis]!r} not in SUPPORTED {allowed}{hint}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"{OP}: unsupported combination (refinement candidate): {exc}")


def call_axes(x, weight_shape, bias, stride, padding, dilation, groups):
    """The registry cell of a well-formed call: tensor / kwarg axes plus every INPUT_TAGGER, in declaration order. Also
    returns the canonical inputs tuple. ValueError for a malformed call."""
    inputs = canonical_inputs(tuple(x.shape), weight_shape, stride, padding, dilation, groups)
    axes = {
        "io_format": "nchw",  # the ATen entry's only form: x read / output written as torch's NCHW
        "dtype": x.dtype,
        "layout": x.layout,
        "bias_mode": "no_bias" if bias is None else "with_bias",
    }
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)
    return axes, inputs


def validate(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1, memory_config=None):
    """aten_conv2d's gate, first line of the entry point. ValueError for a malformed call, then NotImplementedError
    (UnsupportedAxisValue / ExcludedCell) for a cell outside SUPPORTED / EXCLUSIONS or a placement outside TARGET.
    Returns (axes, inputs)."""
    _check_device_tensor(x, "x")
    if not isinstance(weight, Conv2dWeight):
        raise ValueError(
            f"{OP}: weight must be prepared by aten_conv2d_prepare_weight (a Conv2dWeight), got "
            f"{type(weight).__name__}"
        )
    if not _is_int(groups) or int(groups) != weight.groups:
        raise ValueError(f"{OP}: groups={groups!r} but the weight was prepared for groups={weight.groups}")
    axes, inputs = call_axes(x, weight.shape, bias, stride, padding, dilation, groups)
    if weight.dtype != x.dtype:
        raise ValueError(f"{OP}: input type ({x.dtype}) and weight type ({weight.dtype}) should be the same")
    if bias is not None:
        _check_device_tensor(bias, "bias")
        if tuple(int(v) for v in bias.shape) != (weight.out_channels,):
            raise ValueError(
                f"{OP}: given weight of size {list(weight.shape)}, expected bias to be 1-dimensional with "
                f"{weight.out_channels} elements, but got bias of size {list(bias.shape)}"
            )
        if bias.dtype != x.dtype:
            raise ValueError(f"{OP}: input type ({x.dtype}) and bias type ({bias.dtype}) should be the same")
    _refuse_outside(axes)
    # Placements outside TARGET (torch-tt on ttnn keeps every tensor TILE, DRAM interleaved): refuse, never guess.
    if not _is_dram_interleaved(x.memory_config()):
        raise UnsupportedAxisValue(f"{OP}: x must be DRAM interleaved (got {x.memory_config()})")
    if bias is not None and (bias.layout != ttnn.TILE_LAYOUT or not _is_dram_interleaved(bias.memory_config())):
        raise UnsupportedAxisValue(f"{OP}: the bias must be TILE, DRAM interleaved")
    if memory_config is not None and not _is_dram_interleaved(memory_config):
        raise UnsupportedAxisValue(f"{OP}: output memory_config must be DRAM interleaved (got {memory_config})")
    return axes, inputs


# ---------------------------------------------------------------------------
# Public entry points: the registered C++ operations (ttnn/cpp/ttnn/operations/aten_conv2d). They check this
# contract themselves (ValueError / UnsupportedAxisValue / SupportRefusal), plan once per program-cache entry and
# patch only the buffer addresses on a hit.
#   aten_conv2d_prepare_weight(weight, *, groups=1, kernel_size=None) -> Conv2dWeight
#   aten_conv2d(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1, memory_config=None,
#               output_tensor=None, scratch_tensor=None) -> ttnn.Tensor
#   aten_conv2d_scratch_tensor(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1,
#               memory_config=None) -> the scratch tensor a call with these arguments uses
# ---------------------------------------------------------------------------

aten_conv2d_prepare_weight = ttnn.aten_conv2d_prepare_weight
aten_conv2d_scratch_tensor = ttnn.aten_conv2d_scratch_tensor
aten_conv2d = ttnn.aten_conv2d
