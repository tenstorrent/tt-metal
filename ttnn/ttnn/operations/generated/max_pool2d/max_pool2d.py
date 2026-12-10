# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""max_pool2d: two-dimensional max pooling of N channels-last images, called as tt-metal's op is called.

One `ttnn.generic_op` dispatch per call: a reader -> compute -> writer program on a Metal 2.0 ProgramSpec.
Each cluster stages the input pages its windows need (its band; pages of its own shard are read in place),
gathers each window element of a block of output positions into a ring entry of row-major sticks, folds the
K elements with the SFPU max in DEST, and writes the pooled sticks into its own output shard. That is the base
regime, `fold_band` (`fold_band_dram_out` where the result is written to DRAM as it is made); the regimes layered
on it for particular inputs are described in max_pool2d_program_artifacts.py, which builds the program.

Host program: max_pool2d_program_artifacts.py. Kernels: kernels/. The properties of a call: axes.py.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations._op_placement import memory_axes, on_host

from .axes import AXES, input_form, is_sliced, padding4, pooled_hw
from .max_pool2d_program_artifacts import (
    L1_RESERVE_BYTES,
    THREAD_PLAN,
    Geometry,
    create_program_artifacts,
    make_plan,
)


def _generic_op(io, spec, run_args, tensor_indices):
    """ttnn.experimental.generic_op, each tensor parameter bound by name to its entry of io (tensor_indices: name ->
    index in io)."""
    run_args.tensor_args = {name: io[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io, spec, run_args)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS: the properties of a call derived from its tensor's shape and its arguments (axes.py).
# ---------------------------------------------------------------------------

INPUT_TAGGERS = AXES


# ---------------------------------------------------------------------------
# 2. SUPPORTED: the values of each property of a call that the op accepts: what tt-metal's op accepts on Quasar,
#    and float32. How the less obvious ones are served:
#      ceil_mode, dilate      the reader's in-window clamp serves both; the output size drops a last window that would
#                             start beyond the image and its padding, which keeps a real element in every window
#      slices                 a DRAM input pooled in the slices the caller asks for runs regime `fold_band_dram_out`,
#                             which reads from DRAM and writes the [N, H_out, W_out, C] result to DRAM as it goes, so
#                             no slicing of its own is needed; `whole` pools at once, `auto` leaves the choice to the op
#      shard_scheme           the scheme the caller names for the result of an interleaved input: make_plan's split
#                             with the channels cut over the grid's columns for width and block
#      output_memory          the result in the memory config the caller names: interleaved (one full-C page per
#                             position), or sharded (written through its accessor, page column by page column of the
#                             caller's shards)
#      pad, input_form        the kernels use only the top and left padding; a form is a page function of the input
#                             (`Geometry.form`)
#      fp32_dest_acc_en       False is a 16-bit accumulator: the max of bfloat16 values is exact in 16-bit DEST; the
#                             DEST section holds twice the tiles, so `dest_tiles()` raises the block cap n_acc from 3
#                             to 7
#      dtype, output_dtype    float32 in and out: a float32 window ring is unpacked straight to DEST and folded in
#                             sections, the running maxima carried between sections through a ring the compute kernel
#                             owns; the pooled ring holds the result's dtype, so a float32 maximum is rounded once by
#                             the packer to a bfloat16 result
#    float32 with fp32_dest_acc_en=False stays refused in validate() (lossy). A float32 result from a bfloat16 input
#    under fp32_dest_acc_en=False runs DEST 32-bit (`dest_is_32_bit`): the target has no pack of a float32 tile from
#    a 16-bit DEST, and a maximum is a selection, so the result is the same bit for bit.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32],
    "fp32_dest_acc_en": [True, False],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "memory_config": ["DRAM", "L1"],
    "sharding": ["interleaved", "height", "width", "block"],
    "input_form": ["flattened", "nhwc", "hwc", "hw"],
    "batch": ["single", "batched"],
    "channel_alignment": ["tile_aligned", "non_tile_aligned"],
    "window": ["overlapping", "disjoint"],
    "pad": ["padded", "none", "asymmetric"],
    "dilate": ["none", "dilated"],
    "ceil_mode": [False, True],
    "output_memory": [None, "DRAM", "L1", "L1/height", "L1/width", "L1/block"],
    "slices": [None, "height", "width", "whole", "auto"],
    "shard_scheme": [None, "height", "width", "block"],
    "output_dtype": [ttnn.bfloat16, ttnn.float32],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS: combinations of supported values that the op refuses. None.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# Compute config: the default lives here and nowhere else
# ---------------------------------------------------------------------------


def default_compute_kernel_config():
    """What `compute_kernel_config=None` means."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )


def _resolve_config(compute_kernel_config):
    return compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()


# ---------------------------------------------------------------------------
# 4. validate(): refuses a malformed call and a call the op does not support.
# ---------------------------------------------------------------------------

_FLOAT_DTYPES = (ttnn.bfloat16, ttnn.float32)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _pair(name, value):
    """`kernel_size`, `stride` or `dilation` as a tuple of two ints, from a list or a tuple."""
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(_is_int(v) for v in value):
        raise ValueError(f"max_pool2d: {name} must be a list or tuple of two ints, got {value!r}")
    return int(value[0]), int(value[1])


def window_arguments(kernel_size, stride, padding, dilation):
    """(kernel, stride, (top, bottom, left, right), dilation) canonicalized, malformed values rejected.
    The form of a value (a list or a tuple, a padding of two values or of four) is never gated."""
    kernel = _pair("kernel_size", kernel_size)
    stride = _pair("stride", stride)
    dilation = _pair("dilation", dilation)
    if not isinstance(padding, (list, tuple)) or len(padding) not in (2, 4) or not all(_is_int(v) for v in padding):
        raise ValueError(f"max_pool2d: padding must be two or four ints, got {padding!r}")
    pads = padding4(tuple(int(v) for v in padding))
    if any(v < 0 for v in pads):
        raise ValueError(f"max_pool2d: padding must not be negative, got {padding!r}")
    if min(kernel) < 1:
        raise ValueError(f"max_pool2d: kernel_size must be at least 1, got {kernel_size!r}")
    if min(stride) < 1:
        raise ValueError(f"max_pool2d: stride must be at least 1, got {stride!r}")
    if min(dilation) < 1:
        raise ValueError(f"max_pool2d: dilation must be at least 1, got {dilation!r}")
    return kernel, stride, pads, dilation


def validate(
    input_tensor,
    batch_size,
    input_h,
    input_w,
    channels,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode=False,
    *,
    memory_config=None,
    dram_slice_config=None,
    applied_shard_scheme=None,
    deallocate_input=False,
    reallocate_halo_output=True,
    return_indices=False,
    dtype=ttnn.bfloat16,
    output_layout=ttnn.ROW_MAJOR_LAYOUT,
    config_tensor_in_dram=False,
    compute_kernel_config=None,
):
    # --- malformed calls: errors, not support refusals ---
    if on_host(input_tensor) or not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("max_pool2d: the input tensor must be on a device")
    if input_tensor.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"max_pool2d: the op pools float tensors, got {input_tensor.dtype}")
    if return_indices:
        raise ValueError("max_pool2d: return_indices=True is not served")
    if dtype not in _FLOAT_DTYPES:
        raise ValueError(f"max_pool2d: dtype must be bfloat16 or float32, got {dtype}")
    if output_layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"max_pool2d: only a row-major result is served, got {output_layout}")
    kernel, strides, pads, dilations = window_arguments(kernel_size, stride, padding, dilation)
    top, bottom, left, _right = pads
    # More padding than half the kernel could put a whole window in the padding. The padding on the right has no
    # such limit, as in tt-metal's op.
    if top > kernel[0] // 2 or bottom > kernel[0] // 2 or left > kernel[1] // 2:
        raise ValueError(f"max_pool2d: padding {padding!r} exceeds half the kernel {kernel_size!r}")
    for name, value in (("batch_size", batch_size), ("input_h", input_h), ("input_w", input_w), ("channels", channels)):
        if not _is_int(value) or value < 1:
            raise ValueError(f"max_pool2d: {name} must be a positive int, got {value!r}")
    shape = tuple(int(d) for d in input_tensor.shape)
    if len(shape) not in (2, 3, 4):
        raise ValueError(f"max_pool2d: the input must be of rank 2, 3 or 4, got shape {list(shape)}")
    entry = (
        shape,
        batch_size,
        input_h,
        input_w,
        channels,
        kernel,
        strides,
        padding,
        dilations,
        ceil_mode,
        memory_config,
        dram_slice_config,
        applied_shard_scheme,
        deallocate_input,
        reallocate_halo_output,
        dtype,
        config_tensor_in_dram,
    )
    if input_form(entry) == "other":
        raise ValueError(
            f"max_pool2d: shape {list(shape)} is none of the four forms of batch_size={batch_size}, "
            f"input_h={input_h}, input_w={input_w}, channels={channels}"
        )
    out_h, out_w = pooled_hw(input_h, input_w, kernel, strides, pads, dilations, bool(ceil_mode))
    if out_h < 1 or out_w < 1:
        raise ValueError(f"max_pool2d: the window {kernel_size!r} does not fit the padded {input_h}x{input_w} image")
    if ceil_mode not in (True, False):
        raise TypeError(f"max_pool2d: ceil_mode must be a bool, got {ceil_mode!r}")

    placed = memory_axes(input_tensor)  # memory_config and sharding
    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "fp32_dest_acc_en": bool(_resolve_config(compute_kernel_config).fp32_dest_acc_en),
        **placed,
    }
    # The property functions read the objects as given; a non-config object raises TypeError there.
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(entry, axes)

    if axes["shard_scheme"] is not None:
        if axes["shard_scheme"] not in ("height", "width", "block"):
            raise ValueError(f"max_pool2d: applied_shard_scheme must be a sharded layout, got {applied_shard_scheme}")
        if placed["sharding"] != "interleaved":
            raise ValueError("max_pool2d: applied_shard_scheme is for an input that is not sharded")
    if axes["slices"] in ("height", "width") and placed["memory_config"] == "DRAM":
        along = out_h if axes["slices"] == "height" else out_w
        if dram_slice_config.num_slices > along:
            raise ValueError(
                f"max_pool2d: {dram_slice_config.num_slices} slices of an output of {along} along {axes['slices']}"
            )
    if placed["sharding"] != "interleaved":
        orientation = input_tensor.memory_config().shard_spec.orientation
        if orientation != ttnn.ShardOrientation.ROW_MAJOR:
            raise ValueError("max_pool2d: a sharded input must have row-major shard orientation")
    if input_tensor.dtype == ttnn.float32 and not axes["fp32_dest_acc_en"]:
        raise UnsupportedAxisValue("max_pool2d: float32 input with fp32_dest_acc_en=False is refused (lossy)")

    # --- support check ---
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"max_pool2d: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"max_pool2d: unsupported combination: {exc}")
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def max_pool2d(
    input_tensor: ttnn.Tensor,
    batch_size: int,
    input_h: int,
    input_w: int,
    channels: int,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode: bool = False,
    *,
    memory_config: "ttnn.MemoryConfig" = None,
    dram_slice_config: "ttnn.Op2DSliceConfig" = None,
    applied_shard_scheme: "ttnn.TensorMemoryLayout" = None,
    deallocate_input: bool = False,
    reallocate_halo_output: bool = True,
    return_indices: bool = False,
    dtype: ttnn.DataType = ttnn.bfloat16,
    output_layout: ttnn.Layout = ttnn.ROW_MAJOR_LAYOUT,
    config_tensor_in_dram: bool = False,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
) -> ttnn.Tensor:
    geo, config, options = planned_call(
        input_tensor,
        batch_size,
        input_h,
        input_w,
        channels,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
        memory_config=memory_config,
        dram_slice_config=dram_slice_config,
        applied_shard_scheme=applied_shard_scheme,
        deallocate_input=deallocate_input,
        reallocate_halo_output=reallocate_halo_output,
        return_indices=return_indices,
        dtype=dtype,
        output_layout=output_layout,
        config_tensor_in_dram=config_tensor_in_dram,
        compute_kernel_config=compute_kernel_config,
    )
    output = _dispatch(input_tensor, geo, config, **options)
    if deallocate_input and input_tensor.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        # A sharded input only: an interleaved one stays allocated, as with tt-metal's op.
        ttnn.deallocate(input_tensor, force=True)
    return output


def planned_call(
    input_tensor,
    batch_size,
    input_h,
    input_w,
    channels,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode=False,
    *,
    memory_config=None,
    dram_slice_config=None,
    applied_shard_scheme=None,
    deallocate_input=False,
    reallocate_halo_output=True,
    return_indices=False,
    dtype=ttnn.bfloat16,
    output_layout=ttnn.ROW_MAJOR_LAYOUT,
    config_tensor_in_dram=False,
    compute_kernel_config=None,
):
    """A call validated and turned into what the plan is made from: (geometry, compute config, the keyword
    arguments of `_dispatch` / `plan_of`). The entry point and `plan_of_call` both go through it, so a test
    plans exactly the call the op runs."""
    axes = validate(
        input_tensor,
        batch_size,
        input_h,
        input_w,
        channels,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
        memory_config=memory_config,
        dram_slice_config=dram_slice_config,
        applied_shard_scheme=applied_shard_scheme,
        deallocate_input=deallocate_input,
        reallocate_halo_output=reallocate_halo_output,
        return_indices=return_indices,
        dtype=dtype,
        output_layout=output_layout,
        config_tensor_in_dram=config_tensor_in_dram,
        compute_kernel_config=compute_kernel_config,
    )
    # reallocate_halo_output and config_tensor_in_dram are hints about tt-metal's intermediates; this op has
    # neither a halo output nor lookup tables, so it ignores them. A memory_config places the result
    # [1, 1, N*H_out*W_out, C] there: interleaved in DRAM or L1, or sharded in L1 with the config's own shard spec,
    # independent of the op's split. applied_shard_scheme (an interleaved input only) names the result's sharding.
    # A DRAM input with two or more slices along H or W returns the sliced result, [N, H_out, W_out, C] interleaved
    # in DRAM, whatever those two arguments say: regime `fold_band_dram_out` streams it from DRAM to DRAM in one
    # dispatch, its L1 bounded by make_plan's band halving. The slice count itself needs no program of its own.
    # Otherwise the result is sharded in L1: like a sharded input, and by the op's choice for an interleaved one.
    # A config that slices nothing (`whole`: Op2DL1Full or one slice) pools at once; zero slices (`auto`) is the
    # op's choice, as with no config (at once when it fits L1, else the sliced result).
    sliced = is_sliced(axes)
    out_config = memory_config if axes["output_memory"] is not None and not sliced else None
    geo = geometry(
        batch_size,
        input_h,
        input_w,
        channels,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
        form=axes["input_form"],
    )
    return (
        geo,
        _resolve_config(compute_kernel_config),
        {
            "dtype": dtype,
            "sliced": sliced,
            "scheme": None if out_config is not None else axes["shard_scheme"],
            "out_config": out_config,
            "may_slice": axes["slices"] != "whole",
        },
    )


def geometry(
    batch_size, input_h, input_w, channels, kernel_size, stride, padding, dilation, ceil_mode=False, *, form="flattened"
):
    """The call's geometry. `form` is the input tensor's form: it decides how a position's stick is found in the
    input's pages, never what is computed."""
    kernel, strides, pads, dilations = window_arguments(kernel_size, stride, padding, dilation)
    out_h, out_w = pooled_hw(input_h, input_w, kernel, strides, pads, dilations, bool(ceil_mode))
    return Geometry(
        n=batch_size,
        h=input_h,
        w=input_w,
        c=channels,
        kh=kernel[0],
        kw=kernel[1],
        sh=strides[0],
        sw=strides[1],
        dh=dilations[0],
        dw=dilations[1],
        top=pads[0],
        left=pads[2],
        h_out=out_h,
        w_out=out_w,
        form=form,
    )


def _dispatch(
    input_tensor,
    geo,
    compute_config,
    *,
    dtype=ttnn.bfloat16,
    sliced=False,
    scheme=None,
    out_config=None,
    may_slice=True,
    output=None,
    neo_mask=None,
    _l1_reserve_bytes=L1_RESERVE_BYTES,
    _force_regime=None,
    _thread_plan=THREAD_PLAN,
):
    """The one device dispatch. `sliced`: the call asks for the sliced result ([N, H_out, W_out, C] interleaved in
    DRAM). `scheme`: the caller's sharding of the result of an interleaved input, None for the op's own.
    `out_config`: the memory config the caller names for the result (interleaved or sharded), None where the op
    places it. `may_slice`: False when the caller asked for the input pooled at once, so the op's fallback to the
    sliced result is off.

    For tests only: `output` (a preallocated, e.g. sentinel-filled, output of the
    plan's spec), `neo_mask` (see create_program_artifacts), `_l1_reserve_bytes` (inflate the reserve so a
    DRAM input selects regime fold_band_dram_out), `_force_regime` and `_thread_plan` (another (R, C, W))."""
    plan = plan_of(
        input_tensor,
        geo,
        compute_config,
        dtype=dtype,
        sliced=sliced,
        scheme=scheme,
        out_config=out_config,
        may_slice=may_slice,
        _l1_reserve_bytes=_l1_reserve_bytes,
        _force_regime=_force_regime,
        _thread_plan=_thread_plan,
    )
    if output is None:
        output = ttnn.allocate_tensor_on_device(output_spec(plan, dtype), input_tensor.device())
    spec, run_args, tensor_indices, extra_io = create_program_artifacts(
        input_tensor, output, plan, compute_config, neo_mask=neo_mask
    )
    # The per-call buffers (vrow_in_place: the halo buffer) between the input and the result: generic_op
    # returns the last tensor of its io list.
    return _generic_op([input_tensor, *extra_io, output], spec, run_args, tensor_indices)


# For tests: the name of a split (as `max_pool2d_program_artifacts.split_name` names a plan's) that every call
# must run, so that a test reaches the kernels of a split the op would not pick for its call. None: the op picks.
PINNED = None


def plan_of(
    input_tensor,
    geo,
    compute_config,
    *,
    dtype=ttnn.bfloat16,
    sliced=False,
    scheme=None,
    out_config=None,
    may_slice=True,
    split=None,
    _l1_reserve_bytes=L1_RESERVE_BYTES,
    _force_regime=None,
    _thread_plan=THREAD_PLAN,
):
    """The plan of a call: the op's selection (`make_plan`), or the split that `split` (else PINNED) names;
    ValueError when the call cannot run that split. The program builder and `plan_of_call` both plan through
    here."""
    return make_plan(
        input_tensor,
        geo,
        compute_config,
        plan=_thread_plan,
        l1_reserve_bytes=_l1_reserve_bytes,
        force_regime=_force_regime,
        sliced=sliced,
        scheme=scheme,
        out_config=out_config,
        out_dtype=dtype,
        may_slice=may_slice,
        split=PINNED if split is None else split,
    )


def plan_of_call(
    input_tensor,
    batch_size,
    input_h,
    input_w,
    channels,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode=False,
    *,
    split=None,
    **kwargs,
):
    """The plan the op makes for a call, the call given as the entry point takes it; `split` as in `plan_of`.
    Raises what the entry point raises for the call, and ValueError, with the predicate that failed, when the
    split cannot take it."""
    geo, config, options = planned_call(
        input_tensor,
        batch_size,
        input_h,
        input_w,
        channels,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
        **kwargs,
    )
    return plan_of(input_tensor, geo, config, split=split, **options)


def output_spec(plan, dtype):
    return ttnn.TensorSpec(ttnn.Shape(plan.output_shape), dtype, ttnn.ROW_MAJOR_LAYOUT, plan.output_memory)
