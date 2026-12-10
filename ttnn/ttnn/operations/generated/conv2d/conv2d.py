# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""conv2d: two-dimensional convolution on Quasar, as one `ttnn.generic_op` dispatch.

The convolution is an implicit GEMM, OUT[M, C_out] = windows[M, K] . weight[K, C_out] + bias, cut over a grid of
clusters. A call gets one of several designs, chosen by `planning.plan_of` from where the input is and from the
window:

  WS2D     (conv2d_program_artifacts.py) an input height-sharded in L1: each cluster gathers the windows of its own
           output rows from the input's shards inside the program, its NEOs tilize them and multiply them by a weight
           slice the cluster holds resident, onto the bias, with the fused activation, into a height-sharded L1
           output.
  BAND     an input that is not sharded in L1 (interleaved in L1 or DRAM) is staged once per cluster into an L1 band
           the same gather reads. A convolution whose input is not in L1 leaves its output interleaved in DRAM,
           unless it is a 1x1 matrix product.
  UNBAND   an input in tile layout, wherever it is, is staged per cluster as whole tiles, untilized by the NEOs into
           a row-major band, and gathered from there.
  PADGRID  (conv2d_padgrid.py) a window at stride 1 on whole channel tiles over a height-sharded input is computed on
           a zero-padded output grid from each cluster's padded band, its real rows compacted into the output.
  NEON     (conv2d_neon.py) a 1x1 window at stride 1 on whole channel tiles, the output in L1: a cluster's NEOs are
           dealt over the output channels and work on the same rows, the window unpacked in place from the cluster's
           band.
  KSPLIT   (conv2d_ksplit.py) a 1x1 window at stride 1 on an input from the host: the input channels are cut across
           clusters, the partial sums written to the cluster that owns a block of output channels and added there.
  PLANES   (conv2d_planes.py) a window on whole channel tiles over one image from the host: the op uploads the input
           as tap planes (shifted, decimated, zero-padded copies of the image) into each cluster's L1, where every
           window tile is unpacked in place.

An input from the host is put on the device by the op, where the plan's `host_upload` says: height-sharded into the L1
of the plan's own clusters (the call is then WS2D and the input never crosses DRAM) or, where no such plan fits L1,
interleaved in DRAM (BAND). The weight and the bias are prepared on the host, in the op's own layout, and put in DRAM;
they are returned as the prepared pair.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from ttnn.operations._op_placement import memory_axes, on_host

from . import planning
from .axes import (
    AXES,
    call_entry,
    canonical_device,
    config_fields,
    output_dims,
    padding4,
    rule_refusal,
    slice_word,
    weight_of,
)
from .conv2d_ksplit import KsplitPlan, create_ksplit_artifacts, ksplit_input_memory_config, ksplit_output_memory_config
from .conv2d_neon import NeonPlan, create_neon_artifacts
from .conv2d_padgrid import PadPlan, create_padgrid_artifacts, padgrid_output_memory_config
from .conv2d_planes import PlanesPlan, create_planes_artifacts, planes_upload
from .conv2d_program_artifacts import (
    HOST_L1_SHARDS,
    TILE,
    create_program_artifacts,
    host_input_memory_config,
    output_memory_config,
)


def _generic_op(io, spec, run_args, tensor_indices):
    """ttnn.experimental.generic_op, each tensor parameter bound by name to its entry of io (tensor_indices: name ->
    index in io)."""
    run_args.tensor_args = {name: io[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io, spec, run_args)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS: the properties of a call derived from its arguments (axes.py).
# ---------------------------------------------------------------------------

INPUT_TAGGERS = AXES

# ---------------------------------------------------------------------------
# 2. SUPPORTED: the values of each property of a call that the op accepts.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "fp32_dest_acc_en": [True, False],
    "layout": [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT],
    "memory_config": ["L1", "DRAM", "host"],
    "sharding": ["height", "interleaved"],
    "device": ["input"],
    "window": ["3x3_s1", "1x1_s2", "1x1_s1", "3x3_s2", "square_s1", "square_s2"],
    "pad": ["same", "valid"],
    "dilate": ["none"],
    "groups_mode": ["single"],
    "channel_alignment": ["tile_aligned", "out_non_aligned", "in_non_aligned"],
    "batch": ["single", "batched"],
    "input_shape": ["flattened", "nhwc"],
    "weight_form": ["host"],
    "weight_dtype": [ttnn.bfloat16],
    "bias": [True],
    "dtype_argument": ["same"],
    "activation": [None, "relu"],
    "shard_layout": [None, "height"],
    "output_layout": [ttnn.TILE_LAYOUT],
    "pad_mode": ["zeros"],
    "output_memory": [None],
    "slice_config": [None],
    "return_output_dim": [True],
    "return_weights_and_bias": [True],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS: combinations of supported values that the op refuses. None.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate(): refuses a malformed call and a call the op does not support.
# ---------------------------------------------------------------------------


def default_compute_kernel_config():
    """What `compute_config=None` means: HiFi4, a 32-bit accumulator, no approximation. The one place the default is
    defined."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )


def resolve_compute_config(compute_config):
    """The kernel's `ttnn.ComputeConfigDescriptor`: the three fields read as attributes off whatever was
    passed (a descriptor or tt-metal's device compute kernel config); None resolves through the default factory.
    Fields a descriptor lacks (packer_l1_acc, dst_full_sync_en, the throttle level) are hints, not read."""
    default = default_compute_kernel_config()
    config = compute_config if compute_config is not None else default
    fidelity = getattr(config, "math_fidelity", default.math_fidelity)
    if fidelity == getattr(ttnn.MathFidelity, "Invalid", None):
        fidelity = default.math_fidelity
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity,
        fp32_dest_acc_en=bool(getattr(config, "fp32_dest_acc_en", default.fp32_dest_acc_en)),
        math_approx_mode=bool(getattr(config, "math_approx_mode", default.math_approx_mode)),
    )


def _pair(name, value):
    """A list or tuple of two ints, each at least 1."""
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    ):
        raise TypeError(f"conv2d: {name} must be a list or tuple of two ints, got {value!r}")
    if min(value) < 1:
        raise ValueError(f"conv2d: {name} must be at least 1, got {value!r}")
    return tuple(int(v) for v in value)


def _padding(value):
    """Two or four ints, none negative; as (top, bottom, left, right)."""
    if (
        not isinstance(value, (list, tuple))
        or len(value) not in (2, 4)
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    ):
        raise TypeError(f"conv2d: padding must be a list or tuple of two or four ints, got {value!r}")
    if min(value) < 0:
        raise ValueError(f"conv2d: padding must not be negative, got {value!r}")
    return padding4(value)


def _positive(name, value):
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"conv2d: {name} must be an int, got {value!r}")
    if value < 1:
        raise ValueError(f"conv2d: {name} must be at least 1, got {value}")


def _check_malformed(
    *,
    input_tensor,
    weight_tensor,
    bias_tensor,
    in_channels,
    out_channels,
    batch_size,
    input_height,
    input_width,
    kernel_size,
    stride,
    padding,
    dilation,
    groups,
    conv_config,
    slice_config,
):
    """The malformed calls: arguments of the wrong type or out of range, and calls that disagree with themselves
    (TypeError, ValueError)."""
    for name, value in (
        ("in_channels", in_channels),
        ("out_channels", out_channels),
        ("batch_size", batch_size),
        ("input_height", input_height),
        ("input_width", input_width),
        ("groups", groups),
    ):
        _positive(name, value)
    kernel, stride_, dilation_ = _pair("kernel_size", kernel_size), _pair("stride", stride), _pair("dilation", dilation)
    pad = _padding(padding)
    # groups must divide both channel counts
    if in_channels % groups or out_channels % groups:
        raise ValueError(
            f"conv2d: groups={groups} must divide in_channels={in_channels} and out_channels={out_channels}"
        )
    # the input tensor's shape against the dimensions the call states; a window that fits the padded image
    shape = [int(d) for d in input_tensor.shape]
    flattened = [1, 1, batch_size * input_height * input_width, in_channels]
    nhwc = [batch_size, input_height, input_width, in_channels]
    if len(shape) != 4 or shape not in (flattened, nhwc):
        raise ValueError(f"conv2d: input_tensor is {shape}, expected {flattened} or {nhwc}")
    h_out = (input_height + pad[0] + pad[1] - dilation_[0] * (kernel[0] - 1) - 1) // stride_[0] + 1
    w_out = (input_width + pad[2] + pad[3] - dilation_[1] * (kernel[1] - 1) - 1) // stride_[1] + 1
    if h_out < 1 or w_out < 1:
        raise ValueError(f"conv2d: the window ({kernel}, dilation {dilation_}) does not fit the padded image")
    # a host weight and a host bias: dtype, shape, layout
    weight = weight_of(weight_tensor)
    if weight["form"] in ("host", "rank3"):
        if weight["dtype"] not in (ttnn.bfloat16, ttnn.float32):
            raise TypeError(f"conv2d: a host weight must be bfloat16 or float32, got {weight['dtype']}")
        expected = [out_channels, in_channels // groups] + ([kernel[1]] if weight["form"] == "rank3" else list(kernel))
        if weight["form"] == "rank3" and kernel[0] != 1:
            raise ValueError(f"conv2d: a rank-3 weight needs kernel_size (1, kW), got {kernel}")
        if list(weight["shape"]) != expected:
            raise ValueError(f"conv2d: weight_tensor is {list(weight['shape'])}, expected {expected}")
    elif weight["form"] == "host in tile layout":
        raise ValueError("conv2d: a host weight must be in row-major layout")
    if bias_tensor is not None and on_host(bias_tensor):
        if list(bias_tensor.shape) != [1, 1, 1, out_channels]:
            raise ValueError(f"conv2d: bias_tensor is {list(bias_tensor.shape)}, expected [1, 1, 1, {out_channels}]")
        if bias_tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError("conv2d: a host bias must be in row-major layout")
        if bias_tensor.dtype not in (ttnn.bfloat16, ttnn.float32):
            raise TypeError(f"conv2d: a host bias must be bfloat16 or float32, got {bias_tensor.dtype}")
    # the fields of conv_config that pin tt-metal's sharding: accepted, when they are consistent
    if conv_config is not None:
        core_grid = getattr(conv_config, "core_grid", None)
        if getattr(conv_config, "override_sharding_config", False) and (
            core_grid is None or getattr(conv_config, "shard_layout", None) is None
        ):
            raise ValueError("conv2d: override_sharding_config needs core_grid and shard_layout")
        if getattr(conv_config, "override_output_sharding_config", False):
            scheme = config_fields(conv_config)["shard_layout"]
            if scheme is None and memory_axes(input_tensor, host=True)["sharding"] in (
                "height",
                "block",
                "width",
            ):
                scheme = memory_axes(input_tensor, host=True)["sharding"]
            if core_grid is None or scheme != "block":
                raise ValueError(
                    "conv2d: override_output_sharding_config needs core_grid and a block-sharded convolution"
                )
    # more DRAM slices than the output can be cut into
    kind = slice_word(slice_config)
    if kind in ("dram_height", "dram_width"):
        slices = int(getattr(slice_config, "num_slices", 0) or 0)
        tiled = config_fields(conv_config)["output_layout"] == ttnn.TILE_LAYOUT
        most = h_out if kind == "dram_height" else (-(-w_out // TILE) if tiled else w_out)
        if slices > most:
            raise ValueError(f"conv2d: {slices} slices exceed the {most} an output of {h_out} x {w_out} is cut into")


def validate(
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
    """Refuse a malformed call (TypeError, ValueError), then a call that tt-metal's conv2d refuses by its kind
    (`rule_refusal`) and anything outside SUPPORTED or inside EXCLUSIONS (NotImplementedError). The properties checked
    are the input tensor's, the compute config's accumulator, and those AXES derives from `call_entry(...)`. Returns
    the call's properties."""
    arguments = dict(
        input_tensor=input_tensor,
        weight_tensor=weight_tensor,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        dtype=dtype,
        bias_tensor=bias_tensor,
        conv_config=conv_config,
        memory_config=memory_config,
        slice_config=slice_config,
        return_output_dim=return_output_dim,
        return_weights_and_bias=return_weights_and_bias,
    )
    _check_malformed(
        input_tensor=input_tensor,
        weight_tensor=weight_tensor,
        bias_tensor=bias_tensor,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        conv_config=conv_config,
        slice_config=slice_config,
    )
    for name, flag in (("return_output_dim", return_output_dim), ("return_weights_and_bias", return_weights_and_bias)):
        if not isinstance(flag, bool):
            raise TypeError(f"conv2d: {name} must be a bool, got {flag!r}")
    config = resolve_compute_config(compute_config)
    entry = call_entry(**arguments)
    axes = {
        "dtype": input_tensor.dtype,
        "fp32_dest_acc_en": bool(config.fp32_dest_acc_en),
        "layout": input_tensor.layout,
        **memory_axes(input_tensor, host=True),  # a host input is accepted: the op puts it on the device
        "device": canonical_device(device, arguments),
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(entry, axes)

    refusal = rule_refusal(entry, axes)
    if refusal:
        raise NotImplementedError(f"conv2d: {refusal}")
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"conv2d: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"conv2d: unsupported combination: {exc}")
    return axes


# ---------------------------------------------------------------------------
# Weight and bias preparation: the op's own layout, in DRAM
# ---------------------------------------------------------------------------


def prepare_weight(weight_tensor, kernel, weight_dtype, device, padded_taps=False):
    """`[C_out, C_in, kH, kW]` (or `[C_out, C_in, kW]`) on the host -> `[1, 1, K_pad, C_out_pad]` in tile layout,
    interleaved in DRAM: row `(a*kW + b)*C_in + c` is `weight[:, c, a, b]` (tap-major, as the gather fills the
    windows), zeros in the padding. With `padded_taps` (regime TAPS: the plan's Geometry.taps_regime)
    every tap is padded to whole tiles: row `(a*kW + b)*ceil32(C_in) + c`, zero rows for `c >= C_in`, `K_pad =
    kH*kW*ceil32(C_in)`: the values the fused unit reads behind a stick meet those zero rows. Where C_in is a multiple
    of 32, and for a one-tap window, the two layouts are one. The argument is not modified. A weight that comes back
    prepared (a device tensor, `[1, 1, K, W]` in tile layout, as a call returns it) is taken as it is:
    planning.plan_of reads the form it was laid out for from its rows and plans the call with that form."""
    if not on_host(weight_tensor):
        return weight_tensor
    import torch  # not at module level: ttnn's own modules import torch where they use it

    w = ttnn.to_torch(weight_tensor)
    if w.dim() == 3:
        w = w.unsqueeze(2)
    c_out = w.shape[0]
    taps_first = w.permute(2, 3, 1, 0)  # [kH, kW, C_in, C_out]
    if padded_taps:
        taps_first = torch.nn.functional.pad(taps_first, (0, 0, 0, -(-w.shape[1] // TILE) * TILE - w.shape[1]))
    matrix = taps_first.reshape(kernel[0] * kernel[1] * taps_first.shape[2], c_out)
    k_pad, c_pad = -(-matrix.shape[0] // TILE) * TILE, -(-c_out // TILE) * TILE
    matrix = torch.nn.functional.pad(matrix, (0, c_pad - c_out, 0, k_pad - matrix.shape[0]))
    return ttnn.from_torch(
        matrix.reshape(1, 1, k_pad, c_pad).contiguous(),
        dtype=weight_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def prepare_bias(bias_tensor, weight_dtype, device):
    """`[1, 1, 1, C_out]` on the host -> `[1, 1, 1, C_out_pad]` in tile layout, interleaved in DRAM (row 0 of each
    tile is the bias, the tile's other rows are zero padding)."""
    if bias_tensor is None or not on_host(bias_tensor):  # none, or the bias a call returned
        return bias_tensor
    import torch

    b = ttnn.to_torch(bias_tensor).reshape(1, 1, 1, -1)
    c_out = b.shape[-1]
    b = torch.nn.functional.pad(b, (0, -(-c_out // TILE) * TILE - c_out))
    return ttnn.from_torch(
        b.contiguous(),
        dtype=weight_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


# ---------------------------------------------------------------------------
# Public entry point (every parameter keyword-only)
# ---------------------------------------------------------------------------


def conv2d(
    *,
    input_tensor: ttnn.Tensor,
    weight_tensor: ttnn.Tensor,
    device,
    in_channels: int,
    out_channels: int,
    batch_size: int,
    input_height: int,
    input_width: int,
    kernel_size,
    stride=(1, 1),
    padding=(0, 0),
    dilation=(1, 1),
    groups: int = 1,
    dtype: ttnn.DataType = None,
    bias_tensor: ttnn.Tensor = None,
    conv_config=None,
    compute_config: ttnn.ComputeConfigDescriptor = None,
    memory_config=None,
    slice_config=None,
    return_output_dim: bool = False,
    return_weights_and_bias: bool = False,
):
    arguments = dict(
        input_tensor=input_tensor,
        weight_tensor=weight_tensor,
        device=device,
        in_channels=in_channels,
        out_channels=out_channels,
        batch_size=batch_size,
        input_height=input_height,
        input_width=input_width,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        dtype=dtype,
        bias_tensor=bias_tensor,
        conv_config=conv_config,
        compute_config=compute_config,
        memory_config=memory_config,
        slice_config=slice_config,
        return_output_dim=return_output_dim,
        return_weights_and_bias=return_weights_and_bias,
    )
    return _run(arguments)


def _run(arguments, *, plan=None, tag_threads=False):
    """The call after `validate`: plan, prepared pair, output, one dispatch. `plan` (a test pins a plan) and
    `tag_threads` (the thread-plan probe of conv2d_program_artifacts) are test hooks; the public entry passes
    neither."""
    axes = validate(**arguments)
    input_tensor, conv_config = arguments["input_tensor"], arguments["conv_config"]
    config = resolve_compute_config(arguments["compute_config"])
    kernel = tuple(int(k) for k in arguments["kernel_size"])
    fields = config_fields(conv_config)

    # The plan first (it may refuse the call), then the prepared pair, the output, and the one dispatch.
    plan = plan or planning.plan_of(**arguments)
    padgrid = isinstance(plan, PadPlan)  # regime PADGRID (conv2d_padgrid)
    neon = isinstance(plan, NeonPlan)  # regime NEON (conv2d_neon)
    host = on_host(input_tensor)
    target = arguments["device"] if host else input_tensor.device()
    grid = target.compute_with_storage_grid_size()
    # The output before the op's own copy of a host input: it lies in L1 where it would without that copy, which is
    # freed after the dispatch and leaves no hole under it.
    h_out, w_out = output_dims(
        call_entry(**{k: v for k, v in arguments.items() if k not in ("device", "compute_config")})
    )
    out_shape = [1, 1, arguments["batch_size"] * h_out * w_out, arguments["out_channels"]]
    ksplit = isinstance(plan, KsplitPlan)  # regime KSPLIT (conv2d_ksplit)
    out_config = (
        padgrid_output_memory_config(plan, grid)
        if padgrid
        else ksplit_output_memory_config(plan)
        if ksplit
        else output_memory_config(plan, grid)
    )
    output = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(ttnn.Shape(out_shape), input_tensor.dtype, ttnn.TILE_LAYOUT, out_config), target
    )
    # A host input is put on the device by a buffer write (no dispatch), where the plan's knob `host_upload` says:
    # height-sharded into the L1 of the plan's own clusters, M group m's rows dealt over the group's g_n
    # clusters, and the program reads it there (WS2D; UNBAND for a tile-layout input); or interleaved in DRAM (BAND).
    planes = isinstance(plan, PlanesPlan)  # regime PLANES (conv2d_planes): the input uploaded as tap planes
    staged = None
    if host:
        staged = (
            planes_upload(input_tensor, plan, target)
            if planes
            else ttnn.to_device(
                input_tensor,
                target,
                memory_config=ksplit_input_memory_config(plan) if ksplit else host_input_memory_config(plan, grid),
            )
        )
        input_tensor = staged
        if (
            plan.geo.host_upload == HOST_L1_SHARDS
            and not plan.geo.tiled
            and int(staged.buffer_aligned_page_size()) != plan.geo.in_pitch
        ):
            raise RuntimeError(
                f"conv2d: the input's L1 pages are {int(staged.buffer_aligned_page_size())} B apart, "
                f"the plan was sized for {plan.geo.in_pitch} B"
            )
    weight = prepare_weight(
        arguments["weight_tensor"], kernel, axes["weight_dtype"], target, padded_taps=plan.geo.taps_regime
    )
    bias = prepare_bias(arguments["bias_tensor"], axes["weight_dtype"], target)
    create = (
        create_padgrid_artifacts
        if padgrid
        else create_neon_artifacts
        if neon
        else create_ksplit_artifacts
        if ksplit
        else create_planes_artifacts
        if planes
        else create_program_artifacts
    )
    spec, run_args, tensor_indices = create(
        input_tensor, weight, bias, output, config, plan, activation=fields["activation"], tag_threads=tag_threads
    )
    io = [input_tensor, weight] + ([bias] if bias is not None else []) + [output]
    output = _generic_op(io, spec, run_args, tensor_indices)
    if staged is not None:
        ttnn.deallocate(staged)

    # conv_config.deallocate_activation: the caller gave the input up (an input on the device, not in DRAM; one in
    # DRAM stays allocated, as tt-metal's conv2d leaves it). The caller's tensor: a host
    # input is left as it is, and the op's own copy of it is freed above wherever it was put.
    given = arguments["input_tensor"]
    if (
        getattr(conv_config, "deallocate_activation", False)
        and not on_host(given)
        and memory_axes(given)["memory_config"] != "DRAM"
    ):
        ttnn.deallocate(given)

    result = [output]
    if arguments["return_output_dim"]:
        result.append((int(h_out), int(w_out)))
    if arguments["return_weights_and_bias"]:
        result.append((weight, bias))
    return result[0] if len(result) == 1 else tuple(result)
