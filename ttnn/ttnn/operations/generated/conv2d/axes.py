# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The properties of a conv2d call that are derived from its arguments, and the helpers that read the arguments.

`validate()` computes each property in AXES and checks it against the op's SUPPORTED set, like the properties read
directly from the input tensor (dtype, layout, placement) and from the compute config.

The functions of AXES take an entry, the call's arguments as one tuple in the order of `call_entry`:

    0 input shape    5 batch_size     10 padding         15 memory_config
    1 weight_tensor  6 input_height   11 dilation        16 slice_config
    2 bias_tensor    7 input_width    12 groups          17 return_output_dim
    3 in_channels    8 kernel_size    13 dtype           18 return_weights_and_bias
    4 out_channels   9 stride         14 conv_config

and the properties derived so far.
"""

import ttnn

from ttnn.operations._op_placement import memory_axes

# Positions of an entry (see the module docstring).
WEIGHT, BIAS, DTYPE, CONFIG, MEMORY, SLICE, DIMS, PREPARED = 1, 2, 13, 14, 15, 16, 17, 18


def _tail(value) -> str:
    """`UnaryOpType.RELU` / `TensorMemoryLayout::HEIGHT_SHARDED` -> "relu" / "height_sharded"."""
    return str(getattr(value, "name", value)).replace("::", ".").rsplit(".", 1)[-1].lower()


# ---------------------------------------------------------------------------
# The arguments that are objects, as words
# ---------------------------------------------------------------------------


def activation_word(activation):
    """A fused activation as a word: None, or the name of its op type in lower case ("relu"). One with
    parameters reads as "<name> with parameters", a value the op does not support."""
    if activation is None:
        return None
    name = _tail(getattr(activation, "op_type", activation))
    return name if not list(getattr(activation, "params", None) or []) else f"{name} with parameters"


def shard_layout_word(layout):
    """`conv_config.shard_layout` as a word: None, "height", "block", "width" (or the layout's own name)."""
    return None if layout is None else _tail(layout).replace("_sharded", "")


def config_fields(conv_config) -> dict:
    """The five fields of a `conv_config` that are properties of the call, as words: of None (the defaults) or
    of a `ttnn.Conv2dConfig`. And "reshard": whether the config asks for an input that is sharded already to be
    sharded anew (`reshard_if_not_optimal` or `override_sharding_config`)."""
    if conv_config is None:
        return {
            "activation": None,
            "weights_dtype": None,
            "shard_layout": None,
            "output_layout": ttnn.TILE_LAYOUT,
            "pad_mode": "zeros",
            "reshard": False,
        }
    return {
        "activation": activation_word(conv_config.activation),
        "weights_dtype": conv_config.weights_dtype,
        "shard_layout": shard_layout_word(conv_config.shard_layout),
        "output_layout": conv_config.output_layout,
        "pad_mode": _tail(conv_config.padding_mode),
        "reshard": bool(conv_config.reshard_if_not_optimal or conv_config.override_sharding_config),
    }


class _Placed:
    """What `memory_axes` reads a placement from: something with a `memory_config()`."""

    def __init__(self, config):
        self._config = config

    def memory_config(self):
        return self._config


def memory_word(memory_config):
    """The `memory_config` argument as a word: None, the buffer of an interleaved config ("DRAM", "L1"), or
    "<buffer>/<sharding>" of a sharded one ("L1/height"). Anything that is not a memory config (the word "L1",
    say) is an error."""
    if memory_config is None:
        return None
    if not isinstance(memory_config, ttnn.MemoryConfig):
        raise TypeError(f"conv2d: memory_config must be a ttnn.MemoryConfig or None, got {memory_config!r}")
    placed = memory_axes(_Placed(memory_config))
    if placed["sharding"] == "interleaved":
        return placed["memory_config"]
    return f"{placed['memory_config']}/{placed['sharding']}"


SLICE_TYPES = {
    "l1full": "l1_full",
    "l1_full": "l1_full",
    "dramsliceheight": "dram_height",
    "dram_height": "dram_height",
    "dram_slice_height": "dram_height",
    "dramslicewidth": "dram_width",
    "dram_width": "dram_width",
    "dram_slice_width": "dram_width",
}


def slice_word(slice_config):
    """`slice_config` as a word: None, "l1_full", "dram_height" or "dram_width" (the number of slices is not
    part of it)."""
    if slice_config is None:
        return None
    kind = _tail(slice_config.slice_type)
    return SLICE_TYPES.get(kind, kind)


# ---------------------------------------------------------------------------
# The window and the output's size
# ---------------------------------------------------------------------------


def padding4(padding) -> tuple:
    """`padding` as (top, bottom, left, right): `(ph, pw)` is `(ph, ph, pw, pw)`."""
    padding = tuple(int(p) for p in padding)
    if len(padding) == 2:
        return padding[0], padding[0], padding[1], padding[1]
    if len(padding) != 4:
        raise ValueError(
            f"conv2d: padding must have two values (h, w) or four (top, bottom, left, right), got {padding!r}"
        )
    return padding


def window_of(inputs) -> tuple:
    """(kernel, stride, padding, dilation) of an entry: the kernel, the stride and the dilation as (h, w),
    the padding as (top, bottom, left, right)."""
    pair = lambda value: tuple(int(v) for v in value)  # noqa: E731
    return pair(inputs[8]), pair(inputs[9]), padding4(inputs[10]), pair(inputs[11])


def _output_size(h, w, kernel, stride, padding, dilation) -> tuple:
    top, bottom, left, right = padding
    return (
        (h + top + bottom - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1,
        (w + left + right - dilation[1] * (kernel[1] - 1) - 1) // stride[1] + 1,
    )


def output_dims(inputs) -> tuple:
    """(H_out, W_out) of an entry, rounded down, as torch and tt-metal compute them."""
    return _output_size(inputs[6], inputs[7], *window_of(inputs))


# ---------------------------------------------------------------------------
# The entry of a call, and what its weight is
# ---------------------------------------------------------------------------


def call_entry(
    *,
    input_tensor,
    weight_tensor,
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
    memory_config=None,
    slice_config=None,
    return_output_dim=False,
    return_weights_and_bias=False,
    **others,
):
    """The entry of a call, for the functions of AXES: the op's own arguments as one tuple. (`device` and
    `compute_config` are not part of an entry; they are accepted here and left out.)"""
    return (
        tuple(input_tensor.shape),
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
        dtype,
        conv_config,
        memory_config,
        slice_config,
        return_output_dim,
        return_weights_and_bias,
    )


def weight_of(weight) -> dict:
    """What the weight of a call is: {"form", "dtype", "shape"}. `form` is "host" (a host tensor in row-major
    layout), "rank3" (such a tensor of rank 3), "returned" (a tensor on the device in the form the op gives a
    prepared weight: `[1, 1, K, W]` in tile layout) or, for anything else, a word the op does not support:
    "host in tile layout", "on the device, not prepared"."""
    shape = tuple(weight.shape)
    if _tail(weight.storage_type()) != "host":
        prepared = weight.layout == ttnn.TILE_LAYOUT and len(shape) == 4 and shape[:2] == (1, 1)
        form = "returned" if prepared else "on the device, not prepared"
    elif weight.layout != ttnn.ROW_MAJOR_LAYOUT:
        form = "host in tile layout"
    else:
        form = "rank3" if len(shape) == 3 else "host"
    return {"form": form, "dtype": weight.dtype, "shape": shape}


# ---------------------------------------------------------------------------
# What kind of convolution a call is, and the calls refused by kind
# ---------------------------------------------------------------------------


def output_dtype(inputs, axes):
    """The output's dtype: the `dtype` argument's, or the input's when the call's `dtype_argument` is "same"."""
    return axes["dtype"] if axes["dtype_argument"] == "same" else axes["dtype_argument"]


def is_matmul(inputs, axes) -> bool:
    """Whether the convolution is one matrix product of the input's rows, as tt-metal's conv2d decides it
    (conv2d_utils.cpp, `use_matmul_for_1x1_conv`): a 1x1 kernel, stride 1, no padding, no dilation, and a
    `shard_layout` that is not WIDTH_SHARDED. (`groups` is not consulted.)"""
    kernel, stride, padding, dilation = window_of(inputs)
    return (
        kernel == (1, 1)
        and stride == (1, 1)
        and padding == (0, 0, 0, 0)
        and dilation == (1, 1)
        and axes.get("shard_layout") != "width"
    )


def through_dram(inputs, axes) -> bool:
    """Whether the call is one tt-metal's conv2d runs slice by slice through DRAM, which leaves its output
    interleaved in DRAM: a `slice_config` of a DRAM kind, or none and an input that is not in L1; and not a
    matrix product."""
    slicing = axes.get("slice_config")
    not_in_l1 = axes.get("memory_config", "DRAM") != "L1"
    return (slicing in ("dram_height", "dram_width") or (slicing is None and not_in_l1)) and not is_matmul(inputs, axes)


def rule_refusal(inputs, axes):
    """Why the call is one tt-metal's conv2d refuses by its kind, which this op refuses too, or None: slices
    through DRAM asked of an input in L1, and a row-major output of a block-float dtype."""
    if (
        axes.get("slice_config") in ("dram_height", "dram_width")
        and axes.get("memory_config") == "L1"
        and not is_matmul(inputs, axes)
    ):
        return (
            f"slice_config asks for slices through DRAM ({axes['slice_config']}) and input_tensor is in L1: "
            f"a convolution is sliced from an input in DRAM or on the host"
        )
    if (
        axes.get("output_layout") == ttnn.ROW_MAJOR_LAYOUT
        and not is_matmul(inputs, axes)
        and output_dtype(inputs, axes) == ttnn.bfloat8_b
    ):
        return (
            "conv_config.output_layout is ROW_MAJOR and the output's dtype is bfloat8_b: "
            "a block float exists in tiles only"
        )
    return None


def canonical_device(value, arguments):
    """`device` as the property a call carries: "input", the device the call runs on (the input tensor's own,
    when it is on one), which is what every caller passes."""
    return "input"


# ---------------------------------------------------------------------------
# AXES: the functions that derive a property of the call from its entry
# ---------------------------------------------------------------------------


def tag_window(inputs, axes):
    """The kernel and the stride as one word, "<kernel>_<stride>": the kernel "1x1", "3x3", "square"
    (any other kH == kW) or "rect" (kH != kW); the stride "s1" for (1, 1), "s2" for (2, 2), "s" for any
    other. ("3x3_s1" with the `pad` "same" is the 3x3 convolution that keeps the image's size.)"""
    kernel, stride, _, _ = window_of(inputs)
    kind = {(1, 1): "1x1", (3, 3): "3x3"}.get(kernel, "square" if kernel[0] == kernel[1] else "rect")
    step = {(1, 1): "s1", (2, 2): "s2"}.get(stride, "s")
    return f"{kind}_{step}"


def tag_pad(inputs, axes):
    """same: on each side of H and of W half of what the kernel spans beyond one position,
    `(k - 1)*d/2`, so that with stride 1 the output has the input's size (for a 1x1 kernel: none).
    valid: no padding under a larger kernel. symmetric: any other padding with equal sides.
    asymmetric: top != bottom or left != right."""
    kernel, _, (top, bottom, left, right), dilation = window_of(inputs)
    if top != bottom or left != right:
        return "asymmetric"
    if (2 * top, 2 * left) == (dilation[0] * (kernel[0] - 1), dilation[1] * (kernel[1] - 1)):
        return "same"
    return "valid" if (top, left) == (0, 0) else "symmetric"


def tag_dilate(inputs, axes):
    return "none" if window_of(inputs)[3] == (1, 1) else "dilated"


def tag_groups_mode(inputs, axes):
    """single: groups is 1. depthwise: groups == C_in == C_out. grouped: any other."""
    c_in, c_out, groups = inputs[3], inputs[4], inputs[12]
    return "single" if groups == 1 else "depthwise" if groups == c_in == c_out else "grouped"


def tag_channel_alignment(inputs, axes):
    """tile_aligned: C_in and C_out are both multiples of 32. in_non_aligned: C_in is not.
    out_non_aligned: C_in is, C_out is not."""
    if inputs[3] % 32:
        return "in_non_aligned"
    return "out_non_aligned" if inputs[4] % 32 else "tile_aligned"


def tag_batch(inputs, axes):
    """single: one image. batched: several."""
    return "single" if inputs[5] == 1 else "batched"


def tag_input_shape(inputs, axes):
    """flattened: the input is `[1, 1, N*H*W, C_in]`. nhwc: it is `[N, H, W, C_in]` and not that.
    (A shape that is neither is a malformed call, refused before the properties are read; it reads as
    "mismatched".)"""
    shape, (c_in, n, h, w) = [int(d) for d in inputs[0]], (inputs[3], inputs[5], inputs[6], inputs[7])
    if shape == [1, 1, n * h * w, c_in]:
        return "flattened"
    return "nhwc" if shape == [n, h, w, c_in] else "mismatched"


def tag_weight_form(inputs, axes):
    """host: a host tensor `[C_out, C_in/groups, kH, kW]` that is prepared in its own dtype.
    converted: such a tensor that `conv_config.weights_dtype` has the op convert. rank3: a host tensor
    `[C_out, C_in/groups, kW]`. returned: the weight an earlier call returned. Any other weight reads
    as what it is (`weight_of`), a value the op does not support."""
    weight, wanted = weight_of(inputs[WEIGHT]), config_fields(inputs[CONFIG])["weights_dtype"]
    return "converted" if weight["form"] == "host" and wanted not in (None, weight["dtype"]) else weight["form"]


def tag_weight_dtype(inputs, axes):
    """The dtype of the prepared weights: `conv_config.weights_dtype`, else the weight tensor's."""
    return config_fields(inputs[CONFIG])["weights_dtype"] or weight_of(inputs[WEIGHT])["dtype"]


def tag_bias(inputs, axes):
    return inputs[BIAS] is not None


def tag_dtype_argument(inputs, axes):
    """same: `dtype` is None or the dtype of the input tensor. Otherwise the dtype asked for."""
    return "same" if inputs[DTYPE] is None or inputs[DTYPE] == axes["dtype"] else inputs[DTYPE]


def tag_activation(inputs, axes):
    return config_fields(inputs[CONFIG])["activation"]


def tag_shard_layout(inputs, axes):
    return config_fields(inputs[CONFIG])["shard_layout"]


def tag_output_layout(inputs, axes):
    return config_fields(inputs[CONFIG])["output_layout"]


def tag_pad_mode(inputs, axes):
    return config_fields(inputs[CONFIG])["pad_mode"]


def tag_output_memory(inputs, axes):
    return memory_word(inputs[MEMORY])


def tag_slice_config(inputs, axes):
    return slice_word(inputs[SLICE])


def tag_return_output_dim(inputs, axes):
    return inputs[DIMS]


def tag_return_weights_and_bias(inputs, axes):
    return inputs[PREPARED]


AXES = {
    "window": tag_window,
    "pad": tag_pad,
    "dilate": tag_dilate,
    "groups_mode": tag_groups_mode,
    "channel_alignment": tag_channel_alignment,
    "batch": tag_batch,
    "input_shape": tag_input_shape,
    "weight_form": tag_weight_form,
    "weight_dtype": tag_weight_dtype,
    "bias": tag_bias,
    "dtype_argument": tag_dtype_argument,
    "activation": tag_activation,
    "shard_layout": tag_shard_layout,
    "output_layout": tag_output_layout,
    "pad_mode": tag_pad_mode,
    "output_memory": tag_output_memory,
    "slice_config": tag_slice_config,
    "return_output_dim": tag_return_output_dim,
    "return_weights_and_bias": tag_return_weights_and_bias,
}
