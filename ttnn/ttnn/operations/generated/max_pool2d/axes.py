# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The properties of a max_pool2d call that are derived from its tensor's shape and its arguments, and the
arithmetic of the call they share with the op: the padding as four values, the output size, the four forms of
the input tensor.

`validate()` computes each property of AXES and checks it against the op's SUPPORTED set, like the properties
read directly from the tensor (dtype, layout, placement) and from the compute config.

A call is passed to these functions as one tuple, the seventeen elements ENTRY names: the tensor's shape, then
sixteen arguments of the call, the objects as the op got them.
"""

import ttnn

from ttnn.operations._op_placement import memory_axes

# ---------------------------------------------------------------------------
# The window and the output size
# ---------------------------------------------------------------------------


def padding4(padding):
    """`padding` as (top, bottom, left, right): a pair (h, w) is each on both sides."""
    padding = tuple(padding)
    if len(padding) == 2:
        return (padding[0], padding[0], padding[1], padding[1])
    if len(padding) != 4:
        raise ValueError(f"max_pool2d: padding must be (h, w) or (top, bottom, left, right), got {padding!r}")
    return padding


def pooled_size(size, kernel, stride, before, after, dilation, ceil_mode):
    """The output size along one dimension. Rounded down; with `ceil_mode` rounded up, less one when
    the last window would then start beyond the image and the padding before it (as torch sizes it)."""
    span = size + before + after - dilation * (kernel - 1) - 1
    if not ceil_mode:
        return span // stride + 1
    out = -(-span // stride) + 1
    return out - 1 if (out - 1) * stride >= size + before else out


def pooled_hw(input_h, input_w, kernel_size, stride, padding, dilation, ceil_mode=False):
    """(H_out, W_out) of a call."""
    top, bottom, left, right = padding4(padding)
    return (
        pooled_size(input_h, kernel_size[0], stride[0], top, bottom, dilation[0], ceil_mode),
        pooled_size(input_w, kernel_size[1], stride[1], left, right, dilation[1], ceil_mode),
    )


# ---------------------------------------------------------------------------
# A call as a tuple
# ---------------------------------------------------------------------------

ENTRY = (
    "shape",
    "batch_size",
    "input_h",
    "input_w",
    "channels",
    "kernel_size",
    "stride",
    "padding",
    "dilation",
    "ceil_mode",
    "memory_config",
    "dram_slice_config",
    "applied_shard_scheme",
    "deallocate_input",
    "reallocate_halo_output",
    "dtype",
    "config_tensor_in_dram",
)


def entry_value(inputs, name):
    """The element of a call's tuple that the parameter `name` gets ("shape": the tensor's shape)."""
    return inputs[ENTRY.index(name)]


def is_sliced(axes):
    """Whether a call returns the sliced result, [N, H_out, W_out, C] interleaved in DRAM: its input is
    interleaved in DRAM and its `dram_slice_config` asks for two or more slices along H or W. (A property a
    call leaves out reads as the default placement, DRAM, and no slice config.)"""
    return axes.get("memory_config", "DRAM") == "DRAM" and axes.get("slices") in ("height", "width")


# ---------------------------------------------------------------------------
# The arguments that are objects, as the words of their properties
# ---------------------------------------------------------------------------


class _Placed:
    """What `memory_axes` reads a placement from: something with a `memory_config()`."""

    def __init__(self, config):
        self._config = config

    def memory_config(self):
        return self._config


def memory_word(value):
    """`memory_config` as the word of the `output_memory` property: None, the buffer of an interleaved config
    ("DRAM", "L1"), or buffer/scheme of a sharded one ("L1/height")."""
    if value is None:
        return None
    if not isinstance(value, ttnn.MemoryConfig):
        raise TypeError(f"max_pool2d: memory_config must be a ttnn.MemoryConfig or None, got {value!r}")
    placed = memory_axes(_Placed(value))
    if placed["sharding"] == "interleaved":
        return placed["memory_config"]
    return f"{placed['memory_config']}/{placed['sharding']}"


def slices_word(value):
    """`dram_slice_config` as the word of the `slices` property."""
    if value is None:
        return None
    if not isinstance(value, ttnn.Op2DSliceConfig):
        raise TypeError(f"max_pool2d: dram_slice_config must be a ttnn.Op2DSliceConfig or None, got {value!r}")
    if value.slice_type == ttnn.Op2DL1Full or value.num_slices == 1:
        return "whole"
    if value.num_slices == 0:
        return "auto"
    return "height" if value.slice_type == ttnn.Op2DDRAMSliceHeight else "width"


def scheme_word(value):
    """`applied_shard_scheme` as the word of the `shard_scheme` property."""
    if value is None:
        return None
    if not isinstance(value, ttnn.TensorMemoryLayout):
        raise TypeError(f"max_pool2d: applied_shard_scheme must be a ttnn.TensorMemoryLayout or None, got {value!r}")
    return str(value).replace("::", ".").rsplit(".", 1)[-1].lower().replace("_sharded", "")


# ---------------------------------------------------------------------------
# AXES: the functions that derive a property from a call's tuple
# ---------------------------------------------------------------------------

FORMS = ("flattened", "nhwc", "hwc", "hw")


def form_shape(form, n, h, w, c):
    """The shape of the tensor that holds N images of H x W positions with C channels in `form`."""
    return {"flattened": (1, 1, n * h * w, c), "nhwc": (n, h, w, c), "hwc": (h, w, c), "hw": (h, w)}[form]


def _window(inputs):
    """(kernel, stride, (top, bottom, left, right), dilation) of a call, each as a tuple."""
    return tuple(inputs[5]), tuple(inputs[6]), padding4(inputs[7]), tuple(inputs[8])


def input_form(inputs):
    """Which of the four forms the call's tensor has for its N, H, W and C: the first that fits, so
    `[1, 1, W, C]` is the flattened form of one image of one row. "other" for a tensor that has none
    of them, which is a malformed call and no supported value."""
    shape = tuple(int(d) for d in inputs[0])
    n, h, w, c = inputs[1:5]
    for form in FORMS:
        fits = n == 1 or form in ("flattened", "nhwc")  # [H, W, C] and [H, W] are one image,
        fits = fits and (c == 1 or form != "hw")  # [H, W] one of one channel
        if fits and shape == form_shape(form, n, h, w, c):
            return form
    return "other"


def tag_input_form(inputs, axes):
    return input_form(inputs)


def tag_batch(inputs, axes):
    """single: one image. batched: several, one after another."""
    return "single" if inputs[1] == 1 else "batched"


def tag_channel_alignment(inputs, axes):
    """tile_aligned: C divisible by 32. C is the last dimension of three of the four forms."""
    return "tile_aligned" if inputs[4] % 32 == 0 else "non_tile_aligned"


def tag_window(inputs, axes):
    """overlapping: neighbouring windows share input elements along H or W
    (the stride is smaller than the extent of the dilated kernel)."""
    kernel, stride, _, dilation = _window(inputs)
    extent = [dilation[i] * (kernel[i] - 1) + 1 for i in (0, 1)]
    return "overlapping" if stride[0] < extent[0] or stride[1] < extent[1] else "disjoint"


def tag_pad(inputs, axes):
    """none: no padding. padded: the same above and below, and the same left and right, whichever
    form says so. asymmetric: four values of which a pair differs."""
    top, bottom, left, right = _window(inputs)[2]
    if not (top or bottom or left or right):
        return "none"
    return "padded" if top == bottom and left == right else "asymmetric"


def tag_dilate(inputs, axes):
    return "dilated" if any(d != 1 for d in _window(inputs)[3]) else "none"


def tag_ceil_mode(inputs, axes):
    return bool(entry_value(inputs, "ceil_mode"))


def tag_output_memory(inputs, axes):
    return memory_word(entry_value(inputs, "memory_config"))


def tag_slices(inputs, axes):
    return slices_word(entry_value(inputs, "dram_slice_config"))


def tag_shard_scheme(inputs, axes):
    return scheme_word(entry_value(inputs, "applied_shard_scheme"))


def tag_output_dtype(inputs, axes):
    return entry_value(inputs, "dtype")


AXES = {
    "input_form": tag_input_form,
    "batch": tag_batch,
    "channel_alignment": tag_channel_alignment,
    "window": tag_window,
    "pad": tag_pad,
    "dilate": tag_dilate,
    "ceil_mode": tag_ceil_mode,
    "output_memory": tag_output_memory,
    "slices": tag_slices,
    "shard_scheme": tag_shard_scheme,
    "output_dtype": tag_output_dtype,
}
