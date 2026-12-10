# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The properties of a fold call that are derived from its arguments, and the two readings of its arguments
the op shares with them: the six numbers of `padding` and the shape of the result.

`validate()` computes each property and checks it against the op's SUPPORTED set, like the properties read
directly from the tensor (dtype, layout, placement).
"""

import ttnn

from ttnn.operations._op_placement import memory_axes


def padding6(padding):
    """`padding` as (top, bottom, left, right, c_front, c_back). Two values (pad_h, pad_w) are
    each on both sides, and neither the two-value nor the four-value form pads channels."""
    if not isinstance(padding, (list, tuple)) or len(padding) not in (2, 4, 6):
        raise ValueError(
            f"fold: padding must be 2, 4 or 6 ints, (pad_h, pad_w), (top, bottom, left, right) or "
            f"(top, bottom, left, right, c_front, c_back), got {padding!r}"
        )
    if any(isinstance(p, bool) or not isinstance(p, int) or p < 0 for p in padding):
        raise ValueError(f"fold: a padding is an int of 0 or more, got {padding!r}")
    values = tuple(padding)
    if len(values) == 2:
        return (values[0], values[0], values[1], values[1], 0, 0)
    return values + (0, 0) if len(values) == 4 else values


def folded_shape(shape, stride_h, stride_w, use_transpose_as_fold=False, padding=(0, 0), collapse_output=False):
    """The shape of the result of a call on a tensor of `shape`: [N, H', W', C'], or
    [1, 1, N*H'*W', C'] with `collapse_output`."""
    n, c, h, w = shape if use_transpose_as_fold else (shape[0], shape[3], shape[1], shape[2])
    top, bottom, left, right, front, back = padding6(padding)
    out = [n, (h + top + bottom) // stride_h, (w + left + right) // stride_w, (c + front + back) * stride_h * stride_w]
    return [1, 1, out[0] * out[1] * out[2], out[3]] if collapse_output else out


# `override_memory_config` is an object, read as a word:
#
#   None (or left out)                                   None
#   an interleaved config                                "DRAM", "L1"
#   a height-sharded config in L1 with a shard spec      "L1/height"
#
# Anything else that is a memory config reads as a word the op does not support ("L1/width", "L1/block",
# "DRAM/height", "L1/nd", and "L1/height/auto" for a sharded config without a shard spec), so it is refused by
# name; anything that is not a memory config is an error.


class _Placed:
    """What memory_axes reads a placement from: something with a `memory_config()`."""

    def __init__(self, config):
        self._config = config

    def memory_config(self):
        return self._config


def memory_word(value):
    """`override_memory_config` as the word of the `output_memory` property."""
    if value is None:
        return None
    if not isinstance(value, ttnn.MemoryConfig):
        raise TypeError(f"fold: override_memory_config must be a ttnn.MemoryConfig or None, got {value!r}")
    placed = memory_axes(_Placed(value))
    if placed["sharding"] == "interleaved":
        return placed["memory_config"]
    word = f"{placed['memory_config']}/{placed['sharding']}"
    sized = getattr(value, "shard_spec", None) is not None
    return word if sized else f"{word}/auto"


# The properties derived from the arguments. `inputs` is the call as a tuple, element by element what ENTRY names:
# the tensor's shape, then the six arguments, `override_memory_config` as the object the caller passed.
ENTRY = (
    "shape",
    "stride_h",
    "stride_w",
    "use_transpose_as_fold",
    "padding",
    "override_memory_config",
    "collapse_output",
)


def entry_value(inputs, name):
    """The element of a call's tuple that the parameter `name` gets ("shape": the tensor's shape)."""
    return inputs[ENTRY.index(name)]


def tag_input_form(inputs, axes):
    """nchw: `use_transpose_as_fold=True`, the tensor is [N, C, H, W]. nhwc: it is [N, H, W, C]."""
    return "nchw" if entry_value(inputs, "use_transpose_as_fold") else "nhwc"


def tag_pad(inputs, axes):
    """`padding`, whichever of its three forms says it. none: nothing is padded. symmetric: the
    same above and below and the same left and right, and no channel before the first (channels
    after the last, or none). asymmetric: anything else."""
    top, bottom, left, right, front, back = padding6(entry_value(inputs, "padding"))
    if not (top or bottom or left or right or front or back):
        return "none"
    return "symmetric" if top == bottom and left == right and not front else "asymmetric"


def tag_output_memory(inputs, axes):
    return memory_word(entry_value(inputs, "override_memory_config"))


def tag_form(inputs, axes):
    """folded: the result is [N, H', W', C']. collapsed: `collapse_output=True`, [1, 1, N*H'*W', C']."""
    return "collapsed" if entry_value(inputs, "collapse_output") else "folded"


AXES = {"input_form": tag_input_form, "pad": tag_pad, "output_memory": tag_output_memory, "form": tag_form}
