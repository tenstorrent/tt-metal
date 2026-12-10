# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The properties of an rms_norm call that are derived from its arguments.

`validate()` computes each of them and checks it against the op's SUPPORTED set, like the properties read
directly from the input tensor and the compute config (dtype, layout, placement, accumulator).

Every function takes `inputs`, the call as a tuple (shape of the input, epsilon, weight, bias,
residual_input_tensor, memory_config, program_config), and `axes`, the properties read so far: the input's
dtype, layout and placement.
"""

import ttnn

from ttnn.operations._op_placement import memory_axes


def rows_and_width(shape):
    """(H, W) of an input: its last two dimensions, a vector read as one row and a scalar as a row
    of one element."""
    shape = (1, 1) + tuple(int(d) for d in shape)
    return shape[-2], shape[-1]


class _Placed:
    """What memory_axes reads a placement from: something with a `memory_config()`."""

    def __init__(self, config):
        self._config = config

    def memory_config(self):
        return self._config


def canonical_memory(value, placement):
    """`memory_config` as a word (`memory_argument`). `placement` says where the call's input is:
    {"memory_config": buffer, "sharding": layout}, as memory_axes gives it.

        None                                                      None
        a config with the input's buffer and memory layout        "input"
        an interleaved config in the other buffer                 "DRAM" / "L1"
        any other config (sharded another way, sharded in DRAM)   "<buffer>/<sharding>", a value the op
                                                                  does not support: refused by name

    Anything that is not a memory config (the word "L1", say) is an error."""
    if value is None:
        return None
    if not isinstance(value, ttnn.MemoryConfig):
        raise TypeError(f"rms_norm: memory_config must be a ttnn.MemoryConfig or None, got {value!r}")
    asked = memory_axes(_Placed(value))
    if asked == {"memory_config": placement["memory_config"], "sharding": placement["sharding"]}:
        return "input"
    if asked["sharding"] == "interleaved":
        return asked["memory_config"]
    return f"{asked['memory_config']}/{asked['sharding']}"


def canonical_program_config(value):
    """`program_config` as a word, read off the object's attributes:

        None                                                        None
        a LayerNormDefaultProgramConfig                              "default"
        a LayerNormShardedMultiCoreProgramConfig, `inplace` false    "sharded"
        a LayerNormShardedMultiCoreProgramConfig, `inplace` true     "inplace"

    Anything else is an error."""
    if value is None:
        return None
    if hasattr(value, "block_w") and hasattr(value, "inplace"):
        return "inplace" if value.inplace else "sharded"
    if hasattr(value, "use_welford"):
        return "default"
    raise TypeError(
        f"rms_norm: program_config must be a LayerNormDefaultProgramConfig, a "
        f"LayerNormShardedMultiCoreProgramConfig or None, got {value!r}"
    )


def tag_alignment(inputs, axes):
    """The alignment of the input. tile_aligned: both H (-2) and W (-1) divisible
    by 32. w_non_aligned: W not divisible by 32. h_non_aligned: W aligned, H not.
    (A vector is one row and a scalar one element: neither H is a multiple of 32.)"""
    rows, width = rows_and_width(inputs[0])
    if width % 32 != 0:
        return "w_non_aligned"
    if rows % 32 != 0:
        return "h_non_aligned"
    return "tile_aligned"


def tag_rank(inputs, axes):
    """The rank of the input, 5 standing for 5 and more."""
    return min(int(len(inputs[0])), 5)


def tag_volume(inputs, axes):
    """Whether the input has elements."""
    return "zero" if 0 in tuple(inputs[0]) else "positive"


def _mode(index, present, absent):
    return lambda inputs, axes: absent if inputs[index] is None else present


def _of_operand(index, attribute):
    """An attribute (dtype, layout) of the weight or the bias; "none" when the argument is None."""
    return lambda inputs, axes: "none" if inputs[index] is None else getattr(inputs[index], attribute)


def tag_residual(inputs, axes):
    """None without a residual; "same_dtype" for one of the input's dtype, "other_dtype" otherwise."""
    residual = inputs[4]
    if residual is None:
        return None
    return "same_dtype" if residual.dtype == axes["dtype"] else "other_dtype"


def tag_memory_argument(inputs, axes):
    """The `memory_config` argument as a word (`canonical_memory`)."""
    return canonical_memory(inputs[5], axes)


def tag_program_config(inputs, axes):
    """The `program_config` argument as a word (`canonical_program_config`)."""
    return canonical_program_config(inputs[6])


AXES = {
    "alignment": tag_alignment,
    "rank": tag_rank,
    "volume": tag_volume,
    "gamma_mode": _mode(2, "gamma", "no_gamma"),
    "gamma_dtype": _of_operand(2, "dtype"),
    "gamma_layout": _of_operand(2, "layout"),
    "beta_mode": _mode(3, "beta", "no_beta"),
    "beta_dtype": _of_operand(3, "dtype"),
    "beta_layout": _of_operand(3, "layout"),
    "residual": tag_residual,
    "memory_argument": tag_memory_argument,
    "program_config": tag_program_config,
}
