# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The properties of an add call that are derived from its shapes and from its object arguments.

`validate()` computes each of them with `call_axes()` and checks it against the op's SUPPORTED set, like the
properties read directly from the first operand and the compute config (dtype, layout, placement, fp32_dest_acc_en).

The arguments that are objects are read as words first:

    memory_config       None; "DRAM" or "L1" for an interleaved config; "L1/height", "L1/width", "L1/block" for a
                        sharded one, with "/auto" when it has no shard spec          (memory_word)
    output_tensor       None; "a" when it is the first operand; else where the tensor is, as above   (output_word)
    the three lists of  None; the activations' names joined by "+" ("relu", "tanh+square"); "other" for a list with
    activations         anything but the six without parameters                     (activations_word)
"""

import ttnn

from ttnn.operations._op_placement import memory_axes

# Quasar's block formats, in tt-metal's order (ttnn.MX_DTYPES): 32 values share one scale.
MX = [
    ttnn.mxfp8_e4m3,
    ttnn.mxfp8_e5m2,
    ttnn.mxfp6_e2m3,
    ttnn.mxfp6_e3m2,
    ttnn.mxfp4,
    ttnn.mxint8,
    ttnn.mxint4,
    ttnn.mxint2,
]
SHARDED = ("height", "width", "block")
# A sharded memory config without a shard spec, as words.
UNSIZED = tuple(f"L1/{sharding}/auto" for sharding in SHARDED)
# The activations a caller can fuse, by the name of their `ttnn.UnaryOpType`.
ACTIVATIONS = ("relu", "silu", "gelu", "tanh", "sigmoid", "square")


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# --- memory_config ---


def is_memory_config(value):
    """Whether `value` is a memory config object."""
    return isinstance(value, ttnn.MemoryConfig)


class _Placed:
    """What memory_axes reads a placement from: something with a `memory_config()`."""

    def __init__(self, config):
        self._config = config

    def memory_config(self):
        return self._config


def placement_word(buffer, sharding):
    """A placement as one word: "DRAM", "L1", "L1/height"."""
    return buffer if sharding == "interleaved" else f"{buffer}/{sharding}"


def where(tensor):
    """Where a tensor on the device is, as one word."""
    placed = memory_axes(tensor)
    return placement_word(placed["memory_config"], placed["sharding"])


def memory_word(value):
    """A `memory_config` argument as its word: None; "DRAM" or "L1" for an interleaved config; for
    a sharded one "<buffer>/<sharding>", with "/auto" when it has no shard spec. Anything that is
    not a memory config (the word "L1", say) is an error. A config sharded in DRAM or ND-sharded
    reads as "DRAM/height" or "L1/nd", words the op does not support, so it is refused by name."""
    if value is None:
        return None
    if not is_memory_config(value):
        raise TypeError(f"add: memory_config must be a ttnn.MemoryConfig or None, got {value!r}")
    placed = memory_axes(_Placed(value))
    word = placement_word(placed["memory_config"], placed["sharding"])
    sized = getattr(value, "shard_spec", None) is not None
    return word if placed["sharding"] == "interleaved" or sized else f"{word}/auto"


# --- output_tensor ---


def same_tensor(result, tensor):
    """Whether `result` is `tensor`: the object itself, or another handle of its device buffer (what
    tt-metal's binding returns for a tensor the caller passed in). Two tensors on a device share a
    buffer when they are placed alike at the same address."""
    if result is tensor:
        return True
    try:
        return where(result) == where(tensor) and result.buffer_address() == tensor.buffer_address()
    except Exception:  # noqa: BLE001 — not a device tensor, or one with no single address
        return False


def output_word(value, input_tensor_a):
    """An `output_tensor` argument as its word: None; "a" when it is the first operand; else where
    the tensor is ("DRAM", "L1/block"). The tensor alone does not say whether it is the first
    operand, so it is read with that operand beside it."""
    if value is None:
        return None
    return "a" if same_tensor(value, input_tensor_a) else where(value)


# --- the three lists of activations ---


def activation_names(value):
    """A list of fused activations as names of ACTIVATIONS, in order: [] for None or an empty list,
    and None where an entry is not one of the six without parameters. `value` is the argument as a
    call has it, a list of `ttnn.UnaryWithParam` (which has `op_type` and `params`) or of bare
    `ttnn.UnaryOpType`."""
    if value is None:
        return []
    names = []
    for entry in value:
        name = str(getattr(getattr(entry, "op_type", entry), "name", "")).lower()
        if name not in ACTIVATIONS or list(getattr(entry, "params", None) or ()):
            return None
        names.append(name)
    return names


def activations_word(value):
    """A list of fused activations as its word: None for no activation, the names joined by "+"
    ("relu", "tanh+square"), and "other" for a list with anything but the six activations."""
    names = activation_names(value)
    if names is None:
        return "other"
    return "+".join(names) or None


def activation_word(word):
    """The value of one of the three activation properties, from the list's word: None (no activation),
    "relu" (one RELU), "chain" (any other list of the six activations), "other" (anything else: a
    value the op does not support, so it is refused by name)."""
    if word is None or word == "relu":
        return word
    return "chain" if all(name in ACTIVATIONS for name in word.split("+")) else "other"


# --- the properties ---
#
# `inputs` is the call as a tuple: (shape of a, shape of b or () for a number, what the second operand has of its
# own (dtype, layout, memory_config, sharding) or None for a number, the `dtype` argument, the word of
# `memory_config`, the word of `output_tensor`, the words of `activations`, `input_tensor_a_activations` and
# `input_tensor_b_activations`). `axes` holds the properties read from the first operand.


def _element(inputs, index):
    return inputs[index] if len(inputs) > index else None


def tag_alignment(inputs, axes):
    """The alignment of operand a. tile_aligned: both H (-2) and W (-1) divisible by 32.
    w_non_aligned: W not divisible by 32.
    h_non_aligned: W aligned, H not aligned. A shape of rank 1 has one row."""
    shape = tuple(inputs[0])
    if shape[-1] % 32 != 0:
        return "w_non_aligned"
    if (shape[-2] if len(shape) > 1 else 1) % 32 != 0:
        return "h_non_aligned"
    return "tile_aligned"


def tag_rank(inputs, axes):
    """The rank of the call: the higher of the two operands' ranks (a number operand has none). The first
    operand's alone would let a second operand of an unsupported rank through the check."""
    other = inputs[1] if len(inputs) > 1 else ()
    return max(int(len(inputs[0])), int(len(other)) if isinstance(other, (tuple, list)) else 0)


def tag_broadcast(inputs, axes):
    """In which dimensions the two shapes differ, the shorter one padded with
    leading 1s. none: nowhere. over_w: only the last. over_h: only the
    second-to-last. over_hw: both. over_leading: only dimensions before them.
    number: the second operand is a Python number."""
    a, b = tuple(inputs[0]), tuple(inputs[1])
    if b == ():
        return "number"
    n = max(len(a), len(b))
    a, b = (1,) * (n - len(a)) + a, (1,) * (n - len(b)) + b
    if a == b:
        return "none"
    w = a[-1] != b[-1]
    h = n >= 2 and a[-2] != b[-2]
    if h and w:
        return "over_hw"
    return "over_w" if w else "over_h" if h else "over_leading"


def tag_volume(inputs, axes):
    """zero: the result has no elements, which is so exactly when an operand has a dimension of size 0."""
    return "zero" if any(0 in tuple(shape) for shape in inputs[:2]) else "nonzero"


def tag_b_memory(inputs, axes):
    """Where the second operand is, when that is not where the first is: "DRAM", "L1", "L1/height",
    "L1/width", "L1/block". same: placed like the first operand, or a number."""
    own = _element(inputs, 2) or {}
    first = (axes.get("memory_config", "DRAM"), axes.get("sharding", "interleaved"))
    second = (own.get("memory_config", first[0]), own.get("sharding", first[1]))
    return "same" if second == first else placement_word(*second)


def tag_b_layout(inputs, axes):
    """other: the second operand's layout is not the first's (one is row-major, one in tile layout).
    same: both alike, or the second is a number."""
    own = _element(inputs, 2) or {}
    return "same" if own.get("layout", axes.get("layout")) == axes.get("layout") else "other"


def tag_output_dtype(inputs, axes):
    """The `dtype` argument: None, or the dtype asked for."""
    return _element(inputs, 3)


def tag_memory_argument(inputs, axes):
    """The `memory_config` argument, by the placement its word names. The three sharded configs
    without a shard spec are one value, "L1/auto"."""
    word = _element(inputs, 4)
    return "L1/auto" if word in UNSIZED else word


def tag_output_tensor(inputs, axes):
    """Whose tensor the result goes into. None: one the op allocates. a: the first operand.
    given: another tensor of the caller's, wherever it is."""
    word = _element(inputs, 5)
    return word if word in (None, "a") else "given"


def tag_activation(inputs, axes):
    return activation_word(_element(inputs, 6))


def tag_a_activation(inputs, axes):
    return activation_word(_element(inputs, 7))


def tag_b_activation(inputs, axes):
    return activation_word(_element(inputs, 8))


AXES = {
    "alignment": tag_alignment,
    "rank": tag_rank,
    "broadcast": tag_broadcast,
    "volume": tag_volume,
    "b_memory": tag_b_memory,
    "b_layout": tag_b_layout,
    "output_dtype": tag_output_dtype,
    "memory_argument": tag_memory_argument,
    "output_tensor": tag_output_tensor,
    "activation": tag_activation,
    "a_activation": tag_a_activation,
    "b_activation": tag_b_activation,
}


def call_axes(
    input_tensor_a,
    input_tensor_b,
    *,
    dtype=None,
    memory_config=None,
    output_tensor=None,
    activations=None,
    input_tensor_a_activations=None,
    input_tensor_b_activations=None,
    fp32_dest_acc_en=True,
):
    """Every property of a call, for the op's validate(): dtype, layout, memory_config, sharding and
    fp32_dest_acc_en read off the first operand and the compute config, the others through AXES from the
    call as a tuple, each object argument read into its word. The op resolves its compute config first and
    passes that field. Raises TypeError for a `memory_config` that is no memory config."""
    number = is_number(input_tensor_b)
    own = (
        None
        if number
        else dict(dtype=input_tensor_b.dtype, layout=input_tensor_b.layout, **memory_axes(input_tensor_b))
    )
    entry = (
        tuple(input_tensor_a.shape),
        () if number else tuple(input_tensor_b.shape),
        own,
        dtype,
        memory_word(memory_config),
        output_word(output_tensor, input_tensor_a),
        activations_word(activations),
        activations_word(input_tensor_a_activations),
        activations_word(input_tensor_b_activations),
    )
    axes = {
        "dtype": input_tensor_a.dtype,
        "layout": input_tensor_a.layout,
        **memory_axes(input_tensor_a),
        "fp32_dest_acc_en": bool(fp32_dest_acc_en),
    }
    for axis, tagger in AXES.items():
        axes[axis] = tagger(entry, axes)
    return axes
