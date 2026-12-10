# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The properties of a matmul call, and the helpers that read a call's arguments into them.

`cell_of_call` names a call by its properties: those read directly from the two tensors (dtype, layout,
placement) and those derived from the shapes and the arguments (the functions of `AXES`). `validate()` checks
each of them against the op's SUPPORTED set.

    the operands        dtype, dtype_b, layout, memory_config, sharding, memory_config_b, sharding_b
    the compute config  fp32_dest_acc_en
    the arguments       transpose_a, transpose_b, output_memory, output_dtype, program_config, untilize_out,
                        activation, activation_given, core_grid, output_tile, optional_output_tensor
    the shapes          form (which operands are vectors); rank (the higher of the two); batch (how the batch
                        dimensions relate); alignment (of input_tensor_a as stored: its last dimension is W, the
                        one before it H); volume (an operand with a dimension of 0)
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_placement import memory_axes

# Quasar's block formats (the MX family): 32 values share one scale. Written out, in a fixed order
# (`ttnn.MX_DTYPES` is the same eight).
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
# The dtypes that exist in tile layout only.
BLOCK_FORMATS = [ttnn.bfloat8_b, *MX]
# The float dtypes a matmul operand can have; a tensor of any other dtype is a malformed call.
FLOAT_DTYPES = [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, *MX]

# The arguments of a call that its properties are read from, in the signature's order. A call is written as
# `inputs`: the two shapes, then these arguments as they were passed (element 2 + i of the tuple).
ARGUMENTS = (
    "transpose_a",
    "transpose_b",
    "memory_config",
    "dtype",
    "program_config",
    "activation",
    "core_grid",
    "output_tile",
    "optional_output_tensor",
)
_ARGUMENT_DEFAULTS = {"transpose_a": False, "transpose_b": False}


def argument(inputs, name):
    """The argument `name` of a call written as `inputs` (its default where `inputs` is too short to hold it)."""
    index = 2 + ARGUMENTS.index(name)
    return inputs[index] if len(inputs) > index else _ARGUMENT_DEFAULTS.get(name)


# ---------------------------------------------------------------------------
# The activation
# ---------------------------------------------------------------------------


def activation_name(value):
    """An activation as its name: None, the name itself, or the `op_type` of a `ttnn.UnaryWithParam`
    ("relu" for `UnaryOpType.RELU`)."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    op_type = getattr(value, "op_type", value)
    return str(getattr(op_type, "name", op_type)).replace("::", ".").rsplit(".", 1)[-1].lower()


def fused_activation_name(program_config):
    """The name of the activation a program config fuses, or None."""
    return activation_name(getattr(program_config, "fused_activation", None))


def applied_activations(activation, program_config):
    """The activations a call applies to the product, in order: the program config's fused one, then
    `activation` (tt-metal applies a caller's activation after the op where the config fuses its own)."""
    return [name for name in (fused_activation_name(program_config), activation_name(activation)) if name is not None]


# ---------------------------------------------------------------------------
# The result's shape
# ---------------------------------------------------------------------------


def product_shape(a, b, transpose_a=False, transpose_b=False):
    """The shape of `torch.matmul` of two shapes, after the transposes."""
    import torch

    a, b = tuple(a), tuple(b)
    if transpose_a and len(a) >= 2:
        a = a[:-2] + (a[-1], a[-2])
    if transpose_b and len(b) >= 2:
        b = b[:-2] + (b[-1], b[-2])
    if len(a) == 1 and len(b) == 1:
        return []
    if len(a) == 1:
        return list(b[:-2]) + [b[-1]]
    if len(b) == 1:
        return list(a[:-1])
    return list(torch.broadcast_shapes(a[:-2], b[:-2])) + [a[-2], b[-1]]


# ---------------------------------------------------------------------------
# The arguments that are objects, as the words SUPPORTED lists
# ---------------------------------------------------------------------------

# tt-metal's program config classes, by the family the `program_config` property names them by. The general op's
# classes (`ttnn.Matmul...ProgramConfig`) and the Quasar ones have the same names.
CONFIG_CLASSES = {
    "unified": "MatmulUnifiedProgramConfig",
    "1d": "MatmulMultiCoreReuseMultiCast1DProgramConfig",
    "2d": "MatmulMultiCoreReuseMultiCastProgramConfig",
    "reuse": "MatmulMultiCoreReuseProgramConfig",
    "dram_sharded": "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig",
    "batched_dram_sharded": "MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig",
}
# The three whose factories in tt-metal take a sharded result's shard shape from the config.
LEGACY_FAMILIES = ("1d", "2d", "reuse")


def is_memory_config(value):
    """Whether `value` is a memory config object."""
    return isinstance(value, ttnn.MemoryConfig)


class _Placed:
    """What `memory_axes` reads a placement from: something with a `memory_config()`."""

    def __init__(self, config):
        self._config = config

    def memory_config(self):
        return self._config


def has_shard_spec(config):
    """Whether a sharded memory config says how it is sharded (a shard shape and cores)."""
    return getattr(config, "shard_spec", None) is not None


def canonical_memory(value):
    """`memory_config` as the word the `output_memory` property carries. None is tt-metal's default,
    `ttnn.DRAM_MEMORY_CONFIG`, so both read as "DRAM". A sharded config reads as
    "<buffer>/<sharding>", with "/auto" when it has no shard spec. Anything that is not a
    memory config (the word "L1", say) is an error."""
    if value is None:
        return "DRAM"
    if not is_memory_config(value):
        raise TypeError(f"matmul: memory_config must be a ttnn.MemoryConfig or None, got {value!r}")
    placed = memory_axes(_Placed(value))
    if placed["sharding"] == "interleaved":
        return placed["memory_config"]
    word = f"{placed['memory_config']}/{placed['sharding']}"
    return word if has_shard_spec(value) else f"{word}/auto"


def canonical_program_config(value):
    """`program_config` as the word the property carries: "none", or the family of a config of either class
    family (CONFIG_CLASSES names both the same). A 1D config with `gather_in0` reads as "1d_gather_in0", like
    the two DRAM-sharded families a value outside SUPPORTED: they cannot run on Quasar. Anything else is an
    error."""
    if value is None:
        return "none"
    family = next((family for family, name in CONFIG_CLASSES.items() if type(value).__name__ == name), None)
    if family is None:
        raise TypeError(
            f"matmul: program_config must be one of tt-metal's matmul program configs or None, got {value!r}"
        )
    return "1d_gather_in0" if family == "1d" and getattr(value, "gather_in0", False) else family


def canonical_tile(value):
    """`output_tile` as the word the property carries: None, or the tile's shape ("32x32")."""
    if value is None:
        return None
    return "x".join(str(int(d)) for d in value.tile_shape)


def _is_tensor(value):
    return hasattr(value, "memory_config") and hasattr(value, "dtype") and hasattr(value, "shape")


# ---------------------------------------------------------------------------
# AXES: the functions that derive a property from a call. `inputs` is the call: the two shapes, then the
# arguments of ARGUMENTS as they were passed. `axes` holds the properties known so far.
# ---------------------------------------------------------------------------


def _tensor_axis(name, index, default):
    """The function of a property a tensor is read into: the value read from the call's tensor when `axes`
    holds it, else `default`."""
    attribute = name[:-2] if name.endswith("_b") else name

    def tag(inputs, axes):
        if name in axes:
            return axes[name]
        return getattr(inputs[index], attribute, None) or default

    tag.__name__ = f"tag_{name}"
    return tag


def tag_dtype_b(inputs, axes):
    """The second operand's dtype: its own where the call gives it one, else the first operand's."""
    if "dtype_b" in axes:
        return axes["dtype_b"]
    return getattr(inputs[1], "dtype", None) or axes["dtype"]


def tag_output_memory(inputs, axes):
    given, into = argument(inputs, "memory_config"), argument(inputs, "optional_output_tensor")
    if given is None and _is_tensor(into):  # the result is where the caller's tensor is
        return canonical_memory(into.memory_config())
    return canonical_memory(given)


def tag_output_dtype(inputs, axes):
    given, into = argument(inputs, "dtype"), argument(inputs, "optional_output_tensor")
    if given is None and _is_tensor(into) and into.dtype != axes.get("dtype"):
        return into.dtype  # the result has the caller's tensor's dtype
    return given


def tag_program_config(inputs, axes):
    return canonical_program_config(argument(inputs, "program_config"))


def tag_untilize_out(inputs, axes):
    given = argument(inputs, "program_config")
    return bool(getattr(given, "untilize_out", False))


def tag_activation(inputs, axes):
    """The activation the call applies: None, its name, or \"<fused>+<argument>\" for both at once
    (a value outside SUPPORTED)."""
    return "+".join(applied_activations(argument(inputs, "activation"), argument(inputs, "program_config"))) or None


def tag_activation_given(inputs, axes):
    """How the activation is given: "none"; "argument" (a name) or "object" (a `ttnn.UnaryWithParam`)
    as `activation`; "fused" in the program config; "both" (a value outside SUPPORTED)."""
    given = argument(inputs, "activation")
    fused = fused_activation_name(argument(inputs, "program_config")) is not None
    if given is None:
        return "fused" if fused else "none"
    if fused:
        return "both"
    return "argument" if isinstance(given, str) else "object"


def tag_core_grid(inputs, axes):
    return None if argument(inputs, "core_grid") is None else "given"


def tag_output_tile(inputs, axes):
    return canonical_tile(argument(inputs, "output_tile"))


def tag_optional_output_tensor(inputs, axes):
    return "none" if argument(inputs, "optional_output_tensor") is None else "given"


def tag_form(inputs, axes):
    """Which operands are vectors. matrix: neither. matrix_vector: b is `[K]`. vector_matrix: a is
    `[K]`. dot: both. (An operand of rank 0 reads as "scalar", a value outside SUPPORTED.)"""
    a, b = len(inputs[0]), len(inputs[1])
    if a == 0 or b == 0:
        return "scalar"
    if a == 1:
        return "dot" if b == 1 else "vector_matrix"
    return "matrix_vector" if b == 1 else "matrix"


def tag_rank(inputs, axes):
    """The higher of the two operands' ranks: a b of rank 5 beside an a of rank 4 is a call of rank 5."""
    return max(int(len(inputs[0])), int(len(inputs[1])))


def tag_batch(inputs, axes):
    """How the batch dimensions (all but the last two; a vector has none) of a and b relate.
    single: both hold one matrix. batched: both hold the same batch of more than one.
    broadcast_b: a holds a batch and b one matrix, repeated for each. broadcast_a: the reverse.
    broadcast_both: each has a dimension of 1 where the other has more."""
    a, b = tuple(inputs[0])[:-2], tuple(inputs[1])[:-2]
    n = max(len(a), len(b))
    a, b = (1,) * (n - len(a)) + a, (1,) * (n - len(b)) + b
    if a == b:
        return "single" if all(d == 1 for d in a) else "batched"
    if all(d == 1 for d in b):
        return "broadcast_b"
    return "broadcast_a" if all(d == 1 for d in a) else "broadcast_both"


def tag_alignment(inputs, axes):
    """The alignment of operand a as it is stored: W is its last dimension, H the one before it (a
    vector has no H).
    tile_aligned: both H (-2) and W (-1) divisible by 32.
    w_non_aligned: W not divisible by 32.
    h_non_aligned: W aligned, H not aligned."""
    shape = tuple(inputs[0])
    if shape and shape[-1] % 32 != 0:
        return "w_non_aligned"
    if len(shape) >= 2 and shape[-2] % 32 != 0:
        return "h_non_aligned"
    return "tile_aligned"


def tag_volume(inputs, axes):
    """zero: an operand has a dimension of size 0."""
    return "zero" if 0 in tuple(inputs[0]) or 0 in tuple(inputs[1]) else "nonzero"


AXES = {
    "dtype_b": tag_dtype_b,
    "layout": _tensor_axis("layout", 0, ttnn.TILE_LAYOUT),
    "memory_config": _tensor_axis("memory_config", 0, "DRAM"),
    "sharding": _tensor_axis("sharding", 0, "interleaved"),
    "memory_config_b": _tensor_axis("memory_config_b", 1, "DRAM"),
    "sharding_b": _tensor_axis("sharding_b", 1, "interleaved"),
    "transpose_a": lambda inputs, axes: bool(argument(inputs, "transpose_a")),
    "transpose_b": lambda inputs, axes: bool(argument(inputs, "transpose_b")),
    "output_memory": tag_output_memory,
    "output_dtype": tag_output_dtype,
    "program_config": tag_program_config,
    "untilize_out": tag_untilize_out,
    "activation": tag_activation,
    "activation_given": tag_activation_given,
    "core_grid": tag_core_grid,
    "output_tile": tag_output_tile,
    "optional_output_tensor": tag_optional_output_tensor,
    "form": tag_form,
    "rank": tag_rank,
    "batch": tag_batch,
    "alignment": tag_alignment,
    "volume": tag_volume,
}


# ---------------------------------------------------------------------------
# The compute config a call without one runs with, and the properties of a real call
# ---------------------------------------------------------------------------


def default_compute_fields(output_dtype=ttnn.float32, operand_dtypes=(ttnn.float32, ttnn.float32), hinted=False):
    """The fields of the compute config a call without one runs with: tt-metal's default.

    `fp32_dest_acc_en`: True exactly when the result is float32. `math_fidelity`: HiFi4 for two
    float32 operands; else LoFi when a `program_config` or a `core_grid` is given (`hinted`) or both
    operands are block formats; else HiFi2. `math_approx_mode`: False. (tt-metal also sets
    `packer_l1_acc`, to the opposite of `fp32_dest_acc_en`: a hint here.) The no-argument call is that
    of float32 operands; the op passes the dtypes of the call it resolves."""
    if all(dtype == ttnn.float32 for dtype in operand_dtypes):
        fidelity = ttnn.MathFidelity.HiFi4
    elif hinted or all(dtype in BLOCK_FORMATS for dtype in operand_dtypes):
        fidelity = ttnn.MathFidelity.LoFi
    else:
        fidelity = ttnn.MathFidelity.HiFi2
    return {"math_fidelity": fidelity, "fp32_dest_acc_en": output_dtype == ttnn.float32, "math_approx_mode": False}


def cell_of_call(input_tensor_a, input_tensor_b, *, fp32_dest_acc_en, **arguments):
    """Every property of a call, by name. `fp32_dest_acc_en` is the field of the compute config the op
    resolved; `arguments` are the nine of ARGUMENTS, as passed. The functions of AXES run in their order, each
    seeing the properties before it."""
    a, b = memory_axes(input_tensor_a), memory_axes(input_tensor_b)
    axes = {
        "dtype": input_tensor_a.dtype,
        "dtype_b": input_tensor_b.dtype,
        "layout": input_tensor_a.layout,
        "memory_config": a["memory_config"],
        "sharding": a["sharding"],
        "memory_config_b": b["memory_config"],
        "sharding_b": b["sharding"],
        "fp32_dest_acc_en": bool(fp32_dest_acc_en),
    }
    inputs = (tuple(input_tensor_a.shape), tuple(input_tensor_b.shape)) + tuple(
        arguments.get(name, _ARGUMENT_DEFAULTS.get(name)) for name in ARGUMENTS
    )
    for axis, tagger in AXES.items():
        axes[axis] = tagger(inputs, axes)
    return axes
