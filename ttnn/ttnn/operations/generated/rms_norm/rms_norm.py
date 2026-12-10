# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""rms_norm: root-mean-square normalisation over the last dimension, scaled by gamma and offset by beta, on Quasar.

One public call is one `ttnn.generic_op` dispatch of one Metal 2.0 `ttnn.ProgramSpec`: the host program is
rms_norm_program_artifacts.py, the kernels are in kernels/.
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations._op_placement import memory_axes

from .axes import AXES
from .rms_norm_program_artifacts import (
    TILE,
    Placed,
    create_program_artifacts,
    gamma_fits,
    is_sharded,
    resolve_compute_config,
    shard_tiles,
    sharded_refusal,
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
#    dtype            bfloat16, float32 and the eight MX formats, in and out, with either accumulator.
#    sharding         interleaved in DRAM or L1; width- or block-sharded in L1 (a block-sharded input has one combine
#                     group per row block of cores).
#    gamma_*          a bfloat16 or float32 weight, row-major (`[..., ceil(W / 32), 32]`) or in tile layout (`[W]` or
#                     `[1, 1, 1, W]`), or no weight (`weight=None`, no scaling).
#    beta_*           a bias, in the forms of the weight, with or without a weight: beta[j] is added after the scaling.
#    residual         a residual of the input's dtype, or of another (float32 beside a bfloat16 or MX input, bfloat16
#                     beside a float32 one), added before the normalisation.
#    memory_argument  None, the input's own config, or for an interleaved input the other interleaved buffer.
#    program_config   None; a LayerNormDefaultProgramConfig beside an interleaved input (its legacy_* fields are hints,
#                     ignored); a LayerNormShardedMultiCoreProgramConfig beside a sharded one, whose `inplace=True`
#                     writes the result over the input's shards.
#    alignment        any. Where W is not a multiple of 32 the padding of a row's last tile is zeroed by a column mask
#                     before it is squared, so it never enters the sum of squares.
#    rank             any (5 stands for 5 and more): every dimension before the last two is a batch dimension, a rank-1
#                     input is one row, a rank-0 input one row of W = 1 with a scalar weight and bias.
#    volume           an input with no elements is taken: the result is allocated where it belongs and returned; no
#                     program is built and nothing is dispatched.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, *ttnn.MX_DTYPES],
    "fp32_dest_acc_en": [False, True],
    "layout": [ttnn.TILE_LAYOUT],
    "memory_config": ["DRAM", "L1"],
    "sharding": ["interleaved", "width", "block"],
    "gamma_mode": ["gamma", "no_gamma"],
    "gamma_dtype": [ttnn.bfloat16, ttnn.float32, "none"],
    "gamma_layout": [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, "none"],
    "beta_mode": ["no_beta", "beta"],
    "beta_dtype": [ttnn.bfloat16, ttnn.float32, "none"],
    "beta_layout": [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, "none"],
    "residual": [None, "same_dtype", "other_dtype"],
    "memory_argument": [None, "input", "DRAM", "L1"],
    "program_config": [None, "default", "sharded", "inplace"],
    "alignment": ["tile_aligned", "h_non_aligned", "w_non_aligned"],
    "rank": [0, 1, 2, 3, 4, 5],
    "volume": ["positive", "zero"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS: combinations of supported values that the op refuses. None.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate(): refuses a malformed call and a call the op does not support.
# ---------------------------------------------------------------------------


def default_compute_kernel_config():
    """What `compute_kernel_config=None` means: tt-metal's default for this op, HiFi4, approximation on, the 16-bit
    accumulator."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=False,
        math_approx_mode=True,
    )


def _config_or_default(compute_kernel_config):
    return compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()


def _dims(tensor):
    return [int(d) for d in tensor.shape]


def _check_affine(input_tensor, operand, name):
    """A weight or a bias must hold one value per column in one of two forms: row-major, 32 values to a row
    (`[..., ceil(W / 32), 32]`), or one tile-layout row of W values."""
    width = (_dims(input_tensor) or [1])[-1]
    dims = _dims(operand)
    if len(_dims(input_tensor)) == 0:
        # A rank-0 input's weight and bias are scalars (rank 0), not one-element vectors such as [1], whose result would
        # take the weight's shape.
        if dims:
            raise ValueError(f"rms_norm: the `{name}` of a rank-0 input must be a scalar (rank 0), got shape {dims}")
        return
    if operand.layout == ttnn.ROW_MAJOR_LAYOUT:
        if len(dims) < 2 or dims[-1] != TILE or math.prod(dims) != -(-width // TILE) * TILE:
            raise ValueError(
                f"rms_norm: a row-major `{name}` must be [..., ceil(W / 32), 32] (W = {width}), got shape {dims}"
            )
    else:
        padded = [int(d) for d in operand.padded_shape]
        if (
            not dims
            or dims[-1] < width
            or math.prod(dims[:-1]) != 1
            or padded[-1] != int(input_tensor.padded_shape[-1])
        ):
            raise ValueError(
                f"rms_norm: a tile-layout `{name}` must be one row of W = {width} values, got shape {dims}"
            )


def _check_placement(input_tensor, memory_config, program_config):
    """Where the result goes and what the program config says must describe the input. The shard geometry is the
    input's shard spec; a program config only repeats it."""
    sharded = input_tensor.memory_config().is_sharded()
    if sharded and memory_config is not None and memory_config != input_tensor.memory_config():
        raise ValueError(
            f"rms_norm: a sharded input's result is sharded exactly as the input is; memory_config must be None or "
            f"the input's own config, got {memory_config}"
        )
    if program_config is None or not hasattr(program_config, "use_welford"):
        return  # None; anything else is refused by tag_program_config
    stated_sharded = hasattr(program_config, "block_w") and hasattr(program_config, "inplace")
    if stated_sharded and not sharded:
        raise ValueError("rms_norm: a sharded program config describes a sharded input; the input is interleaved")
    if sharded and not stated_sharded:
        raise ValueError(
            "rms_norm: a sharded input takes a LayerNormShardedMultiCoreProgramConfig (or None), "
            "not a default program config"
        )
    if not stated_sharded:
        return
    block_h, block_w = shard_tiles(input_tensor)
    if (int(program_config.block_h), int(program_config.block_w)) != (block_h, block_w):
        raise ValueError(
            f"rms_norm: the program config's block_h x block_w = {program_config.block_h} x {program_config.block_w} "
            f"must be the input's shard shape in tiles, {block_h} x {block_w}"
        )
    subblock_w = int(program_config.subblock_w)
    if subblock_w == 0 or block_w % subblock_w != 0:
        raise ValueError(f"rms_norm: subblock_w = {subblock_w} must be non-zero and divide block_w = {block_w}")
    grid = program_config.compute_with_storage_grid_size
    box = input_tensor.memory_config().shard_spec.grid.bounding_box()
    if int(grid.x) <= box.end.x or int(grid.y) <= box.end.y:
        raise ValueError(
            f"rms_norm: the program config's grid {grid.x} x {grid.y} does not hold the input's shard grid "
            f"(to {box.end.x}, {box.end.y})"
        )


def _empty(input_tensor) -> bool:
    """Whether the input has no elements (a zero among its dims; a rank-0 input has one element)."""
    return math.prod(_dims(input_tensor)) == 0


def _inplace(input_tensor, program_config) -> bool:
    """Whether the result is written over the input: a sharded config with `inplace=True` beside a sharded input."""
    return is_sharded(input_tensor) and bool(getattr(program_config, "inplace", False))


def _result_config(input_tensor, memory_config):
    """Where the result goes: the input's own placement, or for an interleaved input the interleaved buffer
    `memory_config` names. A sharded input's memory_config is None or its own."""
    if memory_config is None or is_sharded(input_tensor):
        return input_tensor.memory_config()
    return memory_config


def planned_output(input_tensor, memory_config, program_config):
    """The result as the selection sees it before it is allocated: in place the input itself, else a `Placed` of
    the input's pages where the result will go (`_result_config`). Its L1 bytes enter the budget and its buffer the
    bound exactly as the allocated result's will."""
    if _inplace(input_tensor, program_config):
        return input_tensor
    return Placed(input_tensor, _result_config(input_tensor, memory_config))


def _check_malformed(input_tensor, weight, bias, residual_input_tensor, memory_config, program_config):
    """Malformed calls: ValueError, whatever the op supports."""
    if program_config is not None and bool(getattr(program_config, "use_welford", False)):
        raise ValueError("rms_norm: Welford's algorithm is not supported for RMSNorm (use_welford=True)")
    _check_placement(input_tensor, memory_config, program_config)
    for name, operand in (("weight", weight), ("bias", bias)):
        if operand is not None:
            _check_affine(input_tensor, operand, name)
    if weight is not None and bias is not None and weight.layout != bias.layout:
        raise ValueError(f"rms_norm: `weight` ({weight.layout}) and `bias` ({bias.layout}) must have one layout")
    if residual_input_tensor is not None:
        if len(_dims(input_tensor)) == 0:
            raise ValueError("rms_norm: a rank-0 input takes no `residual_input_tensor`")
        if _dims(residual_input_tensor) != _dims(input_tensor) or residual_input_tensor.layout != ttnn.TILE_LAYOUT:
            raise ValueError(
                f"rms_norm: `residual_input_tensor` must be a tile-layout tensor of the input's shape "
                f"{_dims(input_tensor)}, got {_dims(residual_input_tensor)} {residual_input_tensor.layout}"
            )


def validate(
    input_tensor,
    *,
    epsilon=1e-12,
    weight=None,
    bias=None,
    residual_input_tensor=None,
    memory_config=None,
    program_config=None,
    compute_kernel_config=None,
):
    """Refuse a malformed call (ValueError, TypeError), a call outside SUPPORTED or inside EXCLUSIONS, and a supported
    call that this implementation cannot place (NotImplementedError)."""
    _check_malformed(input_tensor, weight, bias, residual_input_tensor, memory_config, program_config)

    config = _config_or_default(compute_kernel_config)
    # Neither math_fidelity nor math_approx_mode is read here: any value is accepted.
    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "fp32_dest_acc_en": bool(config.fp32_dest_acc_en),
        **memory_axes(input_tensor),  # memory_config and sharding
    }
    inputs = (tuple(_dims(input_tensor)), epsilon, weight, bias, residual_input_tensor, memory_config, program_config)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"rms_norm: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"rms_norm: unsupported combination: {exc}")

    # An input with no elements computes nothing, so no regime, ring or L1 budget applies to it.
    if axes["volume"] == "zero":
        return

    # A residual is placed as the input is; a sharded input's residual is read from its own shard on each core, so it
    # must be sharded shard for shard as the input is.
    if (
        residual_input_tensor is not None
        and input_tensor.memory_config().is_sharded()
        and residual_input_tensor.memory_config() != input_tensor.memory_config()
    ):
        raise NotImplementedError(
            "rms_norm: a sharded input's residual must have the input's memory config, shard spec included"
        )

    # A width or block shard must tile the input's rows and columns evenly (the sharded regime's geometry).
    if is_sharded(input_tensor):
        reason = sharded_refusal(input_tensor)
        if reason is not None:
            raise NotImplementedError(reason)

    # The weight (and the bias) a core reads (the row, or its column slice) is held whole in one ring per cluster; a
    # wider one would have to be streamed, which is not built.
    out = planned_output(input_tensor, memory_config, program_config)
    if not gamma_fits(input_tensor, weight, residual_input_tensor, bias, out=out):
        raise NotImplementedError(
            f"rms_norm: W={_dims(input_tensor)[-1]} ({weight.dtype if weight is not None else 'no'} weight, "
            f"{bias.dtype if bias is not None else 'no'} bias) is wider than one resident weight ring on its path "
            "(gamma-streamed is not built yet)"
        )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def rms_norm(
    input_tensor: ttnn.Tensor,
    *,
    epsilon: float = 1e-12,
    weight: ttnn.Tensor = None,
    bias: ttnn.Tensor = None,
    residual_input_tensor: ttnn.Tensor = None,
    memory_config: "ttnn.MemoryConfig" = None,
    program_config=None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
) -> ttnn.Tensor:
    """x / sqrt(epsilon + mean(x^2)) * gamma + beta over the last dimension, x = input (+ residual),
    gamma = weight.reshape(-1)[:W] (weight=None: no scaling), beta = bias.reshape(-1)[:W] (bias=None: no offset);
    one device program."""
    validate(
        input_tensor,
        epsilon=epsilon,
        weight=weight,
        bias=bias,
        residual_input_tensor=residual_input_tensor,
        memory_config=memory_config,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
    )
    config = resolve_compute_config(_config_or_default(compute_kernel_config))
    # A sharded config with `inplace=True` writes the result over the input's shards and returns the input itself; no
    # second tensor is allocated. Otherwise the result is a new tensor of the input's shape, dtype and layout: where the
    # input is, shard spec included, or for an interleaved input in the interleaved buffer `memory_config` names.
    inplace = _inplace(input_tensor, program_config)
    if inplace:
        output = input_tensor
    elif memory_config is None or is_sharded(input_tensor):
        output = ttnn.allocate_tensor_on_device(input_tensor.spec, input_tensor.device())
    else:
        result_spec = ttnn.TensorSpec(
            input_tensor.shape,
            input_tensor.dtype,
            input_tensor.layout,
            _result_config(input_tensor, memory_config),
            input_tensor.spec.tile,
        )
        output = ttnn.allocate_tensor_on_device(result_spec, input_tensor.device())
    if _empty(input_tensor):
        # Nothing to compute, no work unit to give a core: the placed result is returned undispatched.
        return output
    spec, run_args, tensor_indices = create_program_artifacts(
        input_tensor, weight, output, epsilon=float(epsilon), config=config, residual=residual_input_tensor, bias=bias
    )
    tensors = [None] * len(tensor_indices)
    named = {"x": input_tensor, "weight": weight, "bias": bias, "residual": residual_input_tensor, "out": output}
    for name, index in tensor_indices.items():
        tensors[index] = named[name]
    result = _generic_op(tensors, spec, run_args, tensor_indices)
    return input_tensor if inplace else result
