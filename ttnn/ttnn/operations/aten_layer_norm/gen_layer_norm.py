# SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_layer_norm -- layer normalisation over the last dimension, one native device program per call.

    s = x + r                                   (r = residual_input_tensor; s = x when it is None)
    y = (s - mean(s)) * rsqrt(var(s) + epsilon) * weight + bias

Signature-compatible with ttnn.layer_norm. Registry model: INPUT_TAGGERS / SUPPORTED / EXCLUSIONS / validate().
Design: op_design.md (regimes `row_resident` for interleaved inputs, `width_split_combine` for WIDTH_SHARDED /
BLOCK_SHARDED inputs, whose shards are consumed and produced in place); plan and program description:
gen_layer_norm_program_descriptor.py.

aten_layer_norm adoption: this is the adopted engine's entry (tt-op-lib, ops/gen_layer_norm/op). Its SUPPORTED /
EXCLUSIONS / validate() below are the engine's internal gate over ttnn.layer_norm's parameter space; the op's registry
and contract are aten_layer_norm.py's (op_requirements.md).
"""

from __future__ import annotations

from typing import Optional

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

# adopt-eval port shim: the base (933469be) nuked the native layer norm, so its program-config classes are gone.
_LN_DEFAULT_CFG = getattr(ttnn, "LayerNormDefaultProgramConfig", type("LayerNormDefaultProgramConfig", (), {}))
_LN_SHARDED_CFG = getattr(
    ttnn, "LayerNormShardedMultiCoreProgramConfig", type("LayerNormShardedMultiCoreProgramConfig", (), {})
)

from . import gen_layer_norm_program_descriptor as _pd
from .gen_layer_norm_program_descriptor import Plan

_ML = ttnn.TensorMemoryLayout
_SO = ttnn.ShardOrientation
_TILE = _pd.TILE_DIM
_MAX_RANK = 8  # the most dimensions a ttnn shape holds


class NativeRefusal(ValueError, RuntimeError):
    """A malformed call, refused as the native op refuses it: a RuntimeError (what the native op raises, and what
    its tests expect), and a ValueError (what this op's malformed-call checks have always raised)."""


# Calls the native op refuses by the path it would take, found by calling it as a black box (Refinement 16,
# Blackhole; bisection over W in steps of 32). Its "large-tensor" kernel (a row that does not fit its small
# kernel's L1) reads weight / bias as tiles and its Welford statistics need the reciprocal table there.
#   ROW_MAJOR input with ROW_MAJOR weight / bias: first W refused, by (input dtype, operands, residual).
_NATIVE_LARGE_PATH_MIN_WIDTH = {
    (ttnn.bfloat16, 1, False): 2848,
    (ttnn.bfloat16, 2, False): 2464,
    (ttnn.bfloat16, 1, True): 2080,
    (ttnn.bfloat16, 2, True): 1952,
    (ttnn.float32, 1, False): 1952,
    (ttnn.float32, 2, False): 1568,
    (ttnn.float32, 1, True): 1568,
    (ttnn.float32, 2, True): 1312,
}
#   float32 TILE input, use_welford=True, no recip_tensor: first W refused, by the number of affine operands
#   (with a residual: every W -- unless weight / bias are ROW_MAJOR, which keeps the call on the native small
#   kernel: it runs at every W probed, Refinement 19).
_NATIVE_WELFORD_RECIP_MIN_WIDTH = {0: 10144, 1: 4896, 2: 3232}


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS -- shape axes, from the shape alone; never fail on any rank
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    shape = list(inputs[0])
    width = shape[-1] if len(shape) >= 1 else 1
    height = shape[-2] if len(shape) >= 2 else 1
    if width % _TILE != 0:
        return "w_non_aligned"
    if height % _TILE != 0:
        return "h_non_aligned"
    return "tile_aligned"


def tag_rank(inputs, axes):
    return len(inputs[0])


INPUT_TAGGERS = {
    "alignment": tag_alignment,
    "rank": tag_rank,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED -- interleaved inputs (regime `row_resident`) and sharded inputs (regime `width_split_combine`)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b],
    "fp32_dest_acc_en": [True, False],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    # Every leading dimension is a row: the kernels see tile-rows only (tensor_geometry), whatever the rank.
    "rank": list(range(1, _MAX_RANK + 1)),
    "affine": ["weight_bias", "weight", "bias", "no_affine"],
    "affine_dtype": [ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, "none"],
    "affine_layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, "none"],
    "residual": ["residual", "no_residual"],
    "memory_layout": [_ML.INTERLEAVED, _ML.WIDTH_SHARDED, _ML.BLOCK_SHARDED],
    "in_buffer": [ttnn.BufferType.DRAM, ttnn.BufferType.L1],
    # An interleaved TILE input with a sharded output -- the dataflow kernels address the output's pages through
    # its accessor, wherever the shards lie. "l1_width_sharded": a WIDTH_SHARDED output (the golden suite's name
    # of the value, eval/golden_tests/gen_layer_norm/axes.py); "sharded": any other sharded output layout.
    # A ROW_MAJOR input with either is refused by _check_call (as before).
    "output_memory": ["inherit", "same", "dram_interleaved", "l1_interleaved", "l1_width_sharded", "sharded"],
    # welford / legacy_reduction: validated, then the same plan -- the centred two-statistic scheme is at least
    # as precise as either request (recip_tensor is validated, never read, never written).
    "program_config": ["none", "explicit", "legacy_reduction", "inplace", "welford"],
    "orientation": ["none", _SO.ROW_MAJOR, _SO.COL_MAJOR],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = [
    # What the native op refuses of float32 with a 16-bit DEST: the ROW_MAJOR input (its lossless tilize needs an
    # fp32 DEST). A TILE input runs as given (Refinement 14): the 16-bit-DEST path of a bfloat16 input, the
    # float32 tiles converted by the unpacker (gen_layer_norm_program_descriptor.exact_input).
    {"dtype": ttnn.float32, "fp32_dest_acc_en": False, "layout": ttnn.ROW_MAJOR_LAYOUT},
]


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# Compute configuration
# ---------------------------------------------------------------------------


def default_compute_kernel_config():
    """The native layer_norm default; the only place a default compute config is defined."""
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
        dst_full_sync_en=False,
    )


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _on_device(tensor):
    try:
        return tensor.storage_type() == ttnn.StorageType.DEVICE and tensor.is_allocated()
    except Exception:  # noqa: BLE001 -- anything else is "not a device tensor"
        return False


def _affine_tag(weight, bias):
    if weight is not None and bias is not None:
        return "weight_bias"
    if weight is not None:
        return "weight"
    if bias is not None:
        return "bias"
    return "no_affine"


def _output_memory_tag(input_memory_config, memory_config):
    if memory_config is None:
        return "inherit"
    if memory_config == input_memory_config:
        return "same"
    if memory_config.memory_layout == _ML.INTERLEAVED:
        return "l1_interleaved" if memory_config.buffer_type == ttnn.BufferType.L1 else "dram_interleaved"
    if input_memory_config.memory_layout != _ML.INTERLEAVED:
        return "other"
    return "l1_width_sharded" if memory_config.memory_layout == _ML.WIDTH_SHARDED else "sharded"


def _program_config_tag(program_config):
    if program_config is None:
        return "none"
    if getattr(program_config, "inplace", False):
        return "inplace"
    if getattr(program_config, "use_welford", False):
        return "welford"
    if getattr(program_config, "legacy_reduction", False):
        return "legacy_reduction"
    return "explicit"


def _check_affine(name, tensor, input_tensor, normalized_dims=1):
    """Everything the native op refuses about one weight / bias tensor. `normalized_dims` >= 2 (aten_layer_norm
    Refinement 5): the operand has normalized_shape = the input's last k dims, TILE (a tile per tile of a group)."""
    if not _on_device(tensor):
        raise NativeRefusal(f"gen_layer_norm: {name} must be allocated on a device")
    if tensor.device().id() != input_tensor.device().id():
        raise NativeRefusal(f"gen_layer_norm: {name} is on another device than the input")
    if tensor.dtype not in (ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b):
        raise NativeRefusal(f"gen_layer_norm: {name} dtype must be float32, bfloat16 or bfloat8_b, got {tensor.dtype}")
    if tensor.layout == ttnn.TILE_LAYOUT and tuple(tensor.tile.tile_shape) != (_TILE, _TILE):
        native_name = "gamma" if name == "weight" else "beta"
        raise NativeRefusal(
            f"gen_layer_norm: Input and {native_name} tile shapes must match: {name} has tile shape "
            f"{tuple(tensor.tile.tile_shape)}, the op needs {(_TILE, _TILE)}"
        )
    if normalized_dims >= 2:
        k = int(normalized_dims)
        if (
            tensor.layout != ttnn.TILE_LAYOUT
            or [int(d) for d in tensor.shape] != [int(d) for d in input_tensor.shape][-k:]
            or [int(d) for d in tensor.padded_shape] != [int(d) for d in input_tensor.padded_shape][-k:]
        ):
            raise NativeRefusal(
                f"gen_layer_norm: {name} over k={k} dims must be a TILE tensor of the input's last {k} dims "
                f"{list(input_tensor.shape)[-k:]}, got {list(tensor.shape)} ({tensor.layout})"
            )
        return
    # Any memory layout: a sharded weight / bias is read page by page through its accessor, as an interleaved one.
    width = int(input_tensor.shape[-1])
    padded_width = _pd.round_up(width, _TILE)
    padded = [int(d) for d in tensor.padded_shape]
    if tensor.layout == ttnn.TILE_LAYOUT:
        volume = 1
        for d in padded:
            volume *= d
        if padded[-1] != padded_width:
            raise NativeRefusal(
                f"gen_layer_norm: {name} padded width {padded[-1]} differs from the input's {padded_width}"
            )
        if int(tensor.shape[-1]) < width:
            raise NativeRefusal(f"gen_layer_norm: {name} logical width {tensor.shape[-1]} is less than W={width}")
        if volume != _TILE * padded_width:
            raise NativeRefusal(f"gen_layer_norm: {name} padded height must be one tile, got padded shape {padded}")
    else:
        sticks = 1
        for d in padded[:-1]:
            sticks *= d
        if padded[-1] != _TILE or sticks != padded_width // _TILE:
            raise NativeRefusal(
                f"gen_layer_norm: ROW_MAJOR {name} must be {padded_width // _TILE} sticks of {_TILE}, "
                f"got padded shape {padded}"
            )


def _check_sharded_program_config(program_config, shard_spec):
    shard_h, shard_w = int(shard_spec.shape[0]), int(shard_spec.shape[1])
    block_h, block_w = _pd.div_up(shard_h, _TILE), _pd.div_up(shard_w, _TILE)
    if int(program_config.block_h) != block_h or int(program_config.block_w) != block_w:
        raise NativeRefusal(
            f"gen_layer_norm: program_config block_h / block_w ({program_config.block_h}, "
            f"{program_config.block_w}) must equal the shard in tiles ({block_h}, {block_w})"
        )
    subblock_w = int(program_config.subblock_w)
    if subblock_w == 0 or block_w % subblock_w != 0:
        raise NativeRefusal(f"gen_layer_norm: subblock_w={subblock_w} must be non-zero and divide block_w={block_w}")
    box = shard_spec.grid.bounding_box()
    grid = program_config.compute_with_storage_grid_size
    if box.end.x >= grid.x or box.end.y >= grid.y:
        raise NativeRefusal("gen_layer_norm: program_config grid does not contain the shard grid's bounding box")


def _check_call(
    input_tensor,
    weight,
    bias,
    residual_input_tensor,
    memory_config,
    program_config,
    recip_tensor,
    normalized_dims=1,
):
    """Malformed calls: everything the native op refuses (ValueError), before any support decision.
    `normalized_dims`: normalized_shape's length k (aten_layer_norm Refinement 5; ttnn.layer_norm has k = 1)."""
    if not _on_device(input_tensor):
        raise NativeRefusal("gen_layer_norm: input_tensor must be allocated on a device")
    shape = [int(d) for d in input_tensor.shape]
    if len(shape) < 1:
        raise NativeRefusal("gen_layer_norm: rank 0 input is not supported")
    input_mc = input_tensor.memory_config()
    layout = input_tensor.layout
    sharded = input_mc.memory_layout != _ML.INTERLEAVED
    if layout == ttnn.TILE_LAYOUT:
        tile_shape = tuple(input_tensor.tile.tile_shape)
        if tile_shape != (_TILE, _TILE):
            raise NativeRefusal(f"gen_layer_norm: LayerNorm TILE input requires tile shape 32x32, got {tile_shape}")
    if input_mc.memory_layout == _ML.HEIGHT_SHARDED:
        raise NativeRefusal("gen_layer_norm: HEIGHT_SHARDED input is not supported")
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        if sharded:
            raise NativeRefusal("gen_layer_norm: ROW_MAJOR input is not supported with sharded tensors")
        if shape[-1] % _TILE != 0:
            raise NativeRefusal("gen_layer_norm: ROW_MAJOR input needs W to be a multiple of 32")
        if program_config is not None and getattr(program_config, "use_welford", False):
            raise NativeRefusal("gen_layer_norm: use_welford=True requires TILE input")

    if not 1 <= int(normalized_dims) <= len(shape):
        raise NativeRefusal(f"gen_layer_norm: normalized_dims={normalized_dims} for an input of rank {len(shape)}")
    if weight is not None:
        _check_affine("weight", weight, input_tensor, normalized_dims)
    if bias is not None:
        _check_affine("bias", bias, input_tensor, normalized_dims)
    if weight is not None and bias is not None and weight.layout != bias.layout:
        raise NativeRefusal("gen_layer_norm: weight and bias must have the same layout")

    if residual_input_tensor is not None:
        res = residual_input_tensor
        if not _on_device(res) or res.device().id() != input_tensor.device().id():
            raise NativeRefusal("gen_layer_norm: residual_input_tensor must be on the input's device")
        if res.layout != ttnn.TILE_LAYOUT:
            raise NativeRefusal("gen_layer_norm: residual_input_tensor must be TILE")
        if tuple(res.tile.tile_shape) != (_TILE, _TILE):
            raise NativeRefusal(
                f"gen_layer_norm: Input and residual tile shapes must match: the residual has tile shape "
                f"{tuple(res.tile.tile_shape)}, the op needs {(_TILE, _TILE)}"
            )
        # (A ROW_MAJOR input has no tile padding: its TILE residual is compared by the logical shape.)
        if list(res.shape) != list(input_tensor.shape) or (
            layout == ttnn.TILE_LAYOUT and list(res.padded_shape) != list(input_tensor.padded_shape)
        ):
            raise NativeRefusal(
                "gen_layer_norm: Input and residual logical and padded shapes must match: input "
                f"{list(input_tensor.shape)} / {list(input_tensor.padded_shape)}, residual "
                f"{list(res.shape)} / {list(res.padded_shape)}"
            )
        if res.dtype not in SUPPORTED["dtype"]:
            # Any float format the input itself may have: x and r meet in the pre-add, each read in its own.
            raise NativeRefusal(f"gen_layer_norm: residual_input_tensor dtype {res.dtype} is not a float format")
        # An interleaved input takes a residual of any memory layout (as the native op): the reader addresses its
        # pages through its accessor, wherever they lie (no core of the row split owns a residual shard). A
        # sharded input adds its own shard to the residual's in place, so the two are sharded alike.
        if sharded and res.memory_config() != input_mc:
            raise NativeRefusal(
                "gen_layer_norm: residual tensor should be sharded if the input is sharded, and sharded like the input"
            )

    n_affine = int(weight is not None) + int(bias is not None)
    present = weight if weight is not None else bias
    if layout == ttnn.ROW_MAJOR_LAYOUT and present is not None and present.layout == ttnn.ROW_MAJOR_LAYOUT:
        first_refused = _NATIVE_LARGE_PATH_MIN_WIDTH.get(
            (input_tensor.dtype, n_affine, residual_input_tensor is not None)
        )
        if first_refused is not None and shape[-1] >= first_refused:
            raise NativeRefusal(
                "gen_layer_norm: the LayerNorm large-tensor path does not support row-major gamma/beta; pass "
                f"gamma/beta in TILE layout (ROW_MAJOR input of W={shape[-1]} >= {first_refused})"
            )
    if (
        recip_tensor is None
        and isinstance(program_config, _LN_DEFAULT_CFG)
        and getattr(program_config, "use_welford", False)
        and input_tensor.dtype == ttnn.float32
        and (
            (
                residual_input_tensor is not None
                and not (present is not None and present.layout == ttnn.ROW_MAJOR_LAYOUT)
            )
            or shape[-1] >= _NATIVE_WELFORD_RECIP_MIN_WIDTH[n_affine]
        )
    ):
        raise NativeRefusal(
            "gen_layer_norm: Reciprocal tensor not provided for Welford layernorm (use_welford=True on a float32 "
            "input with a residual, or with a row this wide, needs recip_tensor: "
            "ttnn.create_layer_norm_reciprocals)"
        )

    if sharded:
        if input_mc.buffer_type != ttnn.BufferType.L1:
            raise NativeRefusal("gen_layer_norm: a sharded input must be sharded in L1")
        _pd.shard_geometry(input_tensor)  # ValueError for a shard spec that does not cover the tensor

    if recip_tensor is not None:
        if not _on_device(recip_tensor) or recip_tensor.device().id() != input_tensor.device().id():
            raise NativeRefusal("gen_layer_norm: recip_tensor must be on the input's device")

    if memory_config is not None:
        if sharded:
            if (
                memory_config.memory_layout != input_mc.memory_layout
                or memory_config.buffer_type != input_mc.buffer_type
            ):
                raise NativeRefusal(
                    "gen_layer_norm: a sharded input needs a sharded output of the same memory layout and buffer type"
                )
            if memory_config.shard_spec != input_mc.shard_spec:
                # Every core produces its own output shard in place: the output is sharded like the input.
                raise NativeRefusal("gen_layer_norm: a sharded input needs an output with the input's shard spec")
        elif memory_config.memory_layout != _ML.INTERLEAVED and layout != ttnn.TILE_LAYOUT:
            # A sharded output's pages are tiles for the writers here; ROW_MAJOR shards cut the sticks.
            raise NativeRefusal("gen_layer_norm: a ROW_MAJOR interleaved input needs an interleaved output")

    if program_config is not None:
        is_sharded_config = isinstance(program_config, _LN_SHARDED_CFG)
        if not is_sharded_config and not isinstance(program_config, _LN_DEFAULT_CFG):
            raise NativeRefusal(f"gen_layer_norm: unknown program_config type {type(program_config).__name__}")
        if sharded and not is_sharded_config:
            raise NativeRefusal("gen_layer_norm: a sharded input needs a LayerNormShardedMultiCoreProgramConfig")
        if not sharded and is_sharded_config:
            raise NativeRefusal("gen_layer_norm: an interleaved input needs a LayerNormDefaultProgramConfig")
        if is_sharded_config:
            _check_sharded_program_config(program_config, input_mc.shard_spec)
            if program_config.inplace and memory_config is not None and memory_config != input_mc:
                raise NativeRefusal("gen_layer_norm: inplace=True needs the input's own sharded output config")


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
    recip_tensor=None,
    normalized_dims=1,
):
    """Runtime gate. ValueError for a malformed call; UnsupportedAxisValue / ExcludedCell for a cell outside
    SUPPORTED or inside EXCLUSIONS. Returns the axes cell of the call."""
    _check_call(
        input_tensor,
        weight,
        bias,
        residual_input_tensor,
        memory_config,
        program_config,
        recip_tensor,
        normalized_dims,
    )

    if compute_kernel_config is None:
        compute_kernel_config = default_compute_kernel_config()
    input_mc = input_tensor.memory_config()
    present = weight if weight is not None else bias
    axes = {
        "dtype": input_tensor.dtype,
        "fp32_dest_acc_en": bool(compute_kernel_config.fp32_dest_acc_en),
        "layout": input_tensor.layout,
        "affine": _affine_tag(weight, bias),
        "affine_dtype": present.dtype if present is not None else "none",
        "affine_layout": present.layout if present is not None else "none",
        "residual": "residual" if residual_input_tensor is not None else "no_residual",
        "memory_layout": input_mc.memory_layout,
        "in_buffer": input_mc.buffer_type,
        "output_memory": _output_memory_tag(input_mc, memory_config),
        "program_config": _program_config_tag(program_config),
        "orientation": input_mc.shard_spec.orientation if input_mc.memory_layout != _ML.INTERLEAVED else "none",
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((list(input_tensor.shape),), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_layer_norm: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            cell = ", ".join(f"{k}={v!r}" for k, v in exc.items())
            raise ExcludedCell(f"gen_layer_norm: unsupported combination (refinement candidate): {cell}")
    return axes


# ---------------------------------------------------------------------------
# Plan report and public entry point
# ---------------------------------------------------------------------------


def _plan_for(
    input_tensor, weight, bias, compute_kernel_config, shard=None, residual=None, statistics=False, normalized_dims=1
) -> Plan:
    """`shard`: the input's ShardGeometry when the caller already has it (None: derived here). `statistics`: the
    call also writes mean / rstd (aten_layer_norm's stats=True; their CB is part of the footprint).
    `normalized_dims`: k (aten_layer_norm Refinement 5)."""
    present = weight if weight is not None else bias
    grid = input_tensor.device().compute_with_storage_grid_size()
    if shard is None:
        shard = _pd.shard_geometry(input_tensor)
    return _pd.select_plan(
        shape=list(input_tensor.shape),
        dtype=input_tensor.dtype,
        fp32_dest_acc_en=bool(compute_kernel_config.fp32_dest_acc_en),
        affine_dtype=present.dtype if present is not None else None,
        n_affine=int(weight is not None) + int(bias is not None),
        grid_xy=(grid.x, grid.y),
        shard=shard.plan_key() if shard is not None else None,
        input_buffer_type=input_tensor.memory_config().buffer_type,
        row_major=input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT,
        residual=residual is not None,
        has_bias=bias is not None,
        residual_dtype=residual.dtype if residual is not None and residual.dtype != input_tensor.dtype else None,
        statistics=statistics,
        norm_dims=int(normalized_dims),
    )


def gen_layer_norm_plan(
    input_tensor: ttnn.Tensor,
    *,
    epsilon: float = 1e-12,
    weight: Optional[ttnn.Tensor] = None,
    bias: Optional[ttnn.Tensor] = None,
    residual_input_tensor: Optional[ttnn.Tensor] = None,
    memory_config: Optional[ttnn.MemoryConfig] = None,
    program_config=None,
    compute_kernel_config=None,
    recip_tensor: Optional[ttnn.Tensor] = None,
    statistics: bool = False,
    normalized_dims: int = 1,
) -> Plan:
    """The plan gen_layer_norm selects for this call (regime, block extents, cores, per-core footprint),
    without dispatching anything (BB-08). The entry point uses the same function. `statistics`: as
    gen_layer_norm's `statistics_tensors` given (the mean / rstd outputs). `normalized_dims`: as gen_layer_norm's."""
    if compute_kernel_config is None:
        compute_kernel_config = default_compute_kernel_config()
    return _plan_for(
        input_tensor,
        weight,
        bias,
        compute_kernel_config,
        residual=residual_input_tensor,
        statistics=statistics,
        normalized_dims=normalized_dims,
    )


def gen_layer_norm(
    input_tensor: ttnn.Tensor,
    *,
    epsilon: float = 1e-12,
    weight: Optional[ttnn.Tensor] = None,
    bias: Optional[ttnn.Tensor] = None,
    residual_input_tensor: Optional[ttnn.Tensor] = None,
    memory_config: Optional[ttnn.MemoryConfig] = None,
    program_config=None,
    compute_kernel_config=None,
    recip_tensor: Optional[ttnn.Tensor] = None,
    queue_id: Optional[int] = None,
    cq_id: Optional[int] = None,
    statistics_tensors: Optional[tuple] = None,
    normalized_dims: int = 1,
) -> ttnn.Tensor:
    """`queue_id` (or its alias `cq_id`): the command queue the call's one program is dispatched on, as the native
    operation object takes it -- None: the thread's current queue; an id the device does not have is refused by
    the dispatch (RuntimeError "cq_id N is out of range"), as the native op refuses it.
    `statistics_tensors` (aten_layer_norm's stats=True): (mean, rstd), allocated by the caller -- float32 TILE, one
    placement, a tile per tile-row of the input (shape x.shape[:-1] + [1]); the same program writes each tile-row's
    row mean and rstd into them (the exact path's statistics; any other plan is refused: RegimeNotBuilt).
    `normalized_dims` (aten_layer_norm Refinement 5): normalize over the last k dims of the input instead of the last
    one -- weight / bias of the input's last k dims (TILE), mean / rstd one tile per group (shape x.shape[:-k] +
    [1] * k); built on the exact path only (any other plan is refused: RegimeNotBuilt)."""
    selected_queue = queue_id if queue_id is not None else cq_id
    if selected_queue is not None:
        with ttnn.command_queue(selected_queue):
            return gen_layer_norm(
                input_tensor,
                epsilon=epsilon,
                weight=weight,
                bias=bias,
                residual_input_tensor=residual_input_tensor,
                memory_config=memory_config,
                program_config=program_config,
                compute_kernel_config=compute_kernel_config,
                recip_tensor=recip_tensor,
                statistics_tensors=statistics_tensors,
                normalized_dims=normalized_dims,
            )
    # Registry gate first, before any other work (it resolves compute_kernel_config=None itself).
    validate(
        input_tensor,
        epsilon=epsilon,
        weight=weight,
        bias=bias,
        residual_input_tensor=residual_input_tensor,
        memory_config=memory_config,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        recip_tensor=recip_tensor,
        normalized_dims=normalized_dims,
    )
    if compute_kernel_config is None:
        compute_kernel_config = default_compute_kernel_config()

    def allocate_output():
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([int(d) for d in input_tensor.shape]),
            input_tensor.dtype,
            input_tensor.layout,
            input_tensor.device(),
            memory_config if memory_config is not None else input_tensor.memory_config(),
        )

    if input_tensor.volume() == 0:
        return allocate_output()  # an empty tensor has no rows: no program runs

    # Plan and regime refusal come before the output allocation: a refused call allocates nothing.
    shard = _pd.shard_geometry(input_tensor)
    statistics = statistics_tensors is not None
    plan = _plan_for(
        input_tensor, weight, bias, compute_kernel_config, shard, residual_input_tensor, statistics, normalized_dims
    )
    _pd.require_built(plan)
    if normalized_dims >= 2 and not plan.exact_statistics:
        raise _pd.RegimeNotBuilt(
            f"gen_layer_norm: normalized_shape over {normalized_dims} dims is built on the exact-statistics path only"
        )
    if statistics and not plan.emit_statistics:
        raise _pd.RegimeNotBuilt(
            f"gen_layer_norm: mean / rstd outputs are built on the exact-statistics path only (regime {plan.regime!r})"
        )
    if statistics:
        for name, tensor in zip(("mean", "rstd"), statistics_tensors):
            # (k >= 2: one tile per group -- the plan's "tile-rows" are the groups)
            assert tensor.buffer_num_pages() == plan.tensor_tile_rows, f"{name}: one tile per tile-row of the input"
    # inplace=True (sharded program config): the input's own shards are the output; nothing is allocated.
    inplace = bool(getattr(program_config, "inplace", False))
    output_tensor = input_tensor if inplace else allocate_output()

    descriptor = _pd.build_program(
        plan,
        _pd.plan_geometry(plan, shard),
        input_tensor,
        weight,
        bias,
        residual_input_tensor,
        output_tensor,
        _pd.resolve_compute_config(compute_kernel_config),
        epsilon,
        statistics_tensors,
    )
    io_tensors = [input_tensor]
    if weight is not None:
        io_tensors.append(weight)
    if bias is not None:
        io_tensors.append(bias)
    if residual_input_tensor is not None:
        io_tensors.append(residual_input_tensor)
    if statistics:
        io_tensors += list(statistics_tensors)
    io_tensors.append(output_tensor)  # last: the tensor generic_op returns
    result = ttnn.generic_op(io_tensors, descriptor)
    return input_tensor if inplace else result
