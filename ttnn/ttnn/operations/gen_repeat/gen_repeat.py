# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_repeat: out = x.repeat(reps), materialized bit for bit in one device program.

Contract (every call form ttnn.repeat takes in ttnn's own tests): x of any rank on a device,
interleaved or sharded (height / width / block / ND) in DRAM or L1, TILE or ROW_MAJOR, dtype bfloat16 / float32 / int32 / uint32 /
uint16 (both layouts) or bfloat8_b (TILE); TILE with any tile x carries (32x32, 16x16, 8x32, 32x16, ..., transposed),
which the out takes too (bfloat8_b across tile padding: 32x32 only); reps a list / tuple / ttnn.Shape of non-negative
ints. A reps shorter than x's rank is padded with 1s at the front, a longer one adds leading
dims. Keywords: memory_config (interleaved or sharded, DRAM or L1; a sharded one without a shard
spec gets one derived as ttnn.repeat derives it; None keeps x's placement, a sharded x's shard spec
rescaled or re-derived for the out shape) and optional_output_tensor (the out shape, dtype and
layout; any placement).

Returns what ttnn.repeat returns: an empty out (a 0 in reps or in x's shape) is allocated with
no program; every rep 1 with x's placement returns x itself (same rank) or a view of its buffer
(more dims); every other call launches exactly one program (regimes in
gen_repeat_program_descriptor.py).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .gen_repeat_program_descriptor import (
    _is_block_float,
    get_program,
    is_default_tile,
    tile_key,
    needs_element_gather,
    plan_report as _plan_report,
)

TILE_DIM = 32


def canonical_call(shape, reps):
    """(x shape, reps) padded with leading 1s to one rank, as ints."""
    shape = [int(d) for d in shape]
    reps = [int(r) for r in reps]
    n = max(len(shape), len(reps))
    return [1] * (n - len(shape)) + shape, [1] * (n - len(reps)) + reps


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """Alignment of the OUTPUT shape (x's shape times reps, dim by dim, after padding the
    shorter of the two with leading 1s)."""
    scenario = inputs[0]
    shape, reps = canonical_call(scenario["shape"], scenario["reps"])
    out = [d * r for d, r in zip(shape, reps)]
    h_out = out[-2] if len(out) > 1 else 1
    if out[-1] % TILE_DIM:
        return "w_non_aligned"
    if h_out % TILE_DIM:
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "alignment": ["tile_aligned", "h_non_aligned", "w_non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _refuse(message):
    raise ValueError(f"gen_repeat: {message}")


_PLACEMENTS = (ttnn.BufferType.DRAM, ttnn.BufferType.L1)
_MEMORY_LAYOUTS = (
    ttnn.TensorMemoryLayout.INTERLEAVED,
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ttnn.TensorMemoryLayout.ND_SHARDED,
)


def _check_placement(what, mc):
    if mc.memory_layout not in _MEMORY_LAYOUTS or mc.buffer_type not in _PLACEMENTS:
        _refuse(f"{what} must be interleaved or sharded in DRAM or L1, got {mc.memory_layout} in {mc.buffer_type}")


def _check_contract(input_tensor, reps, memory_config=None):
    """Contract checks (ValueError) that run before the SUPPORTED gate. Returns the canonical
    (x shape, reps)."""
    if isinstance(reps, ttnn.Shape):
        reps = list(reps)
    if not isinstance(reps, (list, tuple)):
        _refuse(f"reps must be a list, tuple or ttnn.Shape of ints, got {type(reps).__name__}")
    try:
        reps = [int(r) for r in reps]
    except (TypeError, ValueError):
        _refuse(f"reps must hold ints, got {reps!r}")
    if len(reps) == 0:
        _refuse("reps must hold at least one repetition count")
    if any(r < 0 for r in reps):
        _refuse(f"every repetition count must be non-negative, got {reps}")
    shape = list(input_tensor.shape)
    if len(shape) == 0:
        _refuse("input must have rank >= 1")
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        _refuse("input must be on a device")
    _check_placement("input", input_tensor.memory_config())
    if memory_config is not None:
        _check_placement("memory_config", memory_config)
    if input_tensor.layout == ttnn.TILE_LAYOUT and not is_default_tile(input_tensor.tile):
        # Any tile shape (16x16, 8x32, 32x16, ...) and a transposed tile: the out takes x's tile. The element gather
        # rebuilds shared-exponent blocks only in the default geometry, so a bfloat8_b call that needs it refuses.
        if _is_block_float(input_tensor.dtype) and needs_element_gather(input_tensor, *canonical_call(shape, reps)):
            _refuse(f"a {input_tensor.dtype} gather across tile padding needs {TILE_DIM}x{TILE_DIM} tiles")
    if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT and input_tensor.dtype == ttnn.bfloat8_b:
        _refuse("bfloat8_b has no ROW_MAJOR form")
    return canonical_call(shape, reps)


def validate(input_tensor, reps, memory_config=None):
    shape, reps = _check_contract(input_tensor, reps, memory_config)

    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }
    scenario = {"shape": shape, "reps": reps}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_repeat: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_repeat: unsupported combination (refinement candidate): {exc}")

    return shape, reps


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _check_output_tensor(output_tensor, out_shape, input_tensor, memory_config):
    if list(output_tensor.shape) != list(out_shape):
        _refuse(f"optional_output_tensor has shape {list(output_tensor.shape)}, the out shape is {out_shape}")
    if output_tensor.dtype != input_tensor.dtype or output_tensor.layout != input_tensor.layout:
        _refuse("optional_output_tensor must have the input's dtype and layout")
    if input_tensor.layout == ttnn.TILE_LAYOUT and tile_key(output_tensor.tile) != tile_key(input_tensor.tile):
        _refuse("optional_output_tensor must have the input's tile")
    if not ttnn.is_tensor_storage_on_device(output_tensor):
        _refuse("optional_output_tensor must be on a device")
    out_mc = output_tensor.memory_config()
    _check_placement("optional_output_tensor", out_mc)
    if output_tensor.volume() > 0 and output_tensor.buffer_address() == input_tensor.buffer_address():
        raise RuntimeError("gen_repeat: optional_output_tensor must not alias the input buffer")
    if memory_config is not None and (memory_config.is_sharded() or out_mc.is_sharded()):
        # The request must describe the placement of the tensor it lands in (ttnn.repeat's checks).
        if memory_config.buffer_type != out_mc.buffer_type or memory_config.is_sharded() != out_mc.is_sharded():
            raise RuntimeError(
                f"gen_repeat: memory_config {memory_config} must match optional_output_tensor's {out_mc}"
            )
        if memory_config.shard_spec is not None:  # a legacy 2D spec (an ND one may ride along)
            if memory_config.shard_spec != out_mc.shard_spec:
                raise RuntimeError(
                    "gen_repeat: memory_config shard_spec must match optional_output_tensor's "
                    f"({memory_config.shard_spec} vs {out_mc.shard_spec})"
                )
        elif memory_config.nd_shard_spec is not None:
            if memory_config.nd_shard_spec != out_mc.nd_shard_spec:
                raise RuntimeError(
                    "gen_repeat: memory_config nd_shard_spec must match optional_output_tensor's "
                    f"({memory_config.nd_shard_spec} vs {out_mc.nd_shard_spec})"
                )
        if _has_shard_spec(memory_config):
            if _lockstep(memory_config) != _lockstep(out_mc):
                raise RuntimeError("gen_repeat: memory_config allocation mode must match optional_output_tensor's")


def _has_shard_spec(mc):
    return mc.shard_spec is not None or mc.nd_shard_spec is not None


def _lockstep(mc):
    return "range_lockstep_allocation=1" in str(mc)


# --- output placement: the shard spec ttnn.repeat gives an out it derives itself ----------------------------------------
# Black-box rules of ttnn.repeat (public API probes, op_requirements Refinement 2):
#  - memory_config None on a sharded x: x's spec rescaled when the repeat keeps every shard whole (TILE: any
#    layout repeated along W; a width-sharded x repeated above W; ROW_MAJOR: a height-sharded x repeated along W;
#    x evenly sharded and, TILE, tile-aligned), else derived for the out shape as below, in x's memory layout.
#  - a sharded memory_config without a spec: x's spec rescaled as above when x has that same memory layout, else
#    derived on the compute grid: HEIGHT div_up(H, cores) rows, WIDTH div_up(W, cores) cols, BLOCK div_up over
#    grid rows / cols (TILE: rounded up to the tile; ROW_MAJOR WIDTH: widened to an L1-aligned divisor of W, or
#    interleaved when none exists; ROW_MAJOR BLOCK: tile-sized shards when the direct split is unaligned or uneven).
#    The grid shrinks to the shards the out fills; x's orientation is kept.
#  - an empty out of a sharded placement is interleaved in the same buffer type.


def _tile_hw(tensor):
    """(tile height, tile width) of a TILE tensor."""
    return tuple(int(v) for v in tensor.tile.tile_shape)


def _flat_hw(shape, layout, tile_hw=(TILE_DIM, TILE_DIM)):
    """(height, width) of a shape flattened to 2D the way a 2D shard spec cuts it."""
    shape = [int(d) for d in shape]
    if len(shape) == 1:
        shape = [1] + shape
    outer = 1
    for d in shape[:-2]:
        outer *= d
    h, w = shape[-2], shape[-1]
    if layout == ttnn.TILE_LAYOUT:
        h, w = _round_up(h, tile_hw[0]), _round_up(w, tile_hw[1])
    return outer * h, w


def _round_up(a, b):
    return -(-a // b) * b


def _rescaled_spec(input_tensor, shape, reps):
    """x's legacy shard spec rescaled for the out, or None when ttnn.repeat re-derives it."""
    in_mc = input_tensor.memory_config()
    spec = in_mc.shard_spec
    if spec is None:
        return None
    layout = input_tensor.layout
    sh, sw = (int(v) for v in spec.shape)
    tile_h, tile_w = _tile_hw(input_tensor) if layout == ttnn.TILE_LAYOUT else (TILE_DIM, TILE_DIM)
    hp, wp = _flat_hw(shape, layout, (tile_h, tile_w))
    if hp % sh or wp % sw:
        return None
    if layout == ttnn.TILE_LAYOUT and (shape[-1] % tile_w or (len(shape) > 1 and shape[-2] % tile_h)):
        return None
    upper = 1
    for r in reps[:-1]:
        upper *= int(r)
    r_w = int(reps[-1])
    ml = in_mc.memory_layout
    if upper > 1:
        if ml != ttnn.TensorMemoryLayout.WIDTH_SHARDED:
            return None
        sh *= upper
    if r_w > 1:
        if layout == ttnn.ROW_MAJOR_LAYOUT and ml != ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
            return None
        sw *= r_w
    return ttnn.MemoryConfig(ml, in_mc.buffer_type, ttnn.ShardSpec(spec.grid, (sh, sw), spec.orientation))


def _derived_spec(memory_layout, buffer_type, out_shape, input_tensor):
    """The shard spec ttnn.repeat derives on the compute grid; an interleaved config when it finds none."""
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    layout = input_tensor.layout
    in_spec = input_tensor.memory_config().shard_spec if input_tensor.is_sharded() else None
    orientation = in_spec.orientation if in_spec is not None else ttnn.ShardOrientation.ROW_MAJOR
    row_wise = orientation == ttnn.ShardOrientation.ROW_MAJOR
    tile = layout == ttnn.TILE_LAYOUT
    tile_h, tile_w = _tile_hw(input_tensor) if tile else (TILE_DIM, TILE_DIM)
    ho, wo = _flat_hw(out_shape, layout, (tile_h, tile_w))
    elem = int(input_tensor.element_size())
    align = int(ttnn.get_l1_alignment())
    interleaved = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)

    def cut(extent, parts, tile_dim):
        size = -(-extent // parts)
        return _round_up(size, tile_dim) if tile else size

    if memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        sh = cut(ho, num_cores, tile_h)
        shard, used = (sh, wo), -(-ho // sh)
        cores = ttnn.num_cores_to_corerangeset(used, grid, row_wise)
    elif memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        sw = cut(wo, num_cores, tile_w)
        if not tile:
            while sw <= wo and ((sw * elem) % align or wo % sw):
                sw += 1
            if sw > wo:
                return interleaved
        shard, used = (ho, sw), -(-wo // sw)
        cores = ttnn.num_cores_to_corerangeset(used, grid, row_wise)
    elif memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        sh, sw = cut(ho, grid.y, tile_h), cut(wo, grid.x, tile_w)
        if not tile and ((sw * elem) % align or wo % sw):
            sh, sw = _round_up(sh, TILE_DIM), _round_up(-(-wo // grid.x), TILE_DIM)
        nx, ny = -(-wo // sw), -(-ho // sh)
        end = ttnn.CoreCoord(nx - 1, ny - 1) if row_wise else ttnn.CoreCoord(ny - 1, nx - 1)
        shard = (sh, sw)
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), end)})
    else:
        _refuse(f"a {memory_layout} memory_config needs a shard spec")
    return ttnn.MemoryConfig(memory_layout, buffer_type, ttnn.ShardSpec(cores, shard, orientation))


def resolve_output_memory_config(input_tensor, shape, reps, out_shape, memory_config):
    """The out placement of a call without optional_output_tensor (shape / reps canonical)."""
    in_mc = input_tensor.memory_config()
    if memory_config is not None and (not memory_config.is_sharded() or _has_shard_spec(memory_config)):
        return memory_config
    if memory_config is None and not in_mc.is_sharded():
        return in_mc
    if 0 in out_shape:
        buffer_type = in_mc.buffer_type if memory_config is None else memory_config.buffer_type
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)
    if memory_config is None:
        if all(int(r) == 1 for r in reps):
            return in_mc
        layout, buffer_type = in_mc.memory_layout, in_mc.buffer_type
        if in_mc.shard_spec is None:  # ND-only x: no 2D spec to rescale or derive in its layout
            return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)
    else:
        layout, buffer_type = memory_config.memory_layout, memory_config.buffer_type
    if in_mc.is_sharded() and in_mc.memory_layout == layout and in_mc.buffer_type == buffer_type:
        if all(int(r) == 1 for r in reps):
            return in_mc
        rescaled = _rescaled_spec(input_tensor, shape, reps)
        if rescaled is not None:
            return rescaled
    if buffer_type != ttnn.BufferType.L1:
        _refuse(f"a sharded {buffer_type} memory_config needs a shard spec")
    return _derived_spec(layout, buffer_type, out_shape, input_tensor)


def _allocate_out(input_tensor, out_shape, output_mc):
    """The out buffer: x's dtype and layout, and x's tile (shape and transpose flags) when TILE."""
    if input_tensor.layout == ttnn.TILE_LAYOUT and not is_default_tile(input_tensor.tile):
        spec = ttnn.TensorSpec(
            ttnn.Shape(out_shape), input_tensor.dtype, input_tensor.layout, output_mc, tile=input_tensor.tile
        )
        return ttnn._ttnn.operations.core.allocate_tensor_on_device(spec, input_tensor.device())
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), input_tensor.dtype, input_tensor.layout, input_tensor.device(), output_mc
    )


def gen_repeat(input_tensor, reps=None, *, repeat_dims=None, memory_config=None, optional_output_tensor=None):
    """out = input_tensor.repeat(*reps) with ttnn.repeat's call forms and returns: dtype and
    layout of the input; memory_config (None: the input's); optional_output_tensor."""
    reps = repeat_dims if reps is None else reps
    if reps is not None and not isinstance(reps, (list, tuple, ttnn.Shape)):
        try:
            reps = [int(r) for r in reps]  # other sequences of ints
        except (TypeError, ValueError):
            _refuse(f"reps must be a sequence of ints, got {type(reps).__name__}")
    if reps is None:
        _refuse("reps (repeat_dims) is required")
    shape, reps = validate(input_tensor, reps, memory_config)
    out_shape = [d * r for d, r in zip(shape, reps)]

    if optional_output_tensor is not None:
        _check_output_tensor(optional_output_tensor, out_shape, input_tensor, memory_config)
        output_mc = optional_output_tensor.memory_config()
    else:
        output_mc = resolve_output_memory_config(input_tensor, shape, reps, out_shape, memory_config)

    if 0 in out_shape:
        # Nothing to move: native allocates the empty out and launches no program.
        if optional_output_tensor is not None:
            return optional_output_tensor
        return _allocate_out(input_tensor, out_shape, output_mc)

    if all(r == 1 for r in reps) and optional_output_tensor is None and output_mc == input_tensor.memory_config():
        # Native returns the input's buffer: the input itself, or a view when reps adds dims.
        if len(out_shape) == len(input_tensor.shape):
            return input_tensor
        return _metadata_view(input_tensor, out_shape)

    if optional_output_tensor is not None:
        output_tensor = optional_output_tensor
    else:
        output_tensor = _allocate_out(input_tensor, out_shape, output_mc)

    program_descriptor = get_program(input_tensor, output_tensor, shape, reps)
    return ttnn.generic_op([input_tensor, output_tensor], program_descriptor)


def plan_report(input_tensor: ttnn.Tensor, reps, memory_config=None) -> dict:
    """The plan a program-launching call with these inputs selects (BB-08): regime, cores,
    block sizes and every core's work range."""
    shape, reps = validate(input_tensor, reps, memory_config)
    out_shape = [d * r for d, r in zip(shape, reps)]
    output_tensor = _allocate_out(
        input_tensor, out_shape, resolve_output_memory_config(input_tensor, shape, reps, out_shape, memory_config)
    )
    return _plan_report(input_tensor, output_tensor, shape, reps)


# --- metadata views, without a native ttnn op ---------------------------------------------------------------------------
# tt::tt_metal::view, bound as ttnn._ttnn.tensor.experimental_tensor_view (the tt-metal change in this op's outside.patch):
# the input's buffer and tensor topology under a new (logical, padded) spec, no device program. This is what ttnn.view
# returns: the padded shape of a TILE tensor is the logical shape with its last two dims up to the tile, of a ROW_MAJOR
# tensor the logical shape itself.
_tensor_view = getattr(ttnn._ttnn.tensor, "experimental_tensor_view", None)


def _metadata_view(input_tensor, out_shape, padded_shape=None):
    out_shape = [int(d) for d in out_shape]
    if padded_shape is None:
        padded = list(out_shape)
        if input_tensor.layout == ttnn.TILE_LAYOUT:
            tile_h, tile_w = (int(d) for d in input_tensor.tile.tile_shape)
            while len(padded) < 2:
                padded.insert(0, 1)
            padded[-2] = -(-padded[-2] // tile_h) * tile_h
            padded[-1] = -(-padded[-1] // tile_w) * tile_w
    else:
        padded = [int(d) for d in padded_shape]
    if out_shape == [int(d) for d in input_tensor.shape] and padded == [int(d) for d in input_tensor.padded_shape]:
        return input_tensor
    if _tensor_view is None:
        raise RuntimeError(
            "gen_repeat: this ttnn build lacks ttnn._ttnn.tensor.experimental_tensor_view, the metadata view the op returns "
            "where ttnn returns a view (ops/gen_repeat/outside.patch; the library's setup applies it)"
        )
    return _tensor_view(input_tensor, ttnn.Shape(out_shape), ttnn.Shape(padded))

# ttnn documents the call forms of ttnn.repeat in its docstring (a dtype/layout table and the memory support): ttnn's own tests read that
# table to choose the inputs they run, so the op carries the same text, followed by its own description.
_NATIVE_DOC = "\n        Returns a tensor that repeats `input_tensor` along each dimension the number of times given in `repeat_dims`.\n\n        Args:\n            input_tensor (ttnn.Tensor): the input tensor.\n            repeat_dims (List[int]): the number of repetitions for each dimension. A list shorter than the tensor's rank is padded with 1s at the front, and a longer list adds leading dimensions to the output.\n\n        Keyword Args:\n            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`: an interleaved input keeps its memory configuration. A sharded input keeps its memory layout and buffer type, with a shard spec derived for the output shape, when such a spec can be derived; otherwise, and for an empty output, the output is interleaved in the input's buffer type. When ``optional_output_tensor`` is given, the output uses its memory configuration.\n            optional_output_tensor (ttnn.Tensor, optional): Preallocated output tensor, with the output's shape, dtype and layout. Defaults to `None`.\n\n        Returns:\n            ttnn.Tensor: the output tensor, with the same dtype and layout as the input.\n\n        Note:\n            Supported dtypes and layouts:\n\n            .. list-table::\n               :header-rows: 1\n\n               * - Dtypes\n                 - Layouts\n               * - BFLOAT16, FLOAT32, INT32, UINT32, UINT16\n                 - TILE, ROW_MAJOR\n               * - BFLOAT8_B\n                 - TILE\n\n            A 0 in ``repeat_dims`` returns an empty tensor.\n\n            For a ``BFLOAT16`` TILE input whose last two dims are not both multiples of 32, input values must not be NaN.\n\n        Memory Support:\n            - Interleaved: DRAM and L1\n            - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED input and output in L1; DRAM-sharded input is also accepted with an interleaved ``memory_config``\n            - ND sharded: DRAM and L1\n    "
gen_repeat.__doc__ = _NATIVE_DOC + ("\n" + gen_repeat.__doc__ if gen_repeat.__doc__ else "")
