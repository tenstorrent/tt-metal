# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""
groupnorm_sc_N_1_HW_C_b — GroupNorm over an (N, 1, HW, C) channels-last activation.

One `ttnn.generic_op` dispatch per call. Two-pass statistics (shifted moments Σ(x−k), Σx(x−k) per
channel, k one sample per group) on a row-split, multi-core grid; per-core partials are collapsed to
group lanes, gathered to a per-unit root, finalized to [rstd, mean], multicast back, expanded to
per-channel a = rstd·γ and b' = mean·a − β, and applied as y = x·a − b'. Design: op_design.md.

Interleaved input (DRAM or L1) -> interleaved TILE output, DRAM by default or in the buffer type `memory_config`
asks for (ttnn.L1_MEMORY_CONFIG / ttnn.DRAM_MEMORY_CONFIG; Refinement 11). L1 BLOCK_SHARDED or HEIGHT_SHARDED input (either
shard orientation; Refinement 12) -> an output with the input's layout and memory config (identical shard spec;
`memory_config` must be None or the input's own); the shards are consumed and produced in place by the kernels
(zero-copy circular buffers). in_place=True (sharded only) writes the result over the input's own shard and returns the input tensor: no second buffer, the output CBs
are the input shard's bytes.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

# ---------------------------------------------------------------------------
# Tuning overrides (module-level, mutated in place; never rebound)
# ---------------------------------------------------------------------------
#
# None = use the derived default. Read at every call and folded into the program
# descriptor (CB sizes, RT args), so a monkeypatched value always takes effect.
TUNING_OVERRIDES = {
    "max_resident_chunks": None,
    "chunk_tiles_target": None,
    "max_cores": None,
    # Exact (hi / lo) moment combine, Refinement 13 debug; None = a Float32 input only (program descriptor
    # GATHER_ROWS_CHOICES comment). Gathered rows per unit core (1 or 2; exact plans only); None = 2 where it fits,
    # else 1. Tests of the precision paths and the fallback.
    "exact_moments": None,
    "gather_rows": None,
    # Profiling only: compile the per-chunk device zones in (perf_instrumentation.hpp). No effect without the profiler.
    "chunk_zones": None,
}


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (verbatim from the task statement)
# ---------------------------------------------------------------------------


def _placement(inputs):
    """The shard (grid_x, grid_y), or None for an interleaved entry (2-tuple or `"L1"`)."""
    p = inputs[2] if len(inputs) > 2 else None
    return p if isinstance(p, tuple) else None


def _shard_kind(inputs):
    """None (interleaved), "BS" (BLOCK_SHARDED ROW_MAJOR), "COL" (BLOCK_SHARDED COL_MAJOR) or "HS" (HEIGHT_SHARDED,
    ROW_MAJOR): the optional 4th INPUTS element (Refinement 12)."""
    if _placement(inputs) is None:
        return None
    return inputs[3] if len(inputs) > 3 else "BS"


def _ceil(n, m):
    return -(-n // m)


def tag_alignment(inputs, axes):
    shape = inputs[0]
    HW, C = shape[-2], shape[-1]
    if HW % 32 == 0 and C % 32 == 0:
        return "tile_aligned"
    if C % 32 != 0:
        return "c_non_aligned"
    return "hw_non_aligned"


def tag_memory_layout(inputs, axes):
    kind = _shard_kind(inputs)
    if kind is None:
        return ttnn.TensorMemoryLayout.INTERLEAVED
    if kind == "HS":
        return ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    return ttnn.TensorMemoryLayout.BLOCK_SHARDED


def tag_shard_orientation(inputs, axes):
    kind = _shard_kind(inputs)
    if kind is None:
        return "none"
    return "COL_MAJOR" if kind == "COL" else "ROW_MAJOR"


def tag_in_buffer(inputs, axes):
    # "L1" for an L1-interleaved (`"L1"`) entry and for every sharded entry; "DRAM" for a 2-tuple entry.
    return "L1" if len(inputs) > 2 and inputs[2] is not None else "DRAM"


def tag_shard_fit(inputs, axes):
    p = _placement(inputs)
    if p is None:
        return "none"
    gx, gy = p
    N, _, HW, C = inputs[0]
    rows = N * HW
    hg, wg = (32, 32) if axes["layout"] == ttnn.TILE_LAYOUT else (1, 8)
    kind = _shard_kind(inputs)
    if kind == "HS":
        # [sh, C] shards on gx * gy cores in row-major order; a core left with no rows is "sparse" (INVALID).
        n = gx * gy
        sh = _ceil(_ceil(rows, n), hg) * hg
        if (n - 1) * sh >= rows:
            return "sparse"
        return "even" if sh * n == rows else "ragged"
    if kind == "COL":
        # COL_MAJOR: the grid's x splits the rows and its y splits C.
        gx, gy = gy, gx
    sh = _ceil(_ceil(rows, gy), hg) * hg
    sw = _ceil(_ceil(C, gx), wg) * wg
    if (gy - 1) * sh >= rows or (gx - 1) * sw >= C:
        return "illegal"
    if sh * gy == rows and sw * gx == C:
        return "even"
    return "ragged"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
    "memory_layout": tag_memory_layout,
    "in_buffer": tag_in_buffer,
    "shard_orientation": tag_shard_orientation,
    "shard_fit": tag_shard_fit,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED (Phase 0 + Refinement 1: L1 BLOCK_SHARDED, even shards; Refinement 2: in place on BLOCK_SHARDED;
#    Refinement 3: ragged shards - padded last row / column, shards straddling images, groups straddling columns;
#    Refinement 4: Float32 input (DRAM interleaved), Float32 gamma / beta, TILE-layout gamma / beta;
#    Refinement 5: HW % 32 != 0 (DRAM interleaved): the reader k-fills each image's last tile row's pad rows;
#    Refinement 6: C % 32 != 0 (DRAM interleaved): the last column slice is partial, its pad lanes are masked;
#    Refinement 7: bfloat8_b input (TILE, DRAM interleaved; output bfloat8_b) and bfloat8_b TILE gamma / beta;
#    Refinement 11: L1-interleaved input, and an L1-interleaved output (memory_config) on interleaved input;
#    Refinement 12: L1 HEIGHT_SHARDED input (the block-sharded model with one channel slice), and COL_MAJOR shard
#    orientation (the block-sharded grid's axes transposed))
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "alignment": ["tile_aligned", "hw_non_aligned", "c_non_aligned"],
    "affine": ["gamma_beta", "gamma_only", "no_affine"],
    "affine_dtype": [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, "none"],
    "affine_layout": [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, "none"],
    "memory_layout": [
        ttnn.TensorMemoryLayout.INTERLEAVED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ],
    "shard_fit": ["none", "even", "ragged"],
    # True only on a sharded input (an interleaved input has no L1 shard to write over: ValueError
    # in validate(), INVALID in feature_spec).
    "in_place": [False, True],
    # Input buffer: DRAM interleaved, or L1 (sharded, or interleaved: Refinement 11). The reader's TensorAccessor is
    # bank-agnostic; an L1 input is a live L1 buffer, so l1_cb_budget() already keeps the CBs below it.
    "in_buffer": ["DRAM", "L1"],
    # Requested output memory config (Refinement 11): "default" = None, the input's own config on a sharded input,
    # or an explicit DRAM interleaved config on an interleaved one; "L1_INTERLEAVED" = an L1 interleaved TILE output
    # (interleaved input only: a sharded input keeps its shard spec, ValueError otherwise).
    "out_mem": ["default", "L1_INTERLEAVED"],
    # Shard orientation ("none" on interleaved input). Refinement 12: COL_MAJOR swaps the shard grid's axes (block
    # sharded: the grid's x splits the rows, its y splits C); the planner maps it onto the same logical grid.
    "shard_orientation": ["none", "ROW_MAJOR", "COL_MAJOR"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = [
    # The sharded kernels consume bf16 shards with bf16 ROW_MAJOR gamma / beta (their pilot, staging and
    # pack-untilize paths are bf16 byte math): Float32 / TILE-gamma on BLOCK_SHARDED is scope-parked (INVALID in
    # feature_spec; the op refuses it for a direct caller too).
    {"memory_layout": ttnn.TensorMemoryLayout.BLOCK_SHARDED, "dtype": ttnn.float32},
    {"memory_layout": ttnn.TensorMemoryLayout.BLOCK_SHARDED, "affine_dtype": ttnn.float32},
    {"memory_layout": ttnn.TensorMemoryLayout.BLOCK_SHARDED, "affine_layout": ttnn.TILE_LAYOUT},
    # Refinement 7: bfloat8_b is DRAM interleaved only (sharded bfloat8_b is scope-parked INVALID in feature_spec; the
    # sharded pilot / staging paths are bf16 byte math). A bfloat8_b tensor is TILE by construction (its RM cells are
    # structural INVALID).
    {"memory_layout": ttnn.TensorMemoryLayout.BLOCK_SHARDED, "dtype": ttnn.bfloat8_b},
    {"memory_layout": ttnn.TensorMemoryLayout.BLOCK_SHARDED, "affine_dtype": ttnn.bfloat8_b},
    # Refinement 5 scope is DRAM interleaved (feature_spec INPUTS holds no block-sharded HW % 32 != 0 entry): the
    # sharded planner refuses TILE images that are not whole tile rows, and the RM shard path is not verified there.
    {"memory_layout": ttnn.TensorMemoryLayout.BLOCK_SHARDED, "alignment": "hw_non_aligned"},
    # Refinement 6 scope is DRAM interleaved too (feature_spec INPUTS holds no block-sharded C % 32 != 0 entry): the
    # sharded planner's tile-granular TILE shards and the RM shard path are not verified on a partial last tile column.
    {"memory_layout": ttnn.TensorMemoryLayout.BLOCK_SHARDED, "alignment": "c_non_aligned"},
    # Refinement 11: an L1 interleaved input / output runs the DRAM interleaved kernels unchanged (TensorAccessor
    # banks), so no exclusion. {out_mem: L1_INTERLEAVED, alignment: c_non_aligned} is scope-parked INVALID in
    # feature_spec only: the op runs it (unit-tested), nothing refuses it.
    # HEIGHT_SHARDED (Refinement 12) mirrors BLOCK_SHARDED's scope: bf16 shards with bf16 ROW_MAJOR gamma / beta
    # (Float32, bfloat8_b and TILE gamma / beta are scope-parked INVALID in feature_spec), and tile-aligned images
    # (the callers pad C to 32 and N*HW to ncores*32).
    {"memory_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "dtype": ttnn.float32},
    {"memory_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "dtype": ttnn.bfloat8_b},
    {"memory_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "affine_dtype": ttnn.float32},
    {"memory_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "affine_dtype": ttnn.bfloat8_b},
    {"memory_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "affine_layout": ttnn.TILE_LAYOUT},
    {"memory_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "alignment": "hw_non_aligned"},
    {"memory_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "alignment": "c_non_aligned"},
]


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _shard_placement(input_tensor):
    """(grid_x, grid_y) of a sharded input's shard grid, or None for an interleaved one."""
    if not input_tensor.is_sharded():
        return None
    # ttnn.Tensor has no shard_spec() method; the spec lives on the memory config.
    spec = input_tensor.memory_config().shard_spec
    if spec is None:
        return None
    bbox = spec.grid.bounding_box()
    return (bbox.end.x - bbox.start.x + 1, bbox.end.y - bbox.start.y + 1)


def _affine_axes(gamma, beta):
    if gamma is not None and beta is not None:
        affine = "gamma_beta"
    elif gamma is not None:
        affine = "gamma_only"
    elif beta is not None:
        # Outside the TARGET universe (no beta-only cell); refused below via SUPPORTED.
        affine = "beta_only"
    else:
        affine = "no_affine"
    ref = gamma if gamma is not None else beta
    if ref is None:
        return affine, "none", "none"
    return affine, ref.dtype, ref.layout


def _out_mem_axis(input_tensor, memory_config):
    """The out_mem axis of a requested output memory config (Refinement 11).

    None is the default placement. On a sharded input the only other admitted value is the input's own config, also
    the default (validate() raised ValueError for any other one before this). On an interleaved input an explicit
    DRAM interleaved config is the default placement and an L1 interleaved one is L1_INTERLEAVED; anything else (a
    sharded output from an interleaved input) is out of scope, and its repr is in no SUPPORTED list."""
    if memory_config is None or input_tensor.is_sharded():
        return "default"
    if memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        if memory_config.buffer_type == ttnn.BufferType.L1:
            return "L1_INTERLEAVED"
        if memory_config.buffer_type == ttnn.BufferType.DRAM:
            return "default"
    return repr(memory_config)


def validate(input_tensor, num_groups, *, gamma=None, beta=None, eps=1e-5, in_place=False, memory_config=None):
    # (1) Structural ValueErrors.
    shape = tuple(input_tensor.shape)
    if len(shape) != 4:
        raise ValueError(f"groupnorm_sc_N_1_HW_C_b: input rank must be 4 (N, 1, HW, C), got rank {len(shape)}")
    if shape[1] != 1:
        raise ValueError(f"groupnorm_sc_N_1_HW_C_b: input shape[1] must be 1, got shape {shape}")
    N, _, HW, C = shape
    if not isinstance(num_groups, int) or num_groups < 1 or C % num_groups != 0:
        raise ValueError(f"groupnorm_sc_N_1_HW_C_b: num_groups={num_groups} must be >= 1 and divide C={C}")
    for name, t in (("gamma", gamma), ("beta", beta)):
        if t is not None and tuple(t.shape) != (1, 1, 1, C):
            raise ValueError(f"groupnorm_sc_N_1_HW_C_b: {name} must have shape (1, 1, 1, {C}), got {tuple(t.shape)}")
    if not (eps > 0):
        raise ValueError(f"groupnorm_sc_N_1_HW_C_b: eps must be > 0, got {eps}")
    placement = _shard_placement(input_tensor)
    if in_place and placement is None:
        raise ValueError("groupnorm_sc_N_1_HW_C_b: in_place=True requires a sharded (L1) input")
    # A sharded input keeps its layout and shard spec on the output (in place: the output is the input): no caller
    # converts sharded to interleaved inside the norm, so a memory_config other than the input's own is structural.
    if input_tensor.is_sharded() and memory_config is not None and memory_config != input_tensor.memory_config():
        raise ValueError(
            "groupnorm_sc_N_1_HW_C_b: memory_config must be None or the sharded input's own memory config "
            f"(the output keeps the input's shard spec{'; in_place=True writes the input itself' if in_place else ''}), "
            f"got {memory_config}"
        )

    # (2) Axes.
    affine, affine_dtype, affine_layout = _affine_axes(gamma, beta)
    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "affine": affine,
        "affine_dtype": affine_dtype,
        "affine_layout": affine_layout,
        "in_place": bool(in_place),
    }
    if placement is None:
        inputs = (shape, num_groups)
    else:
        mcfg = input_tensor.memory_config()
        if mcfg.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
            kind = "HS"
        elif mcfg.shard_spec.orientation == ttnn.ShardOrientation.COL_MAJOR:
            kind = "COL"
        else:
            kind = "BS"
        inputs = (shape, num_groups, placement, kind)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    # memory_layout is read from the tensor itself (a width sharding is no cell), and so is the shard orientation
    # (a HEIGHT_SHARDED tensor may be COL_MAJOR too: its shards then run down the grid's columns).
    axes["memory_layout"] = input_tensor.memory_config().memory_layout
    if placement is not None:
        col = input_tensor.memory_config().shard_spec.orientation == ttnn.ShardOrientation.COL_MAJOR
        axes["shard_orientation"] = "COL_MAJOR" if col else "ROW_MAJOR"
    # So is the input buffer (an interleaved tensor may live in L1), and the requested output memory config.
    axes["in_buffer"] = "L1" if input_tensor.memory_config().buffer_type == ttnn.BufferType.L1 else "DRAM"
    axes["out_mem"] = _out_mem_axis(input_tensor, memory_config)
    if gamma is not None and beta is not None and (gamma.dtype != beta.dtype or gamma.layout != beta.layout):
        raise UnsupportedAxisValue(
            "groupnorm_sc_N_1_HW_C_b: gamma and beta must share dtype and layout "
            f"(gamma {gamma.dtype}/{gamma.layout}, beta {beta.dtype}/{beta.layout})"
        )

    # (3) SUPPORTED / EXCLUSIONS.
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"groupnorm_sc_N_1_HW_C_b: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"groupnorm_sc_N_1_HW_C_b: unsupported combination (refinement candidate): {exc}")

    # Shape-class gate: a feasible column-slice count must exist (cross_column_group_combine regime).
    from .groupnorm_sc_N_1_HW_C_b_program_descriptor import formats_of, plan_or_raise

    return plan_or_raise(
        input_tensor,
        num_groups,
        has_gamma=gamma is not None,
        has_beta=beta is not None,
        in_place=bool(in_place),
        fmt=formats_of(input_tensor, gamma, beta),
        out_l1=axes["out_mem"] == "L1_INTERLEAVED",
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def groupnorm_sc_N_1_HW_C_b(
    input_tensor, num_groups, *, gamma=None, beta=None, eps=1e-5, in_place=False, memory_config=None
):
    # memory_config (Refinement 11): interleaved input -> DRAM (None / DRAM) or L1 interleaved TILE output; a sharded
    # input admits only None or its own config (validate()).
    plan = validate(
        input_tensor, num_groups, gamma=gamma, beta=beta, eps=eps, in_place=in_place, memory_config=memory_config
    )

    from .groupnorm_sc_N_1_HW_C_b_program_descriptor import create_program_descriptor

    if in_place:
        # The result overwrites the input's own shard (validate() admits in_place only for a sharded input).
        output_tensor = input_tensor
    else:
        sharded = input_tensor.is_sharded()
        if sharded:
            out_mem_config = input_tensor.memory_config()
        else:
            out_mem_config = ttnn.L1_MEMORY_CONFIG if plan.out_l1 else ttnn.DRAM_MEMORY_CONFIG
        output_tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(input_tensor.shape)),
            input_tensor.dtype,
            input_tensor.layout if sharded else ttnn.TILE_LAYOUT,
            input_tensor.device(),
            out_mem_config,
        )
    program_descriptor = create_program_descriptor(plan, input_tensor, output_tensor, gamma=gamma, beta=beta, eps=eps)
    # The output is the last io tensor. In place, the input *is* the output: list it once, as the output.
    io_tensors = [] if in_place else [input_tensor]
    io_tensors.extend(t for t in (gamma, beta) if t is not None)
    io_tensors.append(output_tensor)
    return ttnn.generic_op(io_tensors, program_descriptor)
