# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_softmax — PyTorch's softmax family (`_softmax`, `_safe_softmax`, `_log_softmax`) as ONE native TTNN program.

Registry model (see eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate(), then the public entry
point. INVALID lives in eval/golden_tests/aten_softmax/feature_spec.py, not here.

Every call dispatches exactly one `ttnn.generic_op` program with this op's own reader / compute / writer kernels;
the regime (one program variant per kernel path) is chosen from the cell's tags by `_select_regime`.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (verbatim from the prompt: feature_spec.py's expected tags come from this code)
# ---------------------------------------------------------------------------

TILE = 32
LONG_ROW_TILES = 128


def _canonical_dim(shape, dim):
    """dim as an index into shape, torch's rule: -rank <= dim < rank."""
    rank = len(shape)
    if not -rank <= dim < rank:
        raise ValueError(f"aten_softmax: dim {dim} out of range for a rank-{rank} x")
    return dim % rank


def tag_dim_kind(inputs, axes):
    """last | second_last | outer: where a row lies in x's tiles."""
    shape, dim = inputs
    d = _canonical_dim(shape, dim)
    if d == len(shape) - 1:
        return "last"
    if d == len(shape) - 2:
        return "second_last"
    return "outer"


def tag_alignment(inputs, axes):
    """tile_aligned when x's last two dims are multiples of 32 (rank 1: (W,) counts as (1, W))."""
    shape, _ = inputs
    h = shape[-2] if len(shape) > 1 else 1
    return "tile_aligned" if shape[-1] % TILE == 0 and h % TILE == 0 else "non_aligned"


def tag_row_length(inputs, axes):
    """short | long: long when a row spans more than LONG_ROW_TILES tiles. Reads axes["dim_kind"]."""
    shape, dim = inputs
    n = shape[_canonical_dim(shape, dim)]
    tiles = n if axes["dim_kind"] == "outer" else -(-n // TILE)
    return "long" if tiles > LONG_ROW_TILES else "short"


INPUT_TAGGERS = {"dim_kind": tag_dim_kind, "alignment": tag_alignment, "row_length": tag_row_length}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — Phase 0 + R1: every mode, float32 and bfloat16, over the last dim, tile-aligned, short rows (regime
#    last_resident). R2: long rows (regimes last_split_row / last_streaming). R4: the other dims — second_last
#    (second_last_resident / second_last_streaming) and outer (outer_resident / outer_streaming), short and long. R5:
#    non_aligned in every regime (the reader masks the padding along dim with -inf, the writer zeroes the output
#    padding; compute unchanged). One entry per axis of feature_spec.TARGET, so every out-of-rectangle cell is refused
#    cleanly.
# ---------------------------------------------------------------------------

MODES = ("softmax", "safe_softmax", "log_softmax")  # the contract's valid modes (ValueError outside)

SUPPORTED = {
    "mode": ["softmax", "safe_softmax", "log_softmax"],
    "dtype": [ttnn.float32, ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
    "half_to_float": [False],
    "dim_kind": ["last", "second_last", "outer"],
    "alignment": ["tile_aligned", "non_aligned"],
    "row_length": ["short", "long"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none: every cell of the SUPPORTED rectangle runs on a built regime.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _check_contract(x, dim, mode, half_to_float, memory_config):
    """Contract errors (ValueError, never NotImplementedError): raised before any support check."""
    if mode not in MODES:
        raise ValueError(f"aten_softmax: mode must be one of {MODES}, got {mode!r}")
    if half_to_float:
        raise ValueError("aten_softmax: half_to_float=True needs a float16 input (CUDA only in torch); not valid here")
    shape = tuple(x.shape)
    if len(shape) == 0:
        raise ValueError("aten_softmax: x must have rank >= 1 (pass a 0-dim tensor as shape (1,))")
    _canonical_dim(shape, dim)  # raises ValueError when dim is out of range
    if x.memory_config().is_sharded():
        raise ValueError("aten_softmax: a sharded x is not valid (interleaved DRAM or L1 only)")
    if memory_config is not None and memory_config.is_sharded():
        raise ValueError("aten_softmax: a sharded output memory_config is not valid (interleaved DRAM or L1 only)")


def _tag(x, dim, mode, half_to_float):
    axes = {
        "mode": mode,
        "dtype": x.dtype,
        "layout": x.layout,
        "half_to_float": half_to_float,
    }
    inputs = (tuple(x.shape), dim)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    return axes


def validate(x, dim, *, mode="softmax", half_to_float=False, memory_config=None):
    """Contract (ValueError), then SUPPORTED per axis (UnsupportedAxisValue), then EXCLUSIONS (ExcludedCell).

    Returns the tagged axes dict (the entry point selects the regime from it)."""
    _check_contract(x, dim, mode, half_to_float, memory_config)
    axes = _tag(x, dim, mode, half_to_float)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_softmax: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_softmax: unsupported combination (refinement candidate): {exc}")

    return axes


# ---------------------------------------------------------------------------
# Regime selection — the only place a kernel path is chosen.
# ---------------------------------------------------------------------------


SHORT_ROW_REGIMES = ("last_resident", "last_split_row")
LONG_ROW_REGIMES = ("last_split_row", "last_streaming")


def _select_regime(axes, shape, num_cores, override=None):
    """The kernel path for a validated cell. dim_kind last: a short row stays resident on one core (last_resident)
    unless the tile rows leave the grid under-filled, when each row is split over a G-core group (last_split_row, R6:
    the occupancy successor, picked where it measurably wins — last_dim_regime); long rows are split over a G-core
    group, resident per segment when a segment fits (last_split_row), streamed otherwise (last_streaming). dim_kind
    second_last / outer (R4): `<kind>_resident` for short rows, `<kind>_streaming` for long ones. `override` (tests
    only) pins a regime; it must be legal for the cell (a streamed regime is legal for any row length, a resident one
    only for a short row)."""
    if axes["dim_kind"] == "last":
        if override is not None:
            legal = SHORT_ROW_REGIMES if axes["row_length"] == "short" else LONG_ROW_REGIMES
            assert override in legal, override
            return override
        from .aten_softmax_program_descriptor import last_dim_regime

        # Phase 0 / R1 (last_resident), R2 (long rows), R6 (short-row split; its break-even depends on x's tile size)
        x_tile_bytes = ttnn.tile_size(axes["dtype"]) if axes["row_length"] == "short" else None
        return last_dim_regime(shape, num_cores, x_tile_bytes)
    if axes["dim_kind"] in ("second_last", "outer"):  # R4
        natural = f"{axes['dim_kind']}_{'resident' if axes['row_length'] == 'short' else 'streaming'}"
        if override is not None:
            assert override in (natural, f"{axes['dim_kind']}_streaming"), override
            return override
        return natural
    raise AssertionError("unreachable: validate() refused this cell")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_softmax(
    x: ttnn.Tensor,
    dim: int,
    *,
    mode: str = "softmax",
    half_to_float: bool = False,
    memory_config: ttnn.MemoryConfig = None,
) -> ttnn.Tensor:
    """torch's `_softmax(x, dim, False)` / `_safe_softmax(x, dim)` / `_log_softmax(x, dim, False)` on device.

    Returns a new tensor with x's shape and dtype, TILE layout, at `memory_config` (DRAM interleaved by default).
    """
    return _aten_softmax(x, dim, mode=mode, half_to_float=half_to_float, memory_config=memory_config)


def _aten_softmax(
    x,
    dim,
    *,
    mode="softmax",
    half_to_float=False,
    memory_config=None,
    regime=None,
    group_size=None,
    chunk_tiles=None,
    block_lines=None,
    rows_per_group=None,
    block_tile_rows=None,
    x_depth=None,
):
    """The entry point's body. `regime` / `group_size` / `rows_per_group` / `chunk_tiles` / `block_lines` /
    `block_tile_rows` / `x_depth` are private knob overrides (tests pin a regime or force a geometry with them):
    group_size and rows_per_group for the last_split_row groups (rows_per_group > 1: R6's ragged split), chunk_tiles for
    any streamed regime, block_lines for the column family's block, block_tile_rows and x_depth (R7: the input depth in
    blocks) for last_resident's. None derives each as the public call does."""
    axes = validate(x, dim, mode=mode, half_to_float=half_to_float, memory_config=memory_config)
    device = x.device()
    grid_size = device.compute_with_storage_grid_size()
    regime = _select_regime(axes, tuple(x.shape), grid_size.x * grid_size.y, override=regime)

    # Imported here (not at module top): the descriptor module reads TILE / LONG_ROW_TILES from this module, so
    # each constant keeps a single definition.
    from .aten_softmax_program_descriptor import create_program_descriptor

    output_memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    # allocate_tensor_on_device takes positional args only. A new buffer every call.
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)),
        x.dtype,
        ttnn.TILE_LAYOUT,
        device,
        output_memory_config,
    )

    program_descriptor = create_program_descriptor(
        x,
        out,
        dim=dim,
        mode=mode,
        regime=regime,
        grid_size=grid_size,
        group_size=group_size,
        chunk_tiles=chunk_tiles,
        block_lines=block_lines,
        rows_per_group=rows_per_group,
        block_tile_rows=block_tile_rows,
        x_depth=x_depth,
    )
    # Exactly one native dispatch. The output tensor must be last.
    return ttnn.generic_op([x, out], program_descriptor)
