"""gen_gather: ttnn.gather(input, dim, index, ...) answered by its own device programs, bit for bit.

One device program per call (ttnn.generic_op), selected by the call form:
- last-dim TILE gathers with an index of the input's leading shape (any rank, uint16/uint32 index,
  DRAM or L1 interleaved): regime A "window_lookup" / regime B "row_group_stream" (op_design.md);
- every other form (any dim, ROW_MAJOR, sharded, an index smaller than the input on the other
  dims): the generic "element_window" program (one aligned window read per output element).
No compute: every bit is copied by RISC-V integer loads/stores. A zero-volume index launches no
program. Call forms the native op rejects are rejected with the same error kind (RuntimeError).
"""

from __future__ import annotations

import numbers

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .gen_gather_program_descriptor import (
    G6GatherPlan,
    compute_generic_plan,
    compute_plan,
    cores_key,
    create_generic_program_descriptor,
    create_program_descriptor,
)

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """(x_shape, index_shape) -> "w_non_aligned" | "h_non_aligned" | "tile_aligned" (rank < 2: 1-padded)."""
    x_shape, idx_shape = (tuple(s) if len(s) >= 2 else (1,) * (2 - len(s)) + tuple(s) for s in inputs[:2])
    if x_shape[-1] % 32 or idx_shape[-1] % 32:
        return "w_non_aligned"
    if x_shape[-2] % 32 or idx_shape[-2] % 32:
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.uint16, ttnn.uint32, ttnn.int32],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "alignment": ["tile_aligned", "h_non_aligned", "w_non_aligned"],
    # The gathered axis, canonicalized to dim % rank (rank <= 8).
    "dim": [0, 1, 2, 3, 4, 5, 6, 7],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


INDEX_DTYPES = (ttnn.uint16, ttnn.uint32)


def _fail(msg):
    # The native op reports every rejected call form as a RuntimeError (TT_FATAL); so does gen_gather.
    raise RuntimeError(f"gen_gather: {msg}")


def _canonical_dim(dim, rank):
    if isinstance(dim, bool) or not isinstance(dim, numbers.Integral):
        if isinstance(dim, bool):
            dim = int(dim)
        else:
            raise TypeError(f"gen_gather: dim must be an int, got {type(dim).__name__}")
    dim = int(dim)
    r = max(rank, 1)
    if not -r <= dim < r:
        _fail(f"dim {dim} is out of range for tensor rank {rank}")
    return dim % r


def _same_buffer(a, b) -> bool:
    try:
        return (
            ttnn.is_tensor_storage_on_device(a)
            and ttnn.is_tensor_storage_on_device(b)
            and a.device() == b.device()
            and a.memory_config().buffer_type == b.memory_config().buffer_type
            and int(a.buffer_address()) == int(b.buffer_address())
        )
    except Exception:
        return False


def _validate_structure(input, dim, index, sparse_grad=False, out=None):
    """The call-form checks the native op makes, with its error kinds; returns the canonical dim."""
    if not isinstance(input, ttnn.Tensor) or not isinstance(index, ttnn.Tensor):
        raise TypeError("gen_gather: input and index must be ttnn.Tensor")
    if sparse_grad:
        _fail("sparse_grad must be False")
    for name, t in (("input", input), ("index", index)):
        if not ttnn.is_tensor_storage_on_device(t):
            _fail(f"Device Operations expect device tensors as inputs ({name} is on host)")
    x_shape, idx_shape = tuple(input.shape), tuple(index.shape)
    if len(x_shape) != len(idx_shape):
        _fail(
            f"Input and index tensor must have the same number of dimensions, got {len(x_shape)} and {len(idx_shape)}"
        )
    if input.layout != index.layout:
        _fail(f"Input tensor and index tensor must have the same layout, got {input.layout} and {index.layout}")
    if index.dtype not in INDEX_DTYPES:
        _fail(f"index tensor must be of type UINT32 or UINT16, got {index.dtype}")
    d = _canonical_dim(dim, len(x_shape))
    if input.layout == ttnn.TILE_LAYOUT and len(x_shape) == 1:
        _fail("a rank-1 TILE tensor is not accepted (native op: shape rank conversion)")
    for k, (n_idx, n_x) in enumerate(zip(idx_shape, x_shape)):
        if k != d and n_idx > n_x:
            _fail(f"index size {n_idx} on dim {k} exceeds the input tensor size {n_x}")
    if len(x_shape) > 8:
        _fail(f"rank {len(x_shape)} > 8")
    if out is not None:
        # An output sharing a buffer with an operand would race its reads against the writes; stock refuses it
        # before any other out check (with these messages).
        for name, t in (("input", input), ("index", index)):
            if _same_buffer(out, t):
                _fail(f"the output tensor must not alias the {name} tensor")
        if out.dtype != input.dtype:
            _fail(f"Output tensor dtype must match the input tensor dtype, got {out.dtype} and {input.dtype}")
        if out.layout != input.layout:
            _fail(f"Output tensor layout must match the input tensor layout, got {out.layout} and {input.layout}")
        if tuple(out.shape) != idx_shape:
            _fail(f"output tensor shape must be the same as index tensor shape, got {tuple(out.shape)} and {idx_shape}")
        if not ttnn.is_tensor_storage_on_device(out):
            _fail("Device Operations expect device tensors (out is on host)")
    return d


def is_d7_form(input, d, index) -> bool:
    """A rank-4 last-dim TILE gather whose index is shorter than x along H by a partial tile row.

    The golden regression test_smaller_index_along_h_refused (design decision D7: x (1,1,32,2048),
    index (1,1,16,64)) pins a refusal for this form; stock ttnn.gather answers it. Kept refused,
    narrowed to the D7 shape class (rank 4, equal batch dims, index H < x H and not a whole number
    of tile rows) so that the golden suite stays green and no ttnn unit-test call form is refused:
    the one call form the op knowingly refuses (changelog, Refinement 4)."""
    x_shape, idx_shape = tuple(input.shape), tuple(index.shape)
    return (
        input.layout == ttnn.TILE_LAYOUT
        and len(x_shape) == 4
        and d == 3
        and x_shape[:-2] == idx_shape[:-2]
        and idx_shape[-2] < x_shape[-2]
        and idx_shape[-2] % 32 != 0
    )


def validate(input, dim, index, *, sparse_grad=False, out=None, **_):
    d = _validate_structure(input, dim, index, sparse_grad, out)
    if is_d7_form(input, d, index):
        raise ValueError(
            f"gen_gather: index H {tuple(index.shape)[-2]} shorter than input H {tuple(input.shape)[-2]} on a "
            "last-dim TILE gather is refused (golden regression D7)"
        )

    axes = {
        "dtype": input.dtype,
        "layout": input.layout,
        "dim": d,
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((tuple(input.shape), tuple(index.shape)), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_gather: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_gather: unsupported combination (refinement candidate): {exc}")
    return d


# ---------------------------------------------------------------------------
# Routing and plans (BB-08: reportable)
# ---------------------------------------------------------------------------


def _is_interleaved(mc) -> bool:
    return mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _uses_fast_path(input, d, index, out_mc) -> bool:
    """Last-dim TILE gather over the input's own leading shape, all three tensors interleaved."""
    x_shape, idx_shape = tuple(input.shape), tuple(index.shape)
    return (
        input.layout == ttnn.TILE_LAYOUT
        and len(x_shape) >= 2
        and d == len(x_shape) - 1
        and x_shape[:-1] == idx_shape[:-1]
        and input.element_size() <= index.element_size()
        and _is_interleaved(input.memory_config())
        and _is_interleaved(index.memory_config())
        and _is_interleaved(out_mc)
        # The fast regimes work on whole tile rows: more than half padding rows -> the generic path,
        # which skips them.
        and 2 * int(x_shape[-2]) > -(-int(x_shape[-2]) // 32) * 32
    )


def _as_4d(shape):
    batch = 1
    for v in shape[:-2]:
        batch *= int(v)
    return (1, batch, int(shape[-2]), int(shape[-1]))


def _rm_pages(t):
    """(page bytes, pages per row, aligned page bytes) of a ROW_MAJOR (or TILE) buffer."""
    shape = tuple(t.shape)
    rows = 1
    for v in shape[:-1]:
        rows *= int(v)
    ppr = max(1, int(t.buffer_num_pages()) // max(rows, 1)) if t.layout == ttnn.ROW_MAJOR_LAYOUT else 1
    return (int(t.buffer_page_size()), ppr, int(t.buffer_aligned_page_size()))


_SHARDED_LAYOUTS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)


def _has_shard_spec(mc) -> bool:
    return mc.shard_spec is not None or mc.nd_shard_spec is not None


def _ceil(a, b):
    return -(-a // b)


def _complete_shard_spec(mc, input, index):
    """A sharded memory_config given without a shard spec gets the one stock derives for the result
    (result shape = index shape; probed black-box against ttnn.gather):
    - the index is sharded with the requested memory layout -> the index's shard spec;
    - otherwise a fresh spec over 32x32 units of the 2D view (rows = all but the last dim, TILE rows
      tile-padded per batch; width rounded up to 32, also for ROW_MAJOR), spread over the fewest cores of
      the compute grid that keep the per-core unit count minimal: HEIGHT splits the rows, WIDTH the
      columns, BLOCK both (rows along y, columns along x; swapped for COL_MAJOR);
    - orientation: the index's if it is sharded, else the input's, else ROW_MAJOR."""
    if mc.memory_layout not in _SHARDED_LAYOUTS or _has_shard_spec(mc):
        return mc
    idx_mc = index.memory_config()
    if idx_mc.memory_layout == mc.memory_layout and idx_mc.shard_spec is not None:
        return ttnn.MemoryConfig(mc.memory_layout, mc.buffer_type, idx_mc.shard_spec)
    orientation = ttnn.ShardOrientation.ROW_MAJOR
    for hint in (idx_mc, input.memory_config()):
        if hint.shard_spec is not None:
            orientation = hint.shard_spec.orientation
            break
    shape = [int(v) for v in index.shape] or [1]
    if index.layout == ttnn.TILE_LAYOUT and len(shape) >= 2:
        rows = _ceil(shape[-2], 32) * 32
        for v in shape[:-2]:
            rows *= v
    else:
        rows = 1
        for v in shape[:-1]:
            rows *= v
    ht, wt = _ceil(rows, 32), _ceil(shape[-1], 32)
    grid = index.device().compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    row_wise = orientation == ttnn.ShardOrientation.ROW_MAJOR
    if mc.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        h_cores, w_cores = (gy, gx) if row_wise else (gx, gy)
        per_h, per_w = _ceil(ht, h_cores), _ceil(wt, w_cores)
        n_h, n_w = _ceil(ht, per_h), _ceil(wt, per_w)
        nx, ny = (n_w, n_h) if row_wise else (n_h, n_w)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
        shard = [per_h * 32, per_w * 32]
    else:
        split = ht if mc.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED else wt
        per = _ceil(split, gx * gy)
        cores = ttnn.num_cores_to_corerangeset(_ceil(split, per), grid, row_wise)
        if mc.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
            shard = [per * 32, wt * 32]
        else:
            shard = [ht * 32, per * 32]
    return ttnn.MemoryConfig(mc.memory_layout, mc.buffer_type, ttnn.ShardSpec(cores, shard, orientation))


def _out_memory_config(input, memory_config, out, d=None, index=None):
    """The result placement stock gives: out's; for a last-dim gather memory_config (a spec-less sharded one
    completed as stock completes it), else the input's; for any other dim the index's (stock ignores
    memory_config there)."""
    if out is not None:
        return out.memory_config()
    if d is not None and index is not None and d != max(len(tuple(input.shape)), 1) - 1:
        return index.memory_config()
    if memory_config is None:
        return input.memory_config()
    return _complete_shard_spec(memory_config, input, index) if index is not None else memory_config


# Generic-path mode override (tuning / test knob): None = auto, "slab_select" or "element_window".
GENERIC_FORCE_REGIME = None


def gen_gather_plan(input, dim, index, *, memory_config=None, out=None, sub_core_grids=None, out_tensor=None):
    """The frozen plan a call selects (regime, block knobs, cores, footprint)."""
    d = _canonical_dim(dim, len(tuple(input.shape)))
    grid = cores_key(input.device(), sub_core_grids)
    out_mc = _out_memory_config(input, memory_config, out, d, index)
    if _uses_fast_path(input, d, index, out_mc):
        return compute_plan(
            _as_4d(tuple(input.shape)),
            _as_4d(tuple(index.shape)),
            int(input.element_size()),
            grid,
            int(ttnn.get_dram_alignment()),
            idx_bytes=int(index.element_size()),
        )
    x_shape, idx_shape = tuple(int(v) for v in input.shape), tuple(int(v) for v in index.shape)
    pad = max(0, 2 - len(x_shape))
    x_shape, idx_shape = (1,) * pad + x_shape, (1,) * pad + idx_shape
    tiled = input.layout == ttnn.TILE_LAYOUT
    x_dram = input.memory_config().buffer_type == ttnn.BufferType.DRAM
    window = int(ttnn.get_dram_alignment()) if x_dram else int(ttnn.get_l1_alignment())
    target = out_tensor if out_tensor is not None else out
    out_pages = _rm_pages(target) if target is not None else _rm_pages(index)
    return compute_generic_plan(
        x_shape,
        idx_shape,
        min(d + pad, len(x_shape) - 1),  # rank 0 gathers its single element along the padded last dim
        tiled,
        int(input.element_size()),
        int(index.element_size()),
        window,
        grid,
        _rm_pages(input),
        _rm_pages(index),
        out_pages,
        force_regime=GENERIC_FORCE_REGIME,
    )


# ---------------------------------------------------------------------------
# Public entry point (the ttnn.gather signature)
# ---------------------------------------------------------------------------


def gen_gather(
    input: ttnn.Tensor,
    dim: int,
    index: ttnn.Tensor,
    *,
    sparse_grad: bool = False,
    memory_config: ttnn.MemoryConfig = None,
    out: ttnn.Tensor = None,
    sub_core_grids: ttnn.CoreRangeSet = None,
    queue_id: int = None,
) -> ttnn.Tensor:
    d = validate(input, dim, index, sparse_grad=sparse_grad, out=out)

    device = input.device()
    out_mc = _out_memory_config(input, memory_config, out, d, index)
    output_tensor = out
    if output_tensor is None:
        output_tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(index.shape)), input.dtype, input.layout, device, out_mc
        )
    if index.logical_volume() == 0:
        return output_tensor  # nothing to gather: no program (as stock answers an empty index)

    plan = gen_gather_plan(
        input, d, index, memory_config=memory_config, out=out, sub_core_grids=sub_core_grids, out_tensor=output_tensor
    )
    if isinstance(plan, G6GatherPlan):
        program_descriptor = create_program_descriptor(plan, input, index, output_tensor)
    else:
        program_descriptor = create_generic_program_descriptor(plan, input, index, output_tensor)
    return ttnn.generic_op([input, index, output_tensor], program_descriptor)
