# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_scatter: PyTorch's index-driven in-place writes (index_copy_ / scatter_ and their reduce forms) on device.

One native program per call writes into x's own DRAM buffer and the entry point returns the x object itself. An empty
index dispatches nothing. See op_design.md for the blocking model and the variant / regime table.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() below. INVALID lives in
eval/golden_tests/aten_scatter/feature_spec.py, never here.
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import aten_scatter_program_descriptor as _program


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (verbatim from the prompt: feature_spec.py's expected tags come from this code)
# ---------------------------------------------------------------------------

TILE = 32


def _dim(inputs):
    """The indexed dim of x in [0, rank): a negative dim counts from the end."""
    mode, x_shape, dim, index_shape, src_shape = inputs
    return dim + len(x_shape) if dim < 0 else dim


def region_shape(inputs):
    """The shape of the src elements a call reads: index_copy: x's shape with len(index) at dim; scatter: the
    index's shape."""
    mode, x_shape, dim, index_shape, src_shape = inputs
    if mode == "index_copy":
        d = _dim(inputs)
        return tuple(x_shape[:d]) + (index_shape[0],) + tuple(x_shape[d + 1 :])
    return tuple(index_shape)


def tag_mode(inputs, axes):
    """The mode argument: "index_copy" | "scatter"."""
    return inputs[0]


def tag_src_kind(inputs, axes):
    """ "value" when src is a Python number (src_shape None), else "tensor"."""
    return "value" if inputs[4] is None else "tensor"


def tag_dim_kind(inputs, axes):
    """rows: x's second-to-last dim; cols: x's last dim (a 1-D x's only dim); outer: a dim before the last two."""
    rank = len(inputs[1])
    d = _dim(inputs)
    return "cols" if d == rank - 1 else "rows" if d == rank - 2 else "outer"


def tag_alignment(inputs, axes):
    """tile_aligned: x's last dim and the written region's last dim are multiples of 32 and, for an index_copy
    along an outer dim (whole tiles move), x's second-to-last dim too; else non_aligned."""
    x_shape = inputs[1]
    ok = x_shape[-1] % TILE == 0 and region_shape(inputs)[-1] % TILE == 0
    if axes["mode"] == "index_copy" and axes["dim_kind"] == "outer":
        ok = ok and x_shape[-2] % TILE == 0
    return "tile_aligned" if ok else "non_aligned"


INPUT_TAGGERS = {"mode": tag_mode, "src_kind": tag_src_kind, "dim_kind": tag_dim_kind, "alignment": tag_alignment}


# ---------------------------------------------------------------------------
# 2. SUPPORTED (Phase 0: torch-tt's KV-cache write, index_copy_ along rows, bfloat16; R1: along cols and outer dims;
#    R2: scatter, a number src; R4: the reductions, include_self either way; R5: partial tiles (non_aligned) on every
#    variant; R7: the 4-byte dtypes float32 and int32 on every variant)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32],
    "layout": [ttnn.TILE_LAYOUT],
    "mode": ["index_copy", "scatter"],
    "src_kind": ["tensor", "value"],
    "dim_kind": ["rows", "cols", "outer"],
    "alignment": ["tile_aligned", "non_aligned"],
    "reduce": [None, "sum", "prod", "mean", "amax", "amin"],
    "include_self": [True, False],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_MODES = ("index_copy", "scatter")
_REDUCES = (None, "sum", "prod", "mean", "amax", "amin")
_X_DTYPES = (ttnn.bfloat16, ttnn.float32, ttnn.int32)
_MAX_RANK = 8
# Largest finite magnitude a number src may have for a float x (torch raises beyond it).
_FLOAT_LIMITS = {ttnn.bfloat16: 3.3895313892515355e38, ttnn.float32: 3.4028234663852886e38}
_INT32_RANGE = (-(2**31), 2**31)


def _fail(what):
    raise ValueError(f"aten_scatter: {what}")


def _is_number(v):
    return isinstance(v, (bool, int, float))


def _on_device(t):
    return ttnn.is_tensor_storage_on_device(t)


def _volume(t):
    return math.prod(tuple(t.shape))


def _canonical_dim(dim, rank):
    return dim + rank if dim < 0 else dim


def _check_number(x_dtype, v):
    """Contract check 7: a number x's dtype cannot hold (torch raises)."""
    if x_dtype == ttnn.int32:
        if isinstance(v, bool):
            return
        if isinstance(v, float):
            if math.isnan(v) or math.isinf(v):
                _fail(f"{v} cannot be held by an int32 x")
            v = int(v)  # torch truncates a float toward zero for an int32 x
        lo, hi = _INT32_RANGE
        if not lo <= v < hi:
            _fail(f"{v} is outside int32's range [-2^31, 2^31)")
        return
    try:
        f = float(v)
    except OverflowError:
        _fail(f"{v} is too large for {x_dtype}")
    if math.isfinite(f) and abs(f) > _FLOAT_LIMITS[x_dtype]:
        _fail(f"{v} is beyond {x_dtype}'s largest finite value")


def _check_contract(x, dim, index, src, mode, reduce, include_self, memory_config):
    """The ValueError contract checks, in op_design.md's order (never NotImplementedError)."""
    # 1-3: arguments
    if not (isinstance(mode, str) and mode in _MODES):
        _fail(f"mode must be one of {_MODES}, got {mode!r}")
    if not (reduce is None or (isinstance(reduce, str) and reduce in _REDUCES)):
        _fail(f"reduce must be one of {_REDUCES}, got {reduce!r}")
    if type(include_self) is not bool:
        _fail(f"include_self must be a bool, got {type(include_self).__name__}")
    # 4: x
    if not isinstance(x, ttnn.Tensor):
        _fail(f"x must be a ttnn.Tensor, got {type(x).__name__}")
    if not _on_device(x):
        _fail("x must be on device")
    if x.dtype not in _X_DTYPES:
        _fail(f"x's dtype must be one of {_X_DTYPES}, got {x.dtype}")
    # 5: index
    if not isinstance(index, ttnn.Tensor):
        _fail(f"index must be a ttnn.Tensor, got {type(index).__name__}")
    if not _on_device(index):
        _fail("index must be on device")
    if index.dtype != ttnn.int32:
        _fail(f"index must be int32, got {index.dtype}")
    # 6: src kind
    src_is_tensor = isinstance(src, ttnn.Tensor)
    if not src_is_tensor and not _is_number(src):
        _fail(f"src must be a ttnn.Tensor or a Python bool / int / float, got {type(src).__name__}")
    if src_is_tensor:
        if src.dtype != x.dtype:
            _fail(f"src's dtype {src.dtype} must be x's {x.dtype}")
        if not _on_device(src):
            _fail("src must be on device")
    # 7: number range
    if not src_is_tensor:
        _check_number(x.dtype, src)
    # 8: x rank / sizes
    x_shape = tuple(x.shape)
    rank = len(x_shape)
    if rank == 0 or rank > _MAX_RANK:
        _fail(f"x's rank must be in [1, {_MAX_RANK}], got {rank}")
    if any(s == 0 for s in x_shape):
        _fail(f"x has a dim of size 0: {x_shape}")
    # 9: dim
    if type(dim) is bool or not isinstance(dim, int):
        _fail(f"dim must be an int, got {type(dim).__name__}")
    if not -rank <= dim < rank:
        _fail(f"dim {dim} is outside [-{rank}, {rank})")
    d = _canonical_dim(dim, rank)
    index_shape = tuple(index.shape)
    # 10 / 11: shapes per mode
    if mode == "index_copy":
        if len(index_shape) != 1:
            _fail(f"index_copy needs a 1-D index, got shape {index_shape}")
        if src_is_tensor:
            expected = x_shape[:d] + (index_shape[0],) + x_shape[d + 1 :]
            if tuple(src.shape) != expected:
                _fail(f"index_copy's src must have shape {expected}, got {tuple(src.shape)}")
    else:
        if len(index_shape) != rank:
            _fail(f"scatter needs an index of x's rank {rank}, got shape {index_shape}")
        if any(index_shape[k] > x_shape[k] for k in range(rank) if k != d):
            _fail(f"scatter's index {index_shape} is larger than x {x_shape} along a dim other than {d}")
        if src_is_tensor:
            src_shape = tuple(src.shape)
            if len(src_shape) != rank:
                _fail(f"scatter needs a src of x's rank {rank}, got shape {src_shape}")
            if any(src_shape[k] < index_shape[k] for k in range(rank)):
                _fail(f"scatter's src {src_shape} is smaller than the index {index_shape}")
    # 12: aliasing (only tensors that hold an allocated buffer)
    x_addr = x.buffer_address()
    if _volume(index) > 0 and index.buffer_address() == x_addr:
        _fail("the index is x's own buffer")
    if src_is_tensor and _volume(src) > 0 and src.buffer_address() == x_addr:
        _fail("src is x's own buffer (overlapping memory)")
    # 13: placement
    for name, t in (("x", x), ("index", index), ("src", src if src_is_tensor else None)):
        if t is not None and t.memory_config().is_sharded():
            _fail(f"{name} must be interleaved, not sharded")
    if memory_config is not None and memory_config != x.memory_config():
        _fail("memory_config must be None or x's own: the op writes x where it is")


def _tag(x, dim, index, src, mode, reduce, include_self):
    """The registry axes of a call, built the way the golden harness builds them."""
    src_is_tensor = isinstance(src, ttnn.Tensor)
    layouts = [x.layout, index.layout] + ([src.layout] if src_is_tensor else [])
    layout = next((lay for lay in layouts if lay != ttnn.TILE_LAYOUT), ttnn.TILE_LAYOUT)
    axes = {
        "dtype": x.dtype,
        "layout": layout,
        "reduce": reduce,
        "include_self": include_self if reduce is not None else True,
    }
    inputs = (mode, tuple(x.shape), int(dim), tuple(index.shape), tuple(src.shape) if src_is_tensor else None)
    for axis, tagger in INPUT_TAGGERS.items():
        axes[axis] = tagger(inputs, axes)
    return axes


def validate(x, dim, index, src, *, mode, reduce=None, include_self=True, memory_config=None):
    """Contract checks (ValueError), then the SUPPORTED / EXCLUSIONS support refusal."""
    _check_contract(x, dim, index, src, mode, reduce, include_self, memory_config)
    axes = _tag(x, dim, index, src, mode, reduce, include_self)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_scatter: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_scatter(
    x: ttnn.Tensor,
    dim: int,
    index: ttnn.Tensor,
    src,
    *,
    mode: str,
    reduce: str = None,
    include_self: bool = True,
    memory_config: ttnn.MemoryConfig = None,
) -> ttnn.Tensor:
    """Write src into x in place at the positions the index names along dim; return x itself."""
    validate(x, dim, index, src, mode=mode, reduce=reduce, include_self=include_self, memory_config=memory_config)
    if _volume(index) == 0:  # an empty index is a no-op: nothing is built or dispatched
        return x
    d = _canonical_dim(dim, len(x.shape))
    descriptor = _program.create_program_descriptor(x, d, index, src, mode, reduce, include_self)
    # x last: generic_op treats it as the output, so the program writes x's own buffer and nothing is allocated. A
    # number src is no tensor: its converted bits ride in the descriptor's runtime args.
    io_tensors = [index, src, x] if isinstance(src, ttnn.Tensor) else [index, x]
    ttnn.generic_op(io_tensors, descriptor)
    return x
