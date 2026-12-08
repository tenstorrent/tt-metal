# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_cat: ``torch.cat(tensors, dim)`` on TILE, interleaved device tensors as one program per call, bit-exact.

Registry model (eval/op_template.py): INPUT_TAGGERS (copied verbatim from the prompt), SUPPORTED, EXCLUSIONS and
validate(). The entry point calls validate() first, drops the inputs with no elements, allocates a new output buffer
and dispatches exactly one ``ttnn.generic_op`` whose program the descriptor module builds (see op_design.md).
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_cat_program_descriptor import create_program_descriptor

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (verbatim from eval/prompts/aten_cat.txt)
# ---------------------------------------------------------------------------

TILE = 32
MAX_INPUTS = 64


def _kept(inputs):
    """The shapes of the inputs that have elements (torch skips the empty ones), and dim as an index into them."""
    shapes, dim = inputs
    kept = [tuple(s) for s in shapes if math.prod(s) > 0]
    return kept, dim % len(kept[0])


def tag_cat_dim(inputs, axes):
    """Where dim lies on the tile grid: "w" the last dim (a rank-1 input (W,) counts as (1, W)), "h" the
    second-last, "outer" a dim before them (every input is whole matrices)."""
    kept, d = _kept(inputs)
    rank = len(kept[0])
    return "w" if d == rank - 1 else "h" if d == rank - 2 else "outer"


def tag_n_inputs(inputs, axes):
    """How many inputs have elements: "one" (the output is a copy), "two", "many" (3 to 64); "over_64" is outside
    TARGET."""
    n = len(_kept(inputs)[0])
    return "one" if n == 1 else "two" if n == 2 else "many" if n <= MAX_INPUTS else "over_64"


def tag_dim_alignment(inputs, axes):
    """Along dim: "tile_aligned" when every input's size along an h or w dim is a multiple of 32 (an outer dim
    always is): whole tiles move. "non_aligned" when some input starts or ends mid-tile: rows (h) or columns (w)
    move within tiles. Reads axes["cat_dim"]."""
    kept, d = _kept(inputs)
    if axes["cat_dim"] == "outer":
        return "tile_aligned"
    return "tile_aligned" if all(s[d] % TILE == 0 for s in kept) else "non_aligned"


def tag_alignment(inputs, axes):
    """Across dim: "tile_aligned" when the output's last two dims other than dim are multiples of 32 (a rank-1
    output (W,) counts as (1, W)); "non_aligned" when the output has tile padding there. Reads axes["cat_dim"]."""
    kept, _ = _kept(inputs)
    h, w = (1,) + kept[0] if len(kept[0]) == 1 else kept[0][-2:]
    across = {"outer": (h, w), "h": (w,), "w": (h,)}[axes["cat_dim"]]
    return "tile_aligned" if all(x % TILE == 0 for x in across) else "non_aligned"


INPUT_TAGGERS = {
    "cat_dim": tag_cat_dim,
    "n_inputs": tag_n_inputs,
    "dim_alignment": tag_dim_alignment,
    "alignment": tag_alignment,
}

# ---------------------------------------------------------------------------
# 2. SUPPORTED — regime tile_runs serves whole tiles along dim (dim_alignment tile_aligned): any cat_dim (outer / h / w
#    host run mapping), 1..64 inputs (common-RT table), padding across dim zeroed in L1 (mask_padding_block), and every
#    dtype (byte sizes are CT, bits move unchanged). Regime assemble serves dim_alignment non_aligned (inputs that start
#    or end mid-tile along dim), built along h (Refinement 1: rows shifted within tiles by face-row L1 copies) and w
#    (Refinement 2: column segments shifted within tiles by NoC or RISC L1 copies). Every axis of feature_spec.TARGET
#    has an entry so out-of-rectangle cells refuse cleanly.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32],
    "layout": [ttnn.TILE_LAYOUT],
    "cat_dim": ["outer", "h", "w"],
    "n_inputs": ["two", "many", "one"],
    "dim_alignment": ["tile_aligned", "non_aligned"],
    "alignment": ["tile_aligned", "non_aligned"],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none: SUPPORTED = TARGET since Refinement 2 built regime assemble along w.
# ---------------------------------------------------------------------------

EXCLUSIONS = []

# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _has_elements(t) -> bool:
    return math.prod(tuple(t.shape)) > 0


def _check_contract(tensors, dim, memory_config):
    """The contract checks (ValueError, never NotImplementedError), in op_design.md's order. Returns the kept
    inputs and dim canonicalized against their rank."""
    # 1. a list / tuple of ttnn tensors
    if not isinstance(tensors, (list, tuple)):
        raise ValueError(f"aten_cat: tensors must be a list or tuple of ttnn.Tensor, got {type(tensors).__name__}")
    for k, t in enumerate(tensors):
        if not isinstance(t, ttnn.Tensor):
            raise ValueError(f"aten_cat: tensors[{k}] is a {type(t).__name__}, not a ttnn.Tensor")
    # 2. at least one input with elements
    kept = [t for t in tensors if _has_elements(t)]
    if not kept:
        raise ValueError("aten_cat: no input has elements")
    # 3. one dtype over every input, empty ones included
    dtypes = {t.dtype for t in tensors}
    if len(dtypes) != 1:
        raise ValueError(f"aten_cat: inputs have different dtypes {sorted(str(d) for d in dtypes)}")
    # 4. dim within [-rank, rank) of the kept inputs
    rank = len(kept[0].shape)
    if not isinstance(dim, int) or isinstance(dim, bool) or not (-rank <= dim < rank):
        raise ValueError(f"aten_cat: dim={dim!r} outside [{-rank}, {rank}) for rank {rank}")
    d = dim % rank
    # 5. one rank, equal sizes outside dim (a 1-D (0,) input is exempt)
    ref = tuple(kept[0].shape)
    for k, t in enumerate(tensors):
        shape = tuple(t.shape)
        if len(shape) == 1 and shape[0] == 0:
            continue
        if len(shape) != rank:
            raise ValueError(f"aten_cat: tensors[{k}] has rank {len(shape)}, expected {rank}")
        if any(shape[i] != ref[i] for i in range(rank) if i != d):
            raise ValueError(f"aten_cat: tensors[{k}] shape {list(shape)} differs from {list(ref)} outside dim {d}")
    # 6. interleaved inputs and output
    for k, t in enumerate(kept):
        if t.memory_config().is_sharded():
            raise ValueError(f"aten_cat: tensors[{k}] is sharded; only interleaved inputs are accepted")
    if memory_config is not None and memory_config.is_sharded():
        raise ValueError("aten_cat: a sharded output memory_config is not accepted (interleaved only)")
    return kept, d


def validate(tensors, dim, *, memory_config=None):
    """Contract (ValueError) first, then the support refusal (SUPPORTED, then EXCLUSIONS). Returns the axes dict."""
    kept, _ = _check_contract(tensors, dim, memory_config)

    layout = next((t.layout for t in tensors if t.layout != ttnn.TILE_LAYOUT), ttnn.TILE_LAYOUT)
    axes = {"dtype": kept[0].dtype, "layout": layout}
    inputs = (tuple(tuple(t.shape) for t in tensors), dim)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_cat: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_cat: unsupported combination (refinement candidate): {exc}")

    # Mechanism cap: the reader shares one TensorAccessorArgs spec across inputs, so they share a buffer type.
    buffer_types = {t.memory_config().buffer_type for t in kept}
    if len(buffer_types) != 1:
        raise UnsupportedAxisValue(f"aten_cat: inputs in different buffer types {sorted(map(str, buffer_types))}")
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_cat(tensors, dim: int, *, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor:
    """``torch.cat(tensors, dim)`` on device: one program, a new output buffer, zeros in its tile padding."""
    axes = validate(tensors, dim, memory_config=memory_config)

    kept = [t for t in tensors if _has_elements(t)]
    rank = len(kept[0].shape)
    d = dim % rank
    out_shape = list(kept[0].shape)
    out_shape[d] = sum(int(t.shape[d]) for t in kept)

    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        kept[0].dtype,
        ttnn.TILE_LAYOUT,
        kept[0].device(),
        memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG,
    )

    descriptor = create_program_descriptor(kept, d, output, axes)

    # Each distinct input buffer once (an input passed twice is read twice through the RT table), output last.
    io_tensors, seen = [], set()
    for t in kept:
        if t.buffer_address() not in seen:
            seen.add(t.buffer_address())
            io_tensors.append(t)
    return ttnn.generic_op([*io_tensors, output], descriptor)
