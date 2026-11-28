# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""g1_matmul: out = activation(op_a(A) @ op_b(B)) as ONE fused device program (one ttnn.generic_op dispatch).

The stock `ttnn.matmul` replacement (op_design.md). Registry model (eval/op_template.py): INPUT_TAGGERS,
SUPPORTED, EXCLUSIONS and validate() are declared inline; the public entry point runs the contract checks
(ValueError), then validate() (NotImplementedError subclasses), then the regime layout gates, then builds and
dispatches the program descriptor.

Regimes (op_design.md, Blocking Model): placement interleaved -> the R1 family (R1 / R1a / R1b / R1d / R1e);
height_sharded -> R2 / R2a; block_sharded -> R3 / R3a; dram_sharded -> R4; width_sharded -> R4w (A's K-shard
rounds broadcast to the output's width-shard cores, B interleaved). The op picks the split, blocking and
data movement itself; program_config and core_grid are accepted and never read.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g1_matmul_program_descriptor import (
    TILE,
    BlockShardedLayoutError,
    DramShardedLayoutError,
    block_sharded_output_memory_config,
    block_sharded_topology,
    create_program_descriptor,
    dram_sharded_output_memory_config,
    dram_sharded_topology,
    height_sharded_output_memory_config,
    height_sharded_topology,
    interleaved_a_output_memory_config,
    shard_rows,
    width_sharded_output_memory_config,
    width_sharded_topology,
)

_ML = ttnn.TensorMemoryLayout


# ---------------------------------------------------------------------------
# Default compute config (single factory; the golden axis tagger reads it too)
# ---------------------------------------------------------------------------


def default_compute_kernel_config() -> ttnn.ComputeConfigDescriptor:
    """HiFi4, fp32_dest_acc_en=True, math_approx_mode=False."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS  (inputs = (A_logical_shape, B_logical_shape), i.e. after the transposes)
# ---------------------------------------------------------------------------


def _all_ones(dims):
    return all(d == 1 for d in dims)


def tag_alignment(inputs, axes):
    """'tile_aligned' when K, N, M are all multiples of 32; else the first non-aligned in K, N, M."""
    a_shape, b_shape = inputs[0], inputs[1]
    k, n, m = a_shape[-1], b_shape[-1], a_shape[-2]
    if k % TILE:
        return "k_non_aligned"
    if n % TILE:
        return "n_non_aligned"
    if m % TILE:
        return "m_non_aligned"
    return "tile_aligned"


def tag_weight_batch(inputs, axes):
    """The batch-rule table: 'single' when B's leading dims are all 1 (or B is 2-D); else 'batched_shared_a'
    when A's leading dims are all 1; else 'batched'."""
    a_shape, b_shape = list(inputs[0]), list(inputs[1])
    if _all_ones(b_shape[:-2]):
        return "single"
    if _all_ones(a_shape[:-2]):
        return "batched_shared_a"
    return "batched"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
    "weight_batch": tag_weight_batch,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED  (every axis of feature_spec TARGET)
# ---------------------------------------------------------------------------

SUPPORTED = {
    # Every CB page format derives from its tensor (A, B, output) or from the DEST width (partials: Float32
    # with fp32 DEST, Float16_b with 16-bit DEST); matmul_block owns the unpack / pack data-format reconfig.
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32],
    # float32 B (Refinement 5): cb_weight_tiles' page format and 4 KB tile come from B (the solve prices them);
    # the helper's reconfig handles the A / B format mix; mask_k_tail has the fp32 element variant (GM_B_FMT 1).
    "weight_dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "fp32_dest_acc_en": [True, False],
    # interleaved -> R1 family; height_sharded -> R2 / R2a; block_sharded -> R3 / R3a; dram_sharded -> R4;
    # width_sharded -> R4w (Refinement 1: R4's A rounds to an N split over the output's width-shard cores).
    "placement": ["interleaved", "height_sharded", "block_sharded", "width_sharded", "dram_sharded"],
    # Refinement 4 (interleaved placement; the sharded EXCLUSIONS stay): transposed page maps in the reader
    # (kernels/g1_matmul_operand.hpp); transpose_b -> matmul_block<transpose=true>, transpose_a -> the compute's
    # transpose_a_kblock phase into cb_act_transposed.
    "transpose_a": [False, True],
    "transpose_b": [False, True],
    # Refinement 5, every placement and walk: applied only at the final pack of the full K-sum (relu: PACK_RELU via
    # LastBlockTarget::OutWithRelu; silu / gelu: packer-thread SFPU, gelu accurate), packed in the output dtype.
    "activation": ["none", "relu", "silu", "gelu"],
    # The output CB's page format is the requested dtype; the packer converts from DEST.
    "output_dtype": ["none", ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32],
    # follows_a: the regime's own sink (in place where the computing core owns the requested shard). interleaved
    # (sharded A) / sharded (interleaved A), and any explicit spec that differs from the regime's own: the routed
    # sink, cb_output_tiles + the writer through the output's TensorAccessor (Refinement 2).
    "output_placement": ["follows_a", "interleaved", "sharded"],
    # m_non_aligned: M is tiled with ceil per image, every image tile-padded on its own; padded A rows only
    # feed padded output rows. n_non_aligned: likewise, padded B columns only feed padded output columns.
    # k_non_aligned (Refinement 4, every placement): every B landing zeroes the padded K lanes of its last K row
    # (mask_k_tail), so no K padding reaches the output whatever the (finite) tile padding holds.
    "alignment": ["tile_aligned", "k_non_aligned", "n_non_aligned", "m_non_aligned"],
    # batched_shared_a (Refinement 4, interleaved only per EXCLUSIONS): A's batch stride 0, the output takes B's
    # leading dims.
    "weight_batch": ["single", "batched", "batched_shared_a"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

_SHARDED_A = ("height_sharded", "block_sharded", "width_sharded")

EXCLUSIONS = [
    # Precision convention (task rule): fp32 activations need the fp32 DEST accumulator. Permanent.
    {"dtype": ttnn.float32, "fp32_dest_acc_en": False},
    # A batched B in dram_sharded placement: no model or stock test (task rule allows it). Permanent.
    {"placement": "dram_sharded", "weight_batch": "batched"},
    {"placement": "dram_sharded", "weight_batch": "batched_shared_a"},
    # Transposes on a sharded A / a DRAM-sharded B: no model or stock test (task rule allows them). Permanent.
    *[{"transpose_a": True, "placement": p} for p in (*_SHARDED_A, "dram_sharded")],
    *[{"transpose_b": True, "placement": p} for p in (*_SHARDED_A, "dram_sharded")],
    # Shared A with a sharded A: stock supports it only with every operand interleaved (task rule). Permanent.
    *[{"weight_batch": "batched_shared_a", "placement": p} for p in _SHARDED_A],
]


# ---------------------------------------------------------------------------
# Axis classification (mirrors eval/golden_tests/g1_matmul/axes.py)
# ---------------------------------------------------------------------------


def _classify_placement(a, b):
    """dram_sharded when B is DRAM width-sharded and A L1 width-sharded; otherwise A's memory layout with B
    interleaved (a sharded A in L1); anything else 'other'."""
    a_mc, b_mc = a.memory_config(), b.memory_config()
    if b_mc.buffer_type == ttnn.BufferType.DRAM and b_mc.memory_layout == _ML.WIDTH_SHARDED:
        ok = a_mc.buffer_type == ttnn.BufferType.L1 and a_mc.memory_layout == _ML.WIDTH_SHARDED
        return "dram_sharded" if ok else "other"
    if b_mc.memory_layout != _ML.INTERLEAVED:
        return "other"
    if a_mc.memory_layout != _ML.INTERLEAVED and a_mc.buffer_type != ttnn.BufferType.L1:
        return "other"
    return {
        _ML.INTERLEAVED: "interleaved",
        _ML.HEIGHT_SHARDED: "height_sharded",
        _ML.BLOCK_SHARDED: "block_sharded",
        _ML.WIDTH_SHARDED: "width_sharded",
    }.get(a_mc.memory_layout, "other")


def _classify_output_placement(a, memory_config):
    a_layout = a.memory_config().memory_layout
    out_layout = (memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG).memory_layout
    a_sharded, out_sharded = a_layout != _ML.INTERLEAVED, out_layout != _ML.INTERLEAVED
    if a_sharded == out_sharded:
        return "follows_a" if a_layout == out_layout or not a_sharded else "other"
    return "sharded" if out_sharded else "interleaved"


def _logical_shape(t, transposed):
    s = list(t.shape)
    return s[:-2] + [s[-1], s[-2]] if transposed and len(s) >= 2 else s


def _resolve_compute_config(compute_kernel_config):
    return compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(
    input_tensor_a,
    input_tensor_b,
    *,
    transpose_a=False,
    transpose_b=False,
    memory_config=None,
    dtype=None,
    activation=None,
    compute_kernel_config=None,
):
    """Runtime support gate: build the registry cell (mirrors axes.py::classify_call), then SUPPORTED per
    axis, then EXCLUSIONS (both NotImplementedError). Returns the axes dict."""
    cfg = _resolve_compute_config(compute_kernel_config)
    axes = {
        "dtype": input_tensor_a.dtype,
        "weight_dtype": input_tensor_b.dtype,
        "layout": input_tensor_a.layout,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
        "placement": _classify_placement(input_tensor_a, input_tensor_b),
        "transpose_a": bool(transpose_a),
        "transpose_b": bool(transpose_b),
        "activation": activation if activation is not None else "none",
        "output_dtype": dtype if dtype is not None else "none",
        "output_placement": _classify_output_placement(input_tensor_a, memory_config),
    }
    inputs = (_logical_shape(input_tensor_a, transpose_a), _logical_shape(input_tensor_b, transpose_b))
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g1_matmul: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g1_matmul: unsupported combination: {exc}")

    # B's layout is not an axis of its own (layout = A's); the kernels read tiles only.
    if input_tensor_b.layout != ttnn.TILE_LAYOUT:
        raise UnsupportedAxisValue("g1_matmul: input_tensor_b layout must be TILE_LAYOUT")
    return axes


# ---------------------------------------------------------------------------
# Regime layout gates (step 5: shard geometries the chosen regime cannot read in place)
# ---------------------------------------------------------------------------


def _output_memory_config(placement, a, b, memory_config, out_shape):
    """The output's memory config: exactly memory_config (None -> DRAM interleaved); a sharded config without
    a shard spec gets the spec the regime builds (op_design.md, Output spec picker)."""
    if memory_config is None:
        return ttnn.DRAM_MEMORY_CONFIG
    if memory_config.memory_layout == _ML.INTERLEAVED or memory_config.shard_spec is not None:
        return memory_config
    # The pickers validate A's shard geometry: a geometry the regime cannot read in place is a support
    # refusal (as in _validate_regime_layout), never a bare ValueError.
    try:
        if placement == "interleaved":
            op_mc = interleaved_a_output_memory_config(a.device(), memory_config.memory_layout, out_shape)
        elif placement == "dram_sharded":
            op_mc = dram_sharded_output_memory_config(a, b)
        elif placement == "height_sharded":
            op_mc = height_sharded_output_memory_config(a, b)
        elif placement == "block_sharded":
            op_mc = block_sharded_output_memory_config(a, b)
        elif placement == "width_sharded":
            op_mc = width_sharded_output_memory_config(a, b)
        else:
            raise UnsupportedAxisValue(f"g1_matmul: no shard-spec picker for placement {placement!r} yet")
    except (DramShardedLayoutError, BlockShardedLayoutError) as e:
        raise UnsupportedAxisValue(f"g1_matmul: {e}") from e
    return ttnn.MemoryConfig(memory_config.memory_layout, memory_config.buffer_type, op_mc.shard_spec)


def _check_shard_batches(a, b, shard_m_tiles):
    """Batched B on a row-sharded A (R2 / R3): no block may straddle two batches (ShardRows)."""
    lead = 1
    for d in list(a.shape)[:-2]:
        lead *= d
    if tag_weight_batch((list(a.shape), list(b.shape)), {}) != "single":
        shard_rows(lead, -(-list(a.shape)[-2] // TILE), shard_m_tiles)


def _validate_regime_layout(placement, a, b, out_mc):
    """A's (and B's) shard geometry the regime cannot read in place is a support refusal. The output never is:
    whatever memory_config asks for is written exactly -- in place where the computing core owns the requested
    shard, else routed through the output's accessor (Refinement 2)."""
    try:
        if placement == "dram_sharded":
            dram_sharded_topology(a, b)
        elif placement == "width_sharded":
            # R4w: A's shards each hold every padded row; the output packs in place on its width-shard cores, or
            # streams through the routed sink from the op-picked workers.
            width_sharded_topology(a, b, out_mc)
        elif placement == "block_sharded":
            topo = block_sharded_topology(a, out_mc, out_n=list(b.shape)[-1])
            _check_shard_batches(a, b, topo.shard_m_tiles)
        elif placement == "height_sharded":
            topo = height_sharded_topology(a, out_mc, out_n=list(b.shape)[-1])
            _check_shard_batches(a, b, topo.shard_m_tiles)
    except (DramShardedLayoutError, BlockShardedLayoutError) as e:
        raise UnsupportedAxisValue(f"g1_matmul: {e}") from e


# ---------------------------------------------------------------------------
# Contract checks (ValueError, before the support gate)
# ---------------------------------------------------------------------------


def _batch_rule(a_logical, b_logical):
    """(rule, output leading dims) per the batch-rule table, or ValueError."""
    lead_a, lead_b = a_logical[:-2], b_logical[:-2]
    if _all_ones(lead_b):
        return "single", [1] * max(0, len(b_logical) - len(a_logical)) + lead_a
    if lead_a == lead_b:
        return "batched", lead_a
    if _all_ones(lead_a) and len(a_logical) == len(b_logical) and len(a_logical) >= 3:
        return "batched_shared_a", lead_b
    raise ValueError(
        f"g1_matmul: leading dims fit none of the batch rules (single / batched / batched_shared_a): "
        f"A {a_logical}, B {b_logical}"
    )


def _check_contract(a, b, transpose_a, transpose_b, program_config, activation):
    """Steps 1-3 of the validation order. Returns the output shape."""
    for name, t in (("input_tensor_a", a), ("input_tensor_b", b)):
        if len(list(t.shape)) == 0:
            raise ValueError(f"g1_matmul: {name} has rank 0")
    for name, t in (("input_tensor_a", a), ("input_tensor_b", b)):
        if len(list(t.shape)) == 1:
            raise UnsupportedAxisValue(f"g1_matmul: {name} is 1-D (stock's vector forms are outside TARGET)")
    a_log, b_log = _logical_shape(a, transpose_a), _logical_shape(b, transpose_b)
    if a_log[-1] != b_log[-2]:
        raise ValueError(f"g1_matmul: op_a(A)[-1]={a_log[-1]} != op_b(B)[-2]={b_log[-2]}")
    _, lead_out = _batch_rule(a_log, b_log)
    if program_config is not None and getattr(program_config, "fused_activation", None) is not None:
        raise ValueError("g1_matmul: program_config.fused_activation is not supported; pass `activation`")
    if activation is not None and not isinstance(activation, str):
        raise ValueError(f"g1_matmul: activation must be None or a str, got {type(activation).__name__}")
    return list(lead_out) + [a_log[-2], b_log[-1]]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g1_matmul(
    input_tensor_a: ttnn.Tensor,
    input_tensor_b: ttnn.Tensor,
    *,
    transpose_a: bool = False,
    transpose_b: bool = False,
    memory_config: ttnn.MemoryConfig = None,
    dtype: ttnn.DataType = None,
    program_config=None,
    activation: str = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    core_grid: ttnn.CoreGrid = None,
) -> ttnn.Tensor:
    """out = activation(op_a(A) @ op_b(B)) in one device program. See op_design.md.

    program_config and core_grid are accepted for call compatibility and never read (a program_config whose
    fused_activation is set raises ValueError)."""
    out_shape = _check_contract(input_tensor_a, input_tensor_b, transpose_a, transpose_b, program_config, activation)
    axes = validate(
        input_tensor_a,
        input_tensor_b,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        memory_config=memory_config,
        dtype=dtype,
        activation=activation,
        compute_kernel_config=compute_kernel_config,
    )
    placement = axes["placement"]
    out_mc = _output_memory_config(placement, input_tensor_a, input_tensor_b, memory_config, out_shape)
    _validate_regime_layout(placement, input_tensor_a, input_tensor_b, out_mc)

    cfg = _resolve_compute_config(compute_kernel_config)
    device = input_tensor_a.device()
    out_dtype = dtype if dtype is not None else input_tensor_a.dtype
    # allocate_tensor_on_device takes positional args only.
    output = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, out_mc)
    program_descriptor = create_program_descriptor(
        input_tensor_a,
        input_tensor_b,
        output,
        cfg,
        placement=placement,
        transpose_a=bool(transpose_a),
        transpose_b=bool(transpose_b),
        activation=axes["activation"],
    )
    # Exactly one dispatch; the output tensor last.
    return ttnn.generic_op([input_tensor_a, input_tensor_b, output], program_descriptor)
