# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""g1_linear: out = activation(A' @ B' + bias) as ONE fused device program (one ttnn.generic_op dispatch).

The public signature is stock ttnn.linear's (op_design.md, Parameters). Registry model (eval/op_template.py):
INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() are declared inline. The entry point runs, in order:
  1. the contract checks (ValueError),
  2. validate(): SUPPORTED per axis, then EXCLUSIONS (UnsupportedAxisValue / ExcludedCell),
  3. the placement layout gates (UnsupportedAxisValue),
then builds the program descriptor and dispatches it once.

`program_config` and `core_grid` are accepted and never feed the plan; only `program_config.fused_activation`
is read (it is the activation when set). The op chooses its own split / blocking / data movement.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g1_linear_program_descriptor import (
    TILE,
    DramShardedLayoutError,
    create_program_descriptor,
    dram_sharded_output_memory_config,
    dram_sharded_topology,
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
# 1. INPUT_TAGGERS  (inputs = (A_shape, B_shape) or (A_shape, B_shape, transpose), the stored shapes)
# ---------------------------------------------------------------------------


def tag_transpose(inputs, axes):
    """inputs[2] when present ("none" | "a" | "b" | "ab"), else "none"."""
    return inputs[2] if len(inputs) > 2 else "none"


def _logical_mkn(inputs):
    """(M, K, N) of A' @ B' from the stored shapes and the transpose tag."""
    a_shape, b_shape = list(inputs[0]), list(inputs[1])
    t = inputs[2] if len(inputs) > 2 else "none"
    if "a" in t:
        m, k = a_shape[-1], a_shape[-2]
    else:
        m, k = a_shape[-2], a_shape[-1]
    n = b_shape[-2] if "b" in t else b_shape[-1]
    return m, k, n


def tag_alignment(inputs, axes):
    """'tile_aligned' when the logical K, N, M are all multiples of 32; else the first non-aligned of K, N, M."""
    m, k, n = _logical_mkn(inputs)
    if k % TILE:
        return "k_non_aligned"
    if n % TILE:
        return "n_non_aligned"
    if m % TILE:
        return "m_non_aligned"
    return "tile_aligned"


def tag_weight_batch(inputs, axes):
    """'batched' when B has a leading dim > 1, else 'single'."""
    return "batched" if any(d > 1 for d in list(inputs[1])[:-2]) else "single"


INPUT_TAGGERS = {
    "transpose": tag_transpose,
    "alignment": tag_alignment,
    "weight_batch": tag_weight_batch,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED  (every axis of feature_spec TARGET)
# ---------------------------------------------------------------------------

SUPPORTED = {
    # CB page formats derive from the tensors (A, B, bias, output) and the DEST width (cb_partials); the
    # matmul / bias helpers own the unpack / pack data-format reconfig.
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32],
    "weight_dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b],
    "layout": [ttnn.TILE_LAYOUT],
    "fp32_dest_acc_en": [True, False],
    # interleaved: regimes R1 / R1a / R1b / R1b-bank / R1d / R1e. dram_sharded: regime R4.
    "placement": ["interleaved", "dram_sharded"],
    # row: Interm walk + add_bias_bcast_rows on the accumulated block (epilogue_block).
    "bias": ["none", "row"],
    # relu / silu / gelu (Refinement 2; op_design.md, Epilogue table): fused into the accumulated block's final pack
    # (relu = PACK_RELU, silu / gelu = packer-thread SFPU, gelu the exact erf form; "gelu_approx" stays outside).
    "activation": ["none", "relu", "silu", "gelu"],
    # a / b (Refinement 1; op_design.md, Transposes): the readers / injectors read the stored operand in transposed
    # tile order; compute transposes in-tile (A: transpose_act_kblock into cb_act_transposed; B: the matmul's in1
    # unpack transpose). dram_sharded x a / b is INVALID (feature_spec).
    "transpose": ["none", "a", "b"],
    # m_non_aligned: ceil per image in the geometry; padded A rows only feed padded output rows.
    "alignment": ["tile_aligned", "m_non_aligned"],
    # batched: regime R1d (grid_b, weight_batch_stride); on dram_sharded, R4 walks the batches (Refinement 1).
    "weight_batch": ["single", "batched"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = [
    # Precision convention: fp32 activations need the fp32 DEST accumulator. Permanent.
    {"dtype": ttnn.float32, "fp32_dest_acc_en": False},
]


# ---------------------------------------------------------------------------
# Axis classification (mirrors eval/golden_tests/g1_linear/axes.py)
# ---------------------------------------------------------------------------

_UNARY_NAMES = {"RELU": "relu", "SILU": "silu"}


def canonical_activation(activation):
    """'none' | 'relu' | 'silu' | 'gelu' (TARGET), or another descriptive name (outside TARGET)."""
    if activation is None:
        return "none"
    if isinstance(activation, str):
        return activation.lower()
    op_type = getattr(activation, "op_type", activation)
    name = getattr(op_type, "name", str(op_type)).upper()
    if name in _UNARY_NAMES:
        return _UNARY_NAMES[name]
    if name == "GELU":
        params = list(getattr(activation, "params", []) or [])
        return "gelu" if params and float(params[0]) == 0.0 else "gelu_approx"
    return name.lower()


def _fused_activation(program_config):
    return getattr(program_config, "fused_activation", None) if program_config is not None else None


def _classify_placement(a, b):
    am, bm = a.memory_config(), b.memory_config()
    if am.memory_layout == _ML.INTERLEAVED and bm.memory_layout == _ML.INTERLEAVED:
        return "interleaved"
    if (
        am.memory_layout == _ML.WIDTH_SHARDED
        and am.buffer_type == ttnn.BufferType.L1
        and bm.memory_layout == _ML.WIDTH_SHARDED
        and bm.buffer_type == ttnn.BufferType.DRAM
    ):
        return "dram_sharded"
    return "other"


def _is_row_shape(shape, n):
    return 1 <= len(shape) <= 4 and shape[-1] == n and all(d == 1 for d in shape[:-1])


def _classify_bias(bias, n):
    if bias is None:
        return "none"
    row = _is_row_shape(list(bias.shape), n)
    return "row" if row and bias.memory_config().memory_layout == _ML.INTERLEAVED else "other"


def _transpose_tag(transpose_a, transpose_b):
    return {(False, False): "none", (True, False): "a", (False, True): "b", (True, True): "ab"}[
        (bool(transpose_a), bool(transpose_b))
    ]


def _resolve_compute_config(compute_kernel_config):
    return compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(
    input_tensor_a,
    input_tensor_b,
    *,
    bias=None,
    transpose_a=False,
    transpose_b=False,
    activation=None,
    program_config=None,
    compute_kernel_config=None,
):
    """Runtime support gate: builds the registry axes, then SUPPORTED per axis, then EXCLUSIONS.
    Returns the axes dict."""
    cfg = _resolve_compute_config(compute_kernel_config)
    fused = _fused_activation(program_config)
    tt = _transpose_tag(transpose_a, transpose_b)
    b_shape = list(input_tensor_b.shape)
    n = b_shape[-2] if transpose_b else b_shape[-1]
    axes = {
        "dtype": input_tensor_a.dtype,
        "weight_dtype": input_tensor_b.dtype,
        "layout": input_tensor_a.layout,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
        "placement": _classify_placement(input_tensor_a, input_tensor_b),
        "bias": _classify_bias(bias, n),
        "activation": canonical_activation(fused if fused is not None else activation),
    }
    inputs = (list(input_tensor_a.shape), b_shape, tt)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g1_linear: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g1_linear: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Contract checks (ValueError, before the support gate)
# ---------------------------------------------------------------------------


def _check_contract(a, b, bias, transpose_a, transpose_b, activation, program_config):
    a_shape, b_shape = list(a.shape), list(b.shape)
    if len(a_shape) < 2:
        raise ValueError(f"g1_linear: A must have rank >= 2, got shape {a_shape}")
    if len(b_shape) < 2:
        raise ValueError(f"g1_linear: B must have rank >= 2, got shape {b_shape}")
    k_a = a_shape[-2] if transpose_a else a_shape[-1]
    k_b = b_shape[-1] if transpose_b else b_shape[-2]
    n = b_shape[-2] if transpose_b else b_shape[-1]
    if k_a != k_b:
        raise ValueError(f"g1_linear: A'[-1]={k_a} != B'[-2]={k_b} (transposes applied)")
    # B is shared (2-D, or every leading dim 1), or batched with leading dims (left-padded with 1s to A's rank)
    # equal to A's leading dims.
    a_lead, b_lead = a_shape[:-2], b_shape[:-2]
    shared = all(d == 1 for d in b_lead)
    batched_equal = len(b_lead) <= len(a_lead) and [1] * (len(a_lead) - len(b_lead)) + b_lead == a_lead
    if not (shared or batched_equal):
        raise ValueError(f"g1_linear: B must be shared or batched with A's leading dims; A {a_shape}, B {b_shape}")
    if bias is not None and list(bias.shape)[-1] != n:
        raise ValueError(f"g1_linear: bias width {list(bias.shape)[-1]} != N={n}")
    if activation is not None and _fused_activation(program_config) is not None:
        raise ValueError("g1_linear: activation given both as activation= and as program_config.fused_activation")


# ---------------------------------------------------------------------------
# Placement layout gates (after validate(); support refusals)
# ---------------------------------------------------------------------------

_OUT_DTYPES = (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32)


def _m_pad_total(a):
    rows = 1
    for d in list(a.shape)[:-2]:
        rows *= d
    return rows * (-(-list(a.shape)[-2] // TILE) * TILE)


def _dram_sharded_out_mc(a, b, memory_config):
    """The R4 output placement: the op's own spec (None / no shard spec), or exactly the requested spec
    (L1 WIDTH_SHARDED, all padded rows per shard, whole tiles wide). Returns (memory_config, is_own_spec)."""
    try:
        dram_sharded_topology(a, b)
        own = dram_sharded_output_memory_config(a, b)
    except DramShardedLayoutError as e:
        raise UnsupportedAxisValue(f"g1_linear: {e}") from e
    if memory_config is None:
        return own, True
    if memory_config.buffer_type != ttnn.BufferType.L1 or memory_config.memory_layout != _ML.WIDTH_SHARDED:
        raise UnsupportedAxisValue(
            f"g1_linear: placement 'dram_sharded' writes an L1 WIDTH_SHARDED output; got {memory_config}"
        )
    spec = memory_config.shard_spec
    if spec is None:
        return own, True
    if spec.shape[0] != _m_pad_total(a) or spec.shape[1] % TILE:
        raise UnsupportedAxisValue(
            f"g1_linear: a dram_sharded output shard must hold all {_m_pad_total(a)} padded rows and whole tiles; "
            f"got {list(spec.shape)}"
        )
    is_own = list(spec.shape) == list(own.shard_spec.shape) and spec.grid == own.shard_spec.grid
    return memory_config, is_own


def _layout_gates(a, b, bias, dtype, memory_config, placement):
    if b.layout != ttnn.TILE_LAYOUT:
        raise UnsupportedAxisValue("g1_linear: B layout must be TILE_LAYOUT")
    if bias is not None and bias.layout != ttnn.TILE_LAYOUT:
        raise UnsupportedAxisValue("g1_linear: bias layout must be TILE_LAYOUT")
    if dtype is not None and dtype not in _OUT_DTYPES:
        raise UnsupportedAxisValue(f"g1_linear: output dtype {dtype} not in {_OUT_DTYPES}")
    if placement == "dram_sharded":
        return _dram_sharded_out_mc(a, b, memory_config)
    if memory_config is not None and memory_config.memory_layout != _ML.INTERLEAVED:
        raise UnsupportedAxisValue(
            f"g1_linear: placement 'interleaved' writes an interleaved output; got {memory_config.memory_layout}"
        )
    return (memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG), False


# ---------------------------------------------------------------------------
# Public entry point (stock ttnn.linear's parameters)
# ---------------------------------------------------------------------------


def g1_linear(
    input_tensor_a: ttnn.Tensor,
    input_tensor_b: ttnn.Tensor,
    *,
    bias: ttnn.Tensor = None,
    transpose_a: bool = False,
    transpose_b: bool = False,
    memory_config: ttnn.MemoryConfig = None,
    dtype: ttnn.DataType = None,
    program_config=None,
    activation=None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    core_grid=None,
):
    """out = activation(A' @ B' + bias) in one device program. See op_design.md."""
    a, b = input_tensor_a, input_tensor_b
    _check_contract(a, b, bias, transpose_a, transpose_b, activation, program_config)
    axes = validate(
        a,
        b,
        bias=bias,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        activation=activation,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
    )
    placement = axes["placement"]
    out_mc, own_spec = _layout_gates(a, b, bias, dtype, memory_config, placement)

    cfg = _resolve_compute_config(compute_kernel_config)
    device = a.device()
    out_dtype = dtype if dtype is not None else a.dtype
    # Logical output shape: A'.shape[:-1] + (N,), broadcast against the bias (a higher-rank bias only prepends
    # 1s; the pages are the matmul's).
    a_log = list(a.shape)
    if transpose_a:
        a_log[-1], a_log[-2] = a_log[-2], a_log[-1]
    n = list(b.shape)[-2] if transpose_b else list(b.shape)[-1]
    out_shape = a_log[:-1] + [n]
    if bias is not None:
        lead = max(0, len(list(bias.shape)) - len(out_shape))
        out_shape = [1] * lead + out_shape

    # allocate_tensor_on_device takes positional args only.
    output = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, out_mc)
    program_descriptor = create_program_descriptor(
        a,
        b,
        output,
        cfg,
        bias=bias,
        activation=axes["activation"],
        placement=placement,
        out_own_spec=own_spec,
        transpose_a=bool(transpose_a),
        transpose_b=bool(transpose_b),
    )
    # Exactly one dispatch; the output tensor last.
    io_tensors = [t for t in (a, b, bias) if t is not None]
    return ttnn.generic_op(io_tensors + [output], program_descriptor)
