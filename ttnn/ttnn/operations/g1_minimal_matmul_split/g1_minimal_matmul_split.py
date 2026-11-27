# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""g1_minimal_matmul_split: outputs = chunk(epilogue(A @ B (+ bias)), chunks, dim=-1) as ONE fused device program.

Registry model (see eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() are declared inline;
the public entry point runs the split / shape contract checks (ValueError), then validate() (NotImplementedError
subclasses), then allocates the `chunks` outputs and dispatches exactly one ttnn.generic_op whose writer stores every
output tile straight into its own chunk tensor (op_design.md, Blocking Model / Regimes).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g1_minimal_matmul_split_program_descriptor import TILE, create_program_descriptor

_ML = ttnn.TensorMemoryLayout


# ---------------------------------------------------------------------------
# Default compute config (single factory; the golden axis tagger reads it too)
# ---------------------------------------------------------------------------


def default_compute_kernel_config() -> ttnn.ComputeConfigDescriptor:
    """HiFi2, fp32_dest_acc_en=True, math_approx_mode=False (the stock op's default)."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS  (inputs = (A_shape, B_shape, chunks))
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """K = A[-1], M = A[-2]: 'k_non_aligned' if K % 32, else 'm_non_aligned' if M % 32, else 'tile_aligned'."""
    a_shape = inputs[0]
    k, m = a_shape[-1], a_shape[-2]
    if k % TILE:
        return "k_non_aligned"
    if m % TILE:
        return "m_non_aligned"
    return "tile_aligned"


def tag_chunks(inputs, axes):
    """'single' when chunks == 1, else 'split'."""
    return "single" if inputs[2] == 1 else "split"


def tag_chunk_tiles(inputs, axes):
    """Parity of N / chunks / 32 (the tile width of one chunk of B's columns)."""
    n, chunks = inputs[1][-1], inputs[2]
    return "odd" if (n // chunks // TILE) % 2 else "even"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
    "chunks": tag_chunks,
    "chunk_tiles": tag_chunk_tiles,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED  (every axis of feature_spec TARGET)
# ---------------------------------------------------------------------------

SUPPORTED = {
    # Every CB page format derives from its tensor (A, B, bias, output) or from the DEST width (partials);
    # matmul_block owns the unpack / pack data-format reconfig.
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32],
    # fp32 B: cb_weight_tiles takes B's format (4 KB tiles); the L1 solve / split_cost read b_tile_bytes.
    "weight_dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "fp32_dest_acc_en": [True, False],
    "bias": [False, True],
    # swiglu: the (gate, up) tile-pair epilogue (eltwise_chain on the accumulated block), with or without a bias
    # (added on the chain's operand loads). gelu: exact GELU on the packer thread at the final pack (Refinement 1).
    "activation": ["none", "gelu", "swiglu"],
    # m_non_aligned: M tiles with ceil per image; padded A rows only feed padded (unwritten) output rows.
    # k_non_aligned: tensor_k_tiles = ceil(K / 32); A's padding columns and B's padding rows are zero (as
    # ttnn.from_torch tiles them), so the padded K tile contributes 0 and is multiplied as is.
    "alignment": ["tile_aligned", "m_non_aligned", "k_non_aligned"],
    # The writer maps every output tile column to its chunk (kernels/out_chunks.hpp), any chunk width.
    "chunks": ["single", "split"],
    "chunk_tiles": ["even", "odd"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = [
    # Precision convention: fp32 operands need the fp32 DEST accumulator. Permanent.
    {"dtype": ttnn.float32, "fp32_dest_acc_en": False},
    {"weight_dtype": ttnn.float32, "fp32_dest_acc_en": False},
]


# ---------------------------------------------------------------------------
# Axis classification (mirrors eval/golden_tests/g1_minimal_matmul_split/axes.py::classify_activation)
# ---------------------------------------------------------------------------


def _unary(fused_activation):
    """(op_type, first param or None) of a UnaryOpType / (op, param) tuple / UnaryWithParam; None for None."""
    if fused_activation is None:
        return None
    if isinstance(fused_activation, ttnn.UnaryOpType):
        return fused_activation, None
    if isinstance(fused_activation, (tuple, list)):
        op = fused_activation[0]
        return op, (float(fused_activation[1]) if len(fused_activation) > 1 else None)
    params = list(fused_activation.params)
    return fused_activation.op_type, (float(params[0]) if params else None)


def _classify_activation(fused_activation, fuse_swiglu):
    """'swiglu' (fuse_swiglu alone), 'gelu' (exact GELU: op GELU with param 0 / False), 'none', else 'other'."""
    u = _unary(fused_activation)
    if fuse_swiglu:
        return "swiglu" if u is None else "other"
    if u is None:
        return "none"
    op, param = u
    if op == ttnn.UnaryOpType.GELU and param == 0.0:
        return "gelu"
    return "other"


def _resolve_compute_config(compute_kernel_config):
    return compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()


def _is_sharded(mc):
    return mc is not None and mc.memory_layout != _ML.INTERLEAVED


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(
    input_tensor,
    weight_tensor,
    *,
    chunks=3,
    bias_tensor=None,
    fused_activation=None,
    memory_config=None,
    compute_kernel_config=None,
    fuse_swiglu=False,
):
    """Runtime support gate: placement / layout refusals, then SUPPORTED per axis, then EXCLUSIONS.

    Raises UnsupportedAxisValue / ExcludedCell (NotImplementedError subclasses); returns the axes dict."""
    for name, t in (("input_tensor", input_tensor), ("weight_tensor", weight_tensor), ("bias_tensor", bias_tensor)):
        if t is not None and _is_sharded(t.memory_config()):
            raise UnsupportedAxisValue(
                f"g1_minimal_matmul_split: {name} must be interleaved (sharded is outside TARGET)"
            )
    if _is_sharded(memory_config):
        raise UnsupportedAxisValue(
            f"g1_minimal_matmul_split: outputs are interleaved only; got memory_config {memory_config.memory_layout}"
        )
    activation = _classify_activation(fused_activation, fuse_swiglu)
    if activation == "other":
        raise UnsupportedAxisValue(
            f"g1_minimal_matmul_split: fused_activation {fused_activation!r} is outside TARGET (exact GELU only)"
        )
    if weight_tensor.layout != ttnn.TILE_LAYOUT:
        raise UnsupportedAxisValue("g1_minimal_matmul_split: weight_tensor layout must be TILE_LAYOUT")
    if bias_tensor is not None and bias_tensor.layout != ttnn.TILE_LAYOUT:
        raise UnsupportedAxisValue("g1_minimal_matmul_split: bias_tensor layout must be TILE_LAYOUT")

    cfg = _resolve_compute_config(compute_kernel_config)
    axes = {
        "dtype": input_tensor.dtype,
        "weight_dtype": weight_tensor.dtype,
        "layout": input_tensor.layout,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
        "bias": bias_tensor is not None,
        "activation": activation,
    }
    inputs = (list(input_tensor.shape), list(weight_tensor.shape), chunks)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g1_minimal_matmul_split: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g1_minimal_matmul_split: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Contract checks (ValueError, in the stock op's order, before the support gate)
# ---------------------------------------------------------------------------


def _check_contract(input_tensor, weight_tensor, chunks, dim, bias_tensor, fused_activation, fuse_swiglu):
    if isinstance(chunks, bool) or not isinstance(chunks, int) or chunks < 1:
        raise ValueError(f"minimal_matmul_split requires chunks >= 1, got {chunks!r}")
    if dim != -1:
        raise ValueError(f"minimal_matmul_split currently only supports dim=-1, got dim={dim}")
    a_shape, b_shape = list(input_tensor.shape), list(weight_tensor.shape)
    if len(b_shape) < 2:
        raise ValueError(f"minimal_matmul_split: weight_tensor must have rank >= 2, got shape {b_shape}")
    n = b_shape[-1]
    if n % chunks:
        raise ValueError(f"minimal_matmul_split: N={n} must be divisible by chunks={chunks}")
    if (n // chunks) % TILE:
        raise ValueError(f"minimal_matmul_split: N / chunks = {n // chunks} must be a multiple of TILE_WIDTH ({TILE})")
    if len(a_shape) < 2:
        raise ValueError(f"minimal_matmul_split: input_tensor must have rank >= 2, got shape {a_shape}")
    if a_shape[-1] != b_shape[-2]:
        raise ValueError(f"minimal_matmul_split: A[-1]={a_shape[-1]} != B[-2]={b_shape[-2]}")
    if any(d != 1 for d in b_shape[:-2]):
        raise ValueError(f"minimal_matmul_split: every leading dim of weight_tensor must be 1, got shape {b_shape}")
    if fuse_swiglu and fused_activation is not None:
        raise ValueError("minimal_matmul_split: fuse_swiglu cannot be combined with a fused_activation")
    if fuse_swiglu and (n // chunks) % (2 * TILE):
        raise ValueError(
            f"minimal_matmul_split: fuse_swiglu needs N / chunks ({n // chunks}) to be a multiple of {2 * TILE} "
            "(whole (gate, up) tile pairs per chunk)"
        )
    if bias_tensor is not None:
        bs = list(bias_tensor.shape)
        if len(bs) < 1 or bs[-1] != n or any(d != 1 for d in bs[:-1]):
            raise ValueError(
                f"minimal_matmul_split: bias_tensor must be (..., 1, {n}) with every other dim 1, got {bs}"
            )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g1_minimal_matmul_split(
    input_tensor: ttnn.Tensor,
    weight_tensor: ttnn.Tensor,
    *,
    chunks: int = 3,
    dim: int = -1,
    bias_tensor: ttnn.Tensor = None,
    fused_activation=None,
    config=None,
    memory_config: ttnn.MemoryConfig = None,
    dtype: ttnn.DataType = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    fuse_swiglu: bool = False,
) -> list:
    """chunk(epilogue(A @ B (+ bias)), chunks, dim=-1) in one device program; always returns a list.

    `config` (a ttnn.MinimalMatmulConfig) is a performance hint only: it is never read, so it can neither change
    the result nor the program cache key. The op picks its own split, blocking and data movement (op_design.md)."""
    del config  # performance-only hint: never read (op_design.md, Parameters)
    _check_contract(input_tensor, weight_tensor, chunks, dim, bias_tensor, fused_activation, fuse_swiglu)
    validate(
        input_tensor,
        weight_tensor,
        chunks=chunks,
        bias_tensor=bias_tensor,
        fused_activation=fused_activation,
        memory_config=memory_config,
        compute_kernel_config=compute_kernel_config,
        fuse_swiglu=fuse_swiglu,
    )

    cfg = _resolve_compute_config(compute_kernel_config)
    device = input_tensor.device()
    out_dtype = dtype if dtype is not None else input_tensor.dtype
    out_mc = memory_config if memory_config is not None else input_tensor.memory_config()
    n = weight_tensor.shape[-1]
    n_out = n // 2 if fuse_swiglu else n
    out_shape = list(input_tensor.shape)[:-1] + [n_out // chunks]
    # allocate_tensor_on_device takes positional args only.
    outputs = [
        ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, out_mc)
        for _ in range(chunks)
    ]

    epilogue = "swiglu" if fuse_swiglu else ("bias" if bias_tensor is not None else "none")
    gelu = _classify_activation(fused_activation, fuse_swiglu) == "gelu"
    program_descriptor = create_program_descriptor(
        input_tensor, weight_tensor, outputs, cfg, epilogue, bias_tensor, gelu=gelu
    )
    # Exactly one dispatch; the output tensors last.
    io_tensors = [t for t in (input_tensor, weight_tensor, bias_tensor) if t is not None]
    ttnn.generic_op(io_tensors + outputs, program_descriptor)
    return outputs
