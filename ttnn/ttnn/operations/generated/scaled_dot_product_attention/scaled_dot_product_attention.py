# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""scaled_dot_product_attention: prefill attention softmax(scale * Q Kᵀ + mask) V with grouped key/value heads, as
one Metal 2.0 ProgramSpec dispatch on Quasar.

The queries are [B, Hq, S, D], the keys and the values [B, Hkv, S, D] with Hq a multiple of Hkv: query head h uses
key/value head h // (Hq // Hkv). With `is_causal` token i attends tokens 0 to i; without it, every token. The scores
are multiplied by `scale` (None: 1 / sqrt(D)) before the mask and the softmax. The result has the queries' shape,
dtype and layout, and is allocated interleaved in DRAM.

Host program: scaled_dot_product_attention_program_artifacts.py. Kernels: kernels/.
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations._op_placement import memory_axes

from .axes import AXES
from .scaled_dot_product_attention_program_artifacts import create_program_artifacts, pick


def _generic_op(io, spec, run_args, tensor_indices):
    """ttnn.experimental.generic_op, each tensor parameter bound by name to its entry of io (tensor_indices: name ->
    index in io)."""
    run_args.tensor_args = {name: io[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io, spec, run_args)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS: the properties of a call derived from its shapes (axes.py).
# ---------------------------------------------------------------------------

INPUT_TAGGERS = AXES

# ---------------------------------------------------------------------------
# 2. SUPPORTED: the values of each property of a call that the op accepts. They are what Qwen3-VL's calls need:
#    one sequence of bfloat16 queries, keys and values in tile layout, interleaved in DRAM, with S and D multiples
#    of 32, under a 32-bit accumulator, causal or not, with a key/value head for every query head or for a group
#    of them.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "fp32_dest_acc_en": [True],
    "layout": [ttnn.TILE_LAYOUT],
    "memory_config": ["DRAM"],
    "sharding": ["interleaved"],
    "is_causal": [False, True],
    "kv_heads_mode": ["equal", "grouped"],
    "batch": ["single"],
    "alignment": ["tile_aligned"],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS: combinations of supported values that the op refuses. None.
# ---------------------------------------------------------------------------

EXCLUSIONS = []

# ---------------------------------------------------------------------------
# 4. validate(): refuses a malformed call and a call the op does not support.
# ---------------------------------------------------------------------------

_OP = "scaled_dot_product_attention"


def default_compute_kernel_config():
    """What `compute_kernel_config=None` means: defined here only."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )


def resolve_compute_kernel_config(compute_kernel_config):
    """A ttnn.ComputeConfigDescriptor for the kernel.

    None resolves through default_compute_kernel_config(). Anything else, a descriptor or tt-metal's device config
    (WormholeComputeKernelConfig), is read by attribute, never by type; the fields a descriptor does not have
    (packer_l1_acc, dst_full_sync_en, throttle_level) are ignored.
    """
    config = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=config.math_fidelity,
        math_approx_mode=bool(config.math_approx_mode),
        fp32_dest_acc_en=bool(config.fp32_dest_acc_en),
    )


def _check_shapes(q, k, v):
    """Refuse a malformed call (ValueError)."""
    shapes = [tuple(int(x) for x in t.shape) for t in (q, k, v)]
    for name, shape in zip(("input_tensor_q", "input_tensor_k", "input_tensor_v"), shapes):
        if len(shape) != 4:
            raise ValueError(f"{_OP}: {name} must have four dimensions [B, H, S, D], got {list(shape)}")
    (Bq, Hq, Sq, Dq), (Bk, Hk, Sk, Dk), sv = shapes
    if shapes[1] != sv:
        raise ValueError(f"{_OP}: the keys {list(shapes[1])} and the values {list(sv)} differ in shape")
    if Hk < 1 or Hq % Hk != 0:
        raise ValueError(f"{_OP}: {Hq} query heads are not a multiple of {Hk} key/value heads")
    if Bk != Bq:
        raise ValueError(f"{_OP}: the keys and values hold {Bk} sequences, the queries {Bq}")
    if Sk != Sq:
        raise ValueError(f"{_OP}: the keys and values have {Sk} tokens, the queries {Sq}")
    if Dk != Dq:
        raise ValueError(f"{_OP}: the keys and values have a head dimension of {Dk}, the queries {Dq}")


def validate(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    *,
    is_causal=True,
    scale=None,
    program_config=None,
    compute_kernel_config=None,
):
    """Refuse a malformed call (ValueError), then anything outside SUPPORTED or inside EXCLUSIONS, keys or values
    that are not placed, laid out and typed as the op needs them, and a call whose keys and values do not fit a
    cluster (NotImplementedError). Returns the call's properties.

    `math_fidelity`, `math_approx_mode` and `program_config` are never read here: any value is accepted."""
    _check_shapes(input_tensor_q, input_tensor_k, input_tensor_v)
    config = resolve_compute_kernel_config(compute_kernel_config)
    axes = {
        "dtype": input_tensor_q.dtype,
        "layout": input_tensor_q.layout,
        "fp32_dest_acc_en": bool(config.fp32_dest_acc_en),
        "is_causal": bool(is_causal),
        **memory_axes(input_tensor_q),  # memory_config and sharding, of the queries
    }
    entry = (tuple(input_tensor_q.shape), tuple(input_tensor_k.shape), tuple(input_tensor_v.shape), scale)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(entry, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"{_OP}: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(key) == value for key, value in exc.items()):
            raise ExcludedCell(f"{_OP}: unsupported combination: {exc}")

    # The keys and the values: interleaved in DRAM, in tile layout, with the queries' dtype.
    for name, tensor in (("input_tensor_k", input_tensor_k), ("input_tensor_v", input_tensor_v)):
        placement = memory_axes(tensor)
        if placement != {"memory_config": "DRAM", "sharding": "interleaved"}:
            raise NotImplementedError(f"{_OP}: {name} must be interleaved in DRAM, it is {placement}")
        if tensor.layout != ttnn.TILE_LAYOUT:
            raise NotImplementedError(f"{_OP}: {name} must be in tile layout, it is {tensor.layout}")
        if tensor.dtype != input_tensor_q.dtype:
            raise NotImplementedError(f"{_OP}: {name} has dtype {tensor.dtype}, the queries {input_tensor_q.dtype}")

    # float32 with a 16-bit accumulator is legal but lossy, and refused.
    if axes["dtype"] == ttnn.float32 and not axes["fp32_dest_acc_en"]:
        raise UnsupportedAxisValue(f"{_OP}: float32 inputs with fp32_dest_acc_en=False are refused")

    # The op keeps the keys and values of one key/value head resident on a cluster: refuse a call where they do
    # not fit.
    pick(input_tensor_q, input_tensor_k, axes["fp32_dest_acc_en"])
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def scaled_dot_product_attention(
    input_tensor_q: ttnn.Tensor,
    input_tensor_k: ttnn.Tensor,
    input_tensor_v: ttnn.Tensor,
    *,
    is_causal: bool = True,
    scale: float = None,
    program_config=None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
) -> ttnn.Tensor:
    """softmax(scale * Q Kᵀ + mask) V, with the queries' shape, dtype and layout, interleaved in DRAM."""
    validate(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        is_causal=is_causal,
        scale=scale,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
    )
    # program_config is a hint about how: the op ignores it; its result does not depend on it.
    config = resolve_compute_kernel_config(compute_kernel_config)
    head_dim = int(input_tensor_q.shape[-1])
    scale_value = 1.0 / math.sqrt(head_dim) if scale is None else float(scale)

    # The output is interleaved in DRAM, whatever buffer the queries are in.
    out_spec = ttnn.TensorSpec(
        ttnn.Shape(list(input_tensor_q.shape)), input_tensor_q.dtype, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    )
    output = ttnn.allocate_tensor_on_device(out_spec, input_tensor_q.device())
    spec, run_args, tensor_indices = create_program_artifacts(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        output,
        is_causal=bool(is_causal),
        scale=scale_value,
        compute_config=config,
    )
    return _generic_op([input_tensor_q, input_tensor_k, input_tensor_v, output], spec, run_args, tensor_indices)
