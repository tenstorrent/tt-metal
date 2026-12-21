# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter: fused matmul + SUM reduce-scatter over one mesh axis, as ONE ttnn.generic_op dispatch.

Per chip p of a group of G along `cluster_axis`: P = sum_g A_g @ W_g; chip p keeps block p of P along `scatter_dim`.
The design (op_design.md): a bidirectional ring; each chip computes its partial row block by row block in transport
order on 110 matmul cores (two bands, one per ring direction), and every hop adds its own partial to the arriving
sum in fp32 DEST before forwarding it in bf16. Port cores (one per link and direction) move the pieces between the
matmul cores' L1 and the fabric.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

# `import ttnn` loads every op package before it binds ttnn.Topology: take it from the native module.
Topology = ttnn._ttnn.operations.ccl.Topology

from .matmul_reduce_scatter_program_descriptor import dispatch

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape (..., M, K), inputs[1] = W shape (K, N): tile_aligned iff M, K and N are all % 32."""
    a_shape, w_shape = inputs[0], inputs[1]
    m, k, n = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if m % 32 == 0 and k % 32 == 0 and n % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}

# ---------------------------------------------------------------------------
# 2. SUPPORTED — the singleton values of this run's TARGET (eval/golden_tests/matmul_reduce_scatter/feature_spec.py)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "weight_dtype": [ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "cluster_axis": [1],
    "scatter_dim": [-2],
    "topology": [Topology.Ring],
    "num_links": [2],
    "output_split": ["none"],
    "output_buffer_type": [ttnn.BufferType.DRAM],
    "split_buffer_type": ["none"],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none: the single permitted combination is valid.
# ---------------------------------------------------------------------------

EXCLUSIONS = []

# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _axes(input_tensor, weight, cluster_axis, scatter_dim, topology, num_links, memory_config, split_width,
          split_memory_config):
    first = (memory_config or ttnn.DRAM_MEMORY_CONFIG).buffer_type
    axes = {
        "dtype": input_tensor.dtype,
        "weight_dtype": weight.dtype,
        "layout": input_tensor.layout,
        "cluster_axis": cluster_axis,
        "scatter_dim": scatter_dim,
        "topology": topology,
        "num_links": num_links,
        "output_split": "split" if split_width else "none",
        "output_buffer_type": first,
        "split_buffer_type": (split_memory_config.buffer_type if split_memory_config is not None else first)
        if split_width
        else "none",
    }
    shapes = (tuple(input_tensor.shape), tuple(weight.shape))
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(shapes, axes)
    return axes


def validate(input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=Topology.Linear, num_links=None,
             memory_config=None, split_width=None, split_memory_config=None, **_):
    """Support-contract gate: SUPPORTED per axis, then EXCLUSIONS. Caller errors (ValueError) are checked later."""
    axes = _axes(input_tensor, weight, cluster_axis, scatter_dim, topology, num_links, memory_config, split_width,
                 split_memory_config)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def default_compute_kernel_config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _check_caller(input_tensor, weight, cluster_axis, scatter_dim, memory_config):
    """Requests the call itself gets wrong (ValueError), independent of the live cluster."""
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if len(a_shape) < 2 or len(a_shape) > 4 or any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be rank 2-4 with leading dims 1, got {a_shape}")
    if len(w_shape) != 2:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N), got {w_shape}")
    if a_shape[-1] != w_shape[0]:
        raise ValueError(f"matmul_reduce_scatter: K mismatch, A {a_shape} vs W {w_shape}")
    if cluster_axis not in (0, 1):
        raise ValueError(f"matmul_reduce_scatter: cluster_axis must be 0 or 1, got {cluster_axis}")
    if scatter_dim not in (-1, -2):
        raise ValueError(f"matmul_reduce_scatter: scatter_dim must be -1 or -2, got {scatter_dim}")
    for t, what in ((input_tensor, "A"), (weight, "W")):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved, got {mc}")
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"matmul_reduce_scatter: the output must be interleaved (DRAM or L1), got {memory_config}")


def matmul_reduce_scatter(
    input_tensor: ttnn.Tensor,
    weight: ttnn.Tensor,
    *,
    cluster_axis: int,
    scatter_dim: int = -2,
    topology: Topology = Topology.Linear,
    num_links: int | None = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    memory_config: ttnn.MemoryConfig | None = None,
    split_width: int | None = None,
    split_memory_config: ttnn.MemoryConfig | None = None,
):
    validate(input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
             num_links=num_links, memory_config=memory_config, split_width=split_width,
             split_memory_config=split_memory_config)
    _check_caller(input_tensor, weight, cluster_axis, scatter_dim, memory_config)
    config = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    return dispatch(
        input_tensor,
        weight,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=num_links,
        math_fidelity=config.math_fidelity,
        math_approx_mode=bool(getattr(config, "math_approx_mode", False)),
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )
