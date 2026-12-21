# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter: fused matmul + SUM reduce-scatter over one mesh axis, one native dispatch.

Every device (r, c) holds A (..., M, K) and W (K, N); with G devices along `cluster_axis` and the device at group
position p:  P = sum_g A_g @ W_g;  scatter_dim=-2: out_p = P[..., p M/G : (p+1) M/G, :].
With split_width the output is returned as two tensors, columns [0, split_width) and the rest.

The design (op_design.md): a bidirectional ring reduce-scatter fused with a 2D-multicast matmul. Each owner block's
East half travels East from chip r+1 to r, its West half West from r-1 to r; every chip on the way adds its own
partial in fp32 (bf16 on the wire). Matmul cores compute the pieces in transport order; one port core per direction
and link adds and sends; the owner's ports write the two outputs.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

# ttnn.Topology is bound after ttnn.operations is imported; take it from the binding.
Topology = ttnn._ttnn.operations.ccl.Topology

from .matmul_reduce_scatter_program_descriptor import build_mesh_program, plan_call

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape (..., M, K), inputs[1] = W shape (K, N): tile_aligned iff M, K and N are multiples of 32."""
    a_shape, w_shape = inputs[0], inputs[1]
    m, k, n = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if m % 32 == 0 and k % 32 == 0 and n % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}

# ---------------------------------------------------------------------------
# 2. SUPPORTED — the one production call this op is built for (kimi_k31_qkv_a_rows)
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
    "output_split": ["split"],
    "output_buffer_type": [ttnn.BufferType.L1],
    "split_buffer_type": [ttnn.BufferType.DRAM],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none: the single cell of SUPPORTED is supported
# ---------------------------------------------------------------------------

EXCLUSIONS = []

PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "math_fidelity": {"value": ["LoFi", "HiFi2", "HiFi3", "HiFi4"], "source": "declared"},
}


def default_compute_kernel_config():
    """The op's default compute config: HiFi2 with fp32 DEST accumulation."""
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _call_axes(input_tensor, weight, *, cluster_axis, scatter_dim, topology, num_links, memory_config, split_width,
               split_memory_config):
    first = (memory_config or ttnn.DRAM_MEMORY_CONFIG).buffer_type
    if split_width:
        second = split_memory_config.buffer_type if split_memory_config is not None else first
    else:
        second = "none"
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
        "split_buffer_type": second,
    }
    shapes = (tuple(input_tensor.shape), tuple(weight.shape))
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(shapes, axes)
    return axes


def validate(input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=Topology.Linear, num_links=None,
             memory_config=None, split_width=None, split_memory_config=None, **_):
    """Support gate: SUPPORTED per axis, then EXCLUSIONS. Raises UnsupportedAxisValue / ExcludedCell."""
    axes = _call_axes(input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
                      num_links=num_links, memory_config=memory_config, split_width=split_width,
                      split_memory_config=split_memory_config)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination: {exc}")
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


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
    config = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    split_memory_config = split_memory_config if split_memory_config is not None else memory_config
    mesh_device = input_tensor.device()

    plan = plan_call(mesh_device, input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim,
                     topology=topology, num_links=num_links, memory_config=memory_config, split_width=split_width,
                     split_memory_config=split_memory_config)
    out_shape = list(input_tensor.shape)
    out_shape[-2] //= plan.G
    lo_shape, hi_shape = list(out_shape), list(out_shape)
    lo_shape[-1] = split_width
    hi_shape[-1] = plan.N - split_width
    lo = ttnn.allocate_tensor_on_device(ttnn.Shape(lo_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device,
                                        memory_config)
    hi = ttnn.allocate_tensor_on_device(ttnn.Shape(hi_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device,
                                        split_memory_config)
    mesh_program = build_mesh_program(plan, input_tensor, weight, lo, hi, config)
    ttnn.generic_op([input_tensor, weight, lo, hi], mesh_program)
    return lo, hi
