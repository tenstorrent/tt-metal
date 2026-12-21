# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused matmul + SUM reduce-scatter over one mesh axis (one ttnn.generic_op dispatch).

Per device (r, c) of a group of G devices along `cluster_axis` (position p): A[g] (..., M, K) and W[g] (K, N);
P = sum_g A[g] @ W[g]; scatter_dim -1 leaves out[p] = P[..., p N/G : (p + 1) N/G] (bf16, TILE).

Design: op_design.md. A 2D multicast matmul (110 cores) produces the product one column unit at a time in ring
transport order; 4 port cores (2 links x 2 directions) relay each half-block around the ring, adding each chip's
partial in fp32 DEST on the way, and the owner stores its block.
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology

from .matmul_reduce_scatter_program_descriptor import create_mesh_program_descriptor, landing_mode, plan, scratch


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape (..., M, K), inputs[1] = W shape (K, N): every matmul dim a whole number of tiles."""
    a_shape, w_shape = inputs[0], inputs[1]
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if M % 32 == 0 and K % 32 == 0 and N % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}

# ---------------------------------------------------------------------------
# 2. SUPPORTED — the one production cell of this run (feature_spec.py TARGET)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "weight_dtype": [ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "cluster_axis": [1],
    "scatter_dim": [-1],
    "topology": [Topology.Ring],
    "num_links": [2],
    "output_split": ["none"],
    "output_buffer_type": [ttnn.BufferType.DRAM],
    "split_buffer_type": ["none"],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none: the single cell of SUPPORTED is valid
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _axes(input_tensor, weight, *, cluster_axis, scatter_dim, topology, num_links, memory_config, split_width,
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
        "split_buffer_type": (
            (split_memory_config.buffer_type if split_memory_config is not None else first) if split_width else "none"
        ),
    }
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger((tuple(input_tensor.shape), tuple(weight.shape)), axes)
    return axes


def validate(input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=Topology.Linear, num_links=None,
             memory_config=None, split_width=None, split_memory_config=None):
    axes = _axes(input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
                 num_links=num_links, memory_config=memory_config, split_width=split_width,
                 split_memory_config=split_memory_config)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Caller errors (ValueError): requests the live cluster or the tensors cannot satisfy
# ---------------------------------------------------------------------------

_WRAPS = {
    1: {"FABRIC_2D_TORUS_X", "FABRIC_2D_TORUS_XY", "FABRIC_1D_RING"},
    0: {"FABRIC_2D_TORUS_Y", "FABRIC_2D_TORUS_XY", "FABRIC_1D_RING"},
}


def _check_call(input_tensor, weight, mesh_device, *, cluster_axis, scatter_dim, topology, num_links, memory_config,
                split_width):
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if not 2 <= len(a_shape) <= 4 or any(v != 1 for v in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be rank 2-4 with leading dims 1, got {a_shape}")
    if len(w_shape) != 2 or a_shape[-1] != w_shape[0]:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N) with K = A[-1]; got A {a_shape}, W {w_shape}")
    for t, what in ((input_tensor, "input"), (weight, "weight")):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved, got {mc}")
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"matmul_reduce_scatter: output placement must be interleaved, got {memory_config}")
    if cluster_axis not in (0, 1):
        raise ValueError(f"matmul_reduce_scatter: cluster_axis must be 0 or 1, got {cluster_axis}")
    G = tuple(mesh_device.shape)[cluster_axis]
    extent = a_shape[-2] if scatter_dim == -2 else w_shape[-1]
    if extent % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: scattered extent {extent} does not split into {G} tile blocks")
    if split_width is not None:
        width = w_shape[-1] if scatter_dim == -2 else w_shape[-1] // G
        if split_width % 32 or not 0 < split_width < width:
            raise ValueError(f"matmul_reduce_scatter: split_width {split_width} is not a whole-tile width inside {width}")
    if num_links is not None and num_links <= 0:
        raise ValueError(f"matmul_reduce_scatter: num_links must be > 0, got {num_links}")
    fabric = str(ttnn.get_fabric_config(mesh_device)).rsplit(".", 1)[-1]
    if topology == Topology.Ring and fabric not in _WRAPS[cluster_axis]:
        raise ValueError(f"matmul_reduce_scatter: Ring along axis {cluster_axis} needs a fabric config that wraps it, "
                         f"got {fabric}")


def _discovered_links(mesh_device, cluster_axis):
    rows, cols = tuple(mesh_device.shape)
    node = lambda rc: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*rc))
    G = (rows, cols)[cluster_axis]
    counts = []
    for r in range(rows):
        for c in range(cols):
            nxt = (r, (c + 1) % G) if cluster_axis == 1 else ((r + 1) % G, c)
            counts.append(len(ttnn.get_forwarding_link_indices(mesh_device, node((r, c)), node(nxt))))
    return min(counts)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def matmul_reduce_scatter(
    input_tensor: ttnn.Tensor,
    weight: ttnn.Tensor,
    *,
    cluster_axis: int,
    scatter_dim: int = -2,
    topology=Topology.Linear,
    num_links: int | None = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    memory_config: ttnn.MemoryConfig | None = None,
    split_width: int | None = None,
    split_memory_config: ttnn.MemoryConfig | None = None,
):
    validate(input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
             num_links=num_links, memory_config=memory_config, split_width=split_width,
             split_memory_config=split_memory_config)
    mesh_device = input_tensor.device()
    _check_call(input_tensor, weight, mesh_device, cluster_axis=cluster_axis, scatter_dim=scatter_dim,
                topology=topology, num_links=num_links, memory_config=memory_config, split_width=split_width)
    links = num_links if num_links is not None else _discovered_links(mesh_device, cluster_axis)
    # compute_kernel_config is a precision floor: its fidelity is used, fp32 DEST accumulation is always on.
    fidelity = getattr(compute_kernel_config, "math_fidelity", None) or ttnn.MathFidelity.HiFi2

    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    p = plan(mesh_device, cluster_axis=cluster_axis, num_links=links, M=M, K=K, N=N)
    buffers = scratch(mesh_device, p)
    out_shape = a_shape[:-1] + [N // p["G"]]
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
    )
    l1_landing, strip_depth = landing_mode(mesh_device, p)  # after every allocation of this call
    desc = create_mesh_program_descriptor(mesh_device, input_tensor, weight, output, p, buffers, math_fidelity=fidelity,
                                          l1_landing=l1_landing, strip_depth=strip_depth)
    io = [input_tensor, weight, buffers["partial"], buffers["flags"], buffers["lflags"], output]
    if not l1_landing:
        io.insert(4, buffers["landing"])
    return ttnn.generic_op(io, desc)
