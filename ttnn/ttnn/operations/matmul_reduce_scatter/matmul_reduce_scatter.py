# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused matmul + SUM reduce-scatter over one mesh axis, as ONE ttnn.generic_op dispatch.

Every device holds A (..., M, K) and W (K, N); with G devices on `cluster_axis` and this device at position p:
    P = sum_g A_g @ W_g;  scatter_dim=-1: out_p = P[..., p*N/G:(p+1)*N/G].
See op_design.md for the design (2D-multicast matmul, stripes in ring transport order, partials landed in the
neighbour's L1 through port cores, fp32 adds in DEST).
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

# ttnn.Topology is bound after ttnn.operations is imported (ttnn/__init__.py), so take it from its source
Topology = ttnn._ttnn.operations.ccl.Topology

from .matmul_reduce_scatter_program_descriptor import create_mesh_program_descriptor, debug_partial, get_plan, get_resources


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape, inputs[1] = W shape: "tile_aligned" when M, K and N are all multiples of 32."""
    a_shape, w_shape = inputs[0], inputs[1]
    m, k, n = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if (m % 32 == 0 and k % 32 == 0 and n % 32 == 0) else "non_aligned"


INPUT_TAGGERS = {"alignment": tag_alignment}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — the single TARGET cell of this clone (glm53_dense_ffn_down)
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
# 3. EXCLUSIONS — none: the one permitted combination is valid
# ---------------------------------------------------------------------------

EXCLUSIONS = []


def default_compute_kernel_config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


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
        "split_buffer_type": (split_memory_config.buffer_type if split_memory_config is not None else first)
        if split_width
        else "none",
    }
    inputs = (tuple(input_tensor.shape), tuple(weight.shape))
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)
    return axes


def validate(input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=Topology.Linear, num_links=None,
             memory_config=None, split_width=None, split_memory_config=None, **_):
    axes = _axes(input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
                 num_links=num_links, memory_config=memory_config, split_width=split_width,
                 split_memory_config=split_memory_config)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Caller errors (the live cluster cannot satisfy the request): ValueError
# ---------------------------------------------------------------------------

_TORUS = {
    0: ("FABRIC_2D_TORUS_Y", "FABRIC_2D_TORUS_XY", "FABRIC_1D_RING"),
    1: ("FABRIC_2D_TORUS_X", "FABRIC_2D_TORUS_XY", "FABRIC_1D_RING"),
}


def _check_call(input_tensor, weight, *, cluster_axis, scatter_dim, topology, num_links, memory_config, split_width):
    mesh_device = input_tensor.device()
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if len(a_shape) < 2 or len(w_shape) != 2 or a_shape[-1] != w_shape[0]:
        raise ValueError(f"matmul_reduce_scatter: A {a_shape} and W {w_shape} do not form A @ W")
    if any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: leading dims of A {a_shape} must be 1")
    for t, what in ((input_tensor, "input_tensor"), (weight, "weight")):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved")
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: the output must be interleaved (sharded placements are not valid)")
    mesh_shape = tuple(mesh_device.shape)
    G = mesh_shape[cluster_axis]
    extent = a_shape[-2] if scatter_dim == -2 else w_shape[-1]
    if extent % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: scattered extent {extent} does not split into {G} tile blocks")
    if split_width is not None:
        width = w_shape[-1] // G if scatter_dim == -1 else w_shape[-1]
        if split_width % 32 or not 0 < split_width < width:
            raise ValueError(f"matmul_reduce_scatter: split_width {split_width} is not a whole-tile width inside {width}")
    fabric = str(ttnn.get_fabric_config(mesh_device)).rsplit(".", 1)[-1]
    if topology == Topology.Ring and fabric not in _TORUS[cluster_axis]:
        raise ValueError(f"matmul_reduce_scatter: a Ring along axis {cluster_axis} needs a torus fabric, got {fabric}")
    # discovered links along the ring (including the wrap hop)
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    usable = None
    for r in range(mesh_shape[0]):
        for c in range(mesh_shape[1]):
            coord = (r, c)
            p = coord[cluster_axis]
            for step in (1, -1):
                peer = list(coord)
                peer[cluster_axis] = (p + step) % G
                links = ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(tuple(peer)))
                usable = len(links) if usable is None else min(usable, len(links))
    if not usable:
        raise ValueError(f"matmul_reduce_scatter: no wrap link for a Ring along axis {cluster_axis}")
    links = usable if num_links is None else num_links
    if links > usable:
        raise ValueError(f"matmul_reduce_scatter: num_links={num_links} above the {usable} usable link(s) per hop")
    return links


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
    links = _check_call(input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
                        num_links=num_links, memory_config=memory_config, split_width=split_width)
    cfg = compute_kernel_config or default_compute_kernel_config()
    mesh_device = input_tensor.device()
    a_shape, w_shape = tuple(input_tensor.shape), tuple(weight.shape)
    G = tuple(mesh_device.shape)[cluster_axis]
    plan = get_plan(mesh_device, a_shape, w_shape, cluster_axis=cluster_axis, num_links=links)
    res = get_resources(mesh_device, plan)
    M, N = a_shape[-2], w_shape[-1]
    out_shape = [*a_shape[:-1], N if debug_partial() else N // G]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    desc = create_mesh_program_descriptor(mesh_device, plan, res, input_tensor, weight, out,
                                          cluster_axis=cluster_axis, math_fidelity=cfg.math_fidelity)
    return ttnn.generic_op([input_tensor, weight, out], desc)
