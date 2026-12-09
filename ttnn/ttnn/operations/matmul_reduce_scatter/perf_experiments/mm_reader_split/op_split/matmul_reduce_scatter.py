# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused multi-device matmul + reduce-scatter (SUM) over one mesh axis, one generic_op.

Every device (r, c) holds A[r, c] (..., M, K) and W[r, c] (K, N). With G devices in a group along cluster_axis and the
device at group position p:  P = sum_g A[g] @ W[g];  out[p] = block p of P along scatter_dim.

Design: op_design.md (a bidirectional ring reduce-scatter fused with a 2D multicast matmul; the Line schedule for
topology=Linear).
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .matmul_reduce_scatter_program_descriptor import build_plan, create_mesh_program_descriptor

TILE = 32
# ttnn auto-imports op packages before it binds ttnn.Topology: take the enum from its C++ module
Topology = ttnn._ttnn.operations.ccl.Topology


# ---------------------------------------------------------------------------------------------------------------------
# Registry model
# ---------------------------------------------------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs = (A shape, W shape): tile_aligned iff M, K and N are all multiples of 32."""
    a_shape, w_shape = inputs[0], inputs[1]
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if (M % TILE == 0 and K % TILE == 0 and N % TILE == 0) else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
    "weight_dtype": [ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "cluster_axis": [1],
    "scatter_dim": [-2, -1],
    "topology": [Topology.Linear, Topology.Ring],
    "num_links": [2],
}

EXCLUSIONS = []


def default_compute_kernel_config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _canonical_scatter_dim(scatter_dim, rank):
    return scatter_dim - rank if scatter_dim >= 0 else scatter_dim


def _groups_axis_size(mesh_device, cluster_axis):
    return tuple(mesh_device.shape)[cluster_axis]


def _hop_links(mesh_device, cluster_axis, ring):
    """{(coord, neighbour coord): [link indices]} for every hop the schedule uses."""
    rows, cols = tuple(mesh_device.shape)
    G = (rows, cols)[cluster_axis]
    node = lambda rc: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*rc))
    hops = {}
    for r in range(rows):
        for c in range(cols):
            p = (r, c)[cluster_axis]
            for d in (1, -1):
                q = p + d
                if ring:
                    q %= G
                elif not 0 <= q < G:
                    continue
                nb = (r, q) if cluster_axis == 1 else (q, c)
                hops[((r, c), nb)] = list(ttnn.get_forwarding_link_indices(mesh_device, node((r, c)), node(nb)))
    return hops


def _config_wraps(cluster_axis):
    fc = ttnn.get_fabric_config()
    F = ttnn.FabricConfig
    if fc in (F.FABRIC_2D_TORUS_XY, F.FABRIC_1D_RING):
        return True
    if fc == F.FABRIC_2D_TORUS_X:
        return cluster_axis == 1
    if fc == F.FABRIC_2D_TORUS_Y:
        return cluster_axis == 0
    return False


def _resolve_num_links(mesh_device, cluster_axis, topology, num_links):
    if num_links is not None:
        return num_links
    try:
        ring = topology == Topology.Ring and _groups_axis_size(mesh_device, cluster_axis) >= 3
        hops = _hop_links(mesh_device, cluster_axis, ring)
        return min(len(v) for v in hops.values()) if hops else 1
    except Exception:  # noqa: BLE001 — discovery failure: leave the value to the caller-error checks
        return num_links


def validate(
    input_tensor,
    weight,
    *,
    cluster_axis,
    scatter_dim=-2,
    topology=Topology.Linear,
    num_links=None,
    compute_kernel_config=None,
    memory_config=None,
):
    """Registry gate: SUPPORTED per axis, then EXCLUSIONS (support refusals); then caller errors (ValueError)."""
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    mesh_device = input_tensor.device()
    axes = {
        "dtype": input_tensor.dtype,
        "weight_dtype": weight.dtype,
        "layout": input_tensor.layout if input_tensor.layout == weight.layout else weight.layout,
        "cluster_axis": cluster_axis,
        "scatter_dim": _canonical_scatter_dim(scatter_dim, len(a_shape)),
        "topology": topology,
        "num_links": _resolve_num_links(mesh_device, cluster_axis, topology, num_links),
    }
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger((a_shape, w_shape), axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: excluded cell {exc}")
    _caller_contract(
        input_tensor, weight, cluster_axis, axes["scatter_dim"], topology, axes["num_links"], memory_config
    )
    return axes


def _caller_contract(a, w, cluster_axis, scatter_dim, topology, num_links, memory_config):
    a_shape, w_shape = list(a.shape), list(w.shape)
    mesh_device = a.device()
    mesh_shape = tuple(mesh_device.shape)
    if cluster_axis not in (0, 1):
        raise ValueError(f"matmul_reduce_scatter: cluster_axis must be 0 or 1, got {cluster_axis}")
    if not 2 <= len(a_shape) <= 4 or any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be rank 2-4 with leading dims 1, got {a_shape}")
    if len(w_shape) != 2 or w_shape[0] != a_shape[-1]:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N) with K = A's K, got A {a_shape} W {w_shape}")
    for name, t in (("input_tensor", a), ("weight", w)):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {name} must be DRAM interleaved")
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: memory_config must be interleaved")
    if scatter_dim not in (-2, -1):
        raise ValueError(f"matmul_reduce_scatter: scatter_dim must be -2 or -1, got {scatter_dim}")
    G = mesh_shape[cluster_axis]
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has {G} device(s); nothing to reduce")
    extent = a_shape[-2] if scatter_dim == -2 else w_shape[-1]
    if extent % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: scattered extent {extent} does not split into {G} tile blocks")
    ring = topology == Topology.Ring and G >= 3
    if topology == Topology.Ring and not _config_wraps(cluster_axis):
        raise ValueError(
            f"matmul_reduce_scatter: Ring along cluster_axis={cluster_axis} needs a fabric config that wraps it "
            f"(got {ttnn.get_fabric_config()})"
        )
    if not isinstance(num_links, int) or num_links < 1:
        raise ValueError(f"matmul_reduce_scatter: num_links must be a positive int, got {num_links}")
    hops = _hop_links(mesh_device, cluster_axis, ring)
    for (src, dst), links in hops.items():
        if len(links) < num_links:
            raise ValueError(
                f"matmul_reduce_scatter: hop {src} -> {dst} has {len(links)} usable link(s), {num_links} requested "
                f"(topology={topology}, fabric={ttnn.get_fabric_config()})"
            )


# ---------------------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------------------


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
) -> ttnn.Tensor:
    axes = validate(
        input_tensor,
        weight,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=num_links,
        compute_kernel_config=compute_kernel_config,
        memory_config=memory_config,
    )
    if compute_kernel_config is None:
        compute_kernel_config = default_compute_kernel_config()
    mesh_device = input_tensor.device()
    sd = axes["scatter_dim"]
    L = axes["num_links"]
    G = tuple(mesh_device.shape)[cluster_axis]
    ring = topology == Topology.Ring and G >= 3
    geo = build_plan(
        mesh_device,
        input_tensor,
        weight,
        cluster_axis=cluster_axis,
        scatter_dim=sd,
        topology=topology,
        num_links=L,
        ring=ring,
    )
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    out_shape = a_shape[:-1] + [w_shape[-1]]
    out_shape[sd] //= G
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    hops = _hop_links(mesh_device, cluster_axis, ring)

    def scratch_factory(pages):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([pages * TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
        )

    mesh_program, scratch = create_mesh_program_descriptor(
        input_tensor, weight, out, scratch_factory, geo, compute_kernel_config, lambda a, b: hops[(a, b)]
    )
    return ttnn.generic_op([input_tensor, weight, scratch, out], mesh_program)
