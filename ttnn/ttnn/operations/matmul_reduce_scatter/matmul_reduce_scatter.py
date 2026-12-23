# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter: P = sum over the cluster_axis group of A[g] @ W[g], scattered by group position.

Native C++ TTNN device operation (ttnn.matmul_reduce_scatter).
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology


def tag_alignment(inputs, axes):
    """A (..., M, K) and W (K, N): every matmul dim a whole number of tiles."""
    a_shape, w_shape = inputs[0], inputs[1]
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if M % 32 == 0 and K % 32 == 0 and N % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
    "weight_dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "cluster_axis": [0, 1],
    "scatter_dim": [-2, -1],
    "topology": [Topology.Linear, Topology.Ring],
    "num_links": [1, 2],
}


EXCLUSIONS = []


_FABRIC_WRAPS = {
    "FABRIC_2D_TORUS_X": (1,),
    "FABRIC_2D_TORUS_Y": (0,),
    "FABRIC_2D_TORUS_XY": (0, 1),
    "FABRIC_1D_RING": (0, 1),
}


def _canon_scatter_dim(scatter_dim, rank):
    return scatter_dim - rank if scatter_dim >= 0 else scatter_dim


def _links_per_hop(mesh, cluster_axis, ring):
    rows, cols = tuple(mesh.shape)
    groups = (
        [[(r, c) for c in range(cols)] for r in range(rows)]
        if cluster_axis == 1
        else [[(r, c) for r in range(rows)] for c in range(cols)]
    )
    counts = []
    for grp in groups:
        G = len(grp)
        for s in range(G):
            for t in ((s + 1) % G, (s - 1) % G):
                if not ring and abs(t - s) != 1:
                    continue
                src = mesh.get_fabric_node_id(ttnn.MeshCoordinate(*grp[s]))
                dst = mesh.get_fabric_node_id(ttnn.MeshCoordinate(*grp[t]))
                counts.append(len(ttnn.get_forwarding_link_indices(mesh, src, dst)))
    return min(counts) if counts else 0


def validate(
    input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=Topology.Linear, num_links=None, memory_config=None
):
    """Caller errors (ValueError) first, then the support gate: SUPPORTED per axis, then EXCLUSIONS."""
    mesh = input_tensor.device()
    shape = tuple(mesh.shape)
    if cluster_axis not in (0, 1):
        raise ValueError(f"matmul_reduce_scatter: cluster_axis must be 0 or 1, got {cluster_axis}")
    G = shape[cluster_axis]
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has {G} device(s); nothing to reduce")
    a, w = tuple(input_tensor.shape), tuple(weight.shape)
    if len(a) < 2 or len(a) > 4 or any(d != 1 for d in a[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be (..., M, K) with leading dims 1, got {a}")
    if len(w) != 2 or w[0] != a[-1]:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N) with K = A's K, got A {a} W {w}")
    sd = _canon_scatter_dim(scatter_dim, len(a))
    if sd not in (-2, -1):
        raise ValueError(f"matmul_reduce_scatter: scatter_dim must be -2 or -1, got {scatter_dim}")
    extent = a[-2] if sd == -2 else w[-1]
    if extent % (32 * G):
        raise ValueError(
            f"matmul_reduce_scatter: scattered extent {extent} does not split into {G} tile-aligned blocks"
        )
    for name, t in (("input_tensor", input_tensor), ("weight", weight)):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {name} must be DRAM interleaved")
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: memory_config must be interleaved (sharded output is not supported)")
    ring = topology == Topology.Ring and G >= 3
    if ring:
        cfg = str(ttnn.get_fabric_config(mesh)).split(".")[-1]
        if cluster_axis not in _FABRIC_WRAPS.get(cfg, ()):
            raise ValueError(
                f"matmul_reduce_scatter: topology=Ring needs a fabric config that wraps cluster_axis={cluster_axis} "
                f"(active: {cfg})"
            )
    usable = _links_per_hop(mesh, cluster_axis, ring)
    if num_links is None:
        if usable < 1:
            raise ValueError("matmul_reduce_scatter: no usable fabric link on some hop of the group")
        links = usable
    else:
        if num_links <= 0 or num_links > usable:
            raise ValueError(
                f"matmul_reduce_scatter: num_links={num_links} must be in [1, {usable}] (usable links on every hop)"
            )
        links = num_links
    axes = {
        "dtype": input_tensor.dtype,
        "weight_dtype": weight.dtype,
        "layout": input_tensor.layout,
        "cluster_axis": cluster_axis,
        "scatter_dim": sd,
        "topology": topology,
        "num_links": links,
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((tuple(input_tensor.shape), tuple(weight.shape)), axes)
    if weight.layout != input_tensor.layout:
        axes["layout"] = weight.layout
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")
    return sd, links


def default_compute_kernel_config():
    """The config a call without compute_kernel_config runs: HiFi2, fp32 DEST (a floor), no approx, half sync."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
        dst_full_sync_en=False,
    )


matmul_reduce_scatter = ttnn.matmul_reduce_scatter
