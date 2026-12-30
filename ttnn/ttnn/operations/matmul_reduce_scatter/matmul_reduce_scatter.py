# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused row-parallel linear: every chip multiplies its K-slice, the group sums the G partials
(fp32 adds, bf16 on the wire) and each chip keeps its 1/G block of rows (scatter_dim -2) or columns (scatter_dim -1).

The operation is the native C++ ttnn.matmul_reduce_scatter (ttnn/cpp/ttnn/operations/matmul_reduce_scatter), which
checks this support contract and refuses inputs outside it with the same exceptions. This file keeps the contract
tables (INPUT_TAGGERS / SUPPORTED / EXCLUSIONS), validate() for checking the contract without dispatching,
PLAN_OVERRIDES (read by the C++ binding on every call) and the public entry point.
"""

from __future__ import annotations

from loguru import logger

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology

# Plan overrides for regime pinning and perf rounds: keys of the planner's PLAN_KEYS ("chunks", "landing" ("l1" /
# "dram"), "res_kt", "strip" ("col" / "row"), "kb", ...). Mutated in place by tests; the C++ binding reads it on every
# call and it is part of the program key.
PLAN_OVERRIDES: dict = {}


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
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
    "weight_dtype": [ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "cluster_axis": [1],
    "scatter_dim": [-1, -2],
    "topology": [Topology.Linear, Topology.Ring],
    "num_links": [2],
    "output_split": ["none", "split"],
    "output_buffer_type": [ttnn.BufferType.DRAM, ttnn.BufferType.L1],
    "split_buffer_type": [ttnn.BufferType.DRAM, ttnn.BufferType.L1, "none"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# helpers for validate(): group, links, fabric
# ---------------------------------------------------------------------------


def _canonical_scatter_dim(scatter_dim, rank):
    if isinstance(scatter_dim, int) and -rank <= scatter_dim < rank:
        return scatter_dim - rank if scatter_dim >= 0 else scatter_dim
    return scatter_dim


def _build_groups(mesh_shape, cluster_axis):
    rows, cols = mesh_shape
    if cluster_axis == 0:
        return [[(r, c) for r in range(rows)] for c in range(cols)]
    return [[(r, c) for c in range(cols)] for r in range(rows)]


def _group_hops(mesh_device, cluster_axis, ring):
    """Every directed hop (src node, dst node) the op's groups use."""
    groups = _build_groups(tuple(mesh_device.shape), cluster_axis)
    node = lambda c: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*c))
    hops = []
    for grp in groups:
        G = len(grp)
        for p in range(G):
            for q in (p + 1, p - 1):
                if ring:
                    q %= G
                if 0 <= q < G and q != p:
                    hops.append((node(grp[p]), node(grp[q])))
    return hops


def _discovered_links(mesh_device, cluster_axis, ring):
    hops = _group_hops(mesh_device, cluster_axis, ring)
    if not hops:
        return 0
    return min(len(ttnn.get_forwarding_link_indices(mesh_device, a, b)) for a, b in hops)


def _config_wraps(fabric_config, cluster_axis):
    F = ttnn.FabricConfig
    wraps = {getattr(F, "FABRIC_2D_TORUS_XY", None): (0, 1), getattr(F, "FABRIC_1D_RING", None): (0, 1)}
    if hasattr(F, "FABRIC_2D_TORUS_X"):
        wraps[F.FABRIC_2D_TORUS_X] = (1,)
    if hasattr(F, "FABRIC_2D_TORUS_Y"):
        wraps[F.FABRIC_2D_TORUS_Y] = (0,)
    return cluster_axis in wraps.get(fabric_config, ())


_WRAP_CONNECTABLE: dict = {}


def _wrap_hop_connectable(mesh_device, src, dst, link):
    """Whether a worker can be connected to the ring's wrap hop src -> dst (1D routing leaves the wrap link out of the
    connection setup's neighbours). Checked once per mesh with a scratch descriptor."""
    key = (id(mesh_device), int(src.mesh_id), int(src.chip_id), int(dst.mesh_id), int(dst.chip_id))
    if key not in _WRAP_CONNECTABLE:
        try:
            ttnn.setup_fabric_connection(mesh_device, src, dst, link, ttnn.ProgramDescriptor(), ttnn.CoreCoord(0, 0))
            ok = True
        except RuntimeError:
            ok = False
            logger.warning(
                f"matmul_reduce_scatter: topology=Ring under {ttnn.get_fabric_config(mesh_device)}: no worker can "
                f"connect to the wrap hop {src} -> {dst}; running the line schedule"
            )
        _WRAP_CONNECTABLE[key] = (mesh_device, ok)
    return _WRAP_CONNECTABLE[key][1]


def _uses_ring(mesh_device, cluster_axis, topology):
    """Ring schedule iff a Ring of >= 3 chips; raises ValueError when the cluster cannot carry the Ring."""
    G = tuple(mesh_device.shape)[cluster_axis]
    if topology != Topology.Ring or G < 3:
        return False
    cfg = ttnn.get_fabric_config(mesh_device)
    if not _config_wraps(cfg, cluster_axis):
        raise ValueError(
            f"matmul_reduce_scatter: topology=Ring along cluster_axis={cluster_axis} needs a fabric config that wraps "
            f"that axis (active: {cfg})"
        )
    groups = _build_groups(tuple(mesh_device.shape), cluster_axis)
    node = lambda c: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*c))
    for grp in groups:
        if not ttnn.get_forwarding_link_indices(mesh_device, node(grp[-1]), node(grp[0])):
            raise ValueError(
                f"matmul_reduce_scatter: topology=Ring along cluster_axis={cluster_axis}: no wrap link between "
                f"{grp[-1]} and {grp[0]}"
            )
    if cfg == getattr(ttnn.FabricConfig, "FABRIC_1D_RING", None):
        for grp in groups:
            for a, b in ((grp[-1], grp[0]), (grp[0], grp[-1])):
                links = ttnn.get_forwarding_link_indices(mesh_device, node(a), node(b))
                if not _wrap_hop_connectable(mesh_device, node(a), node(b), links[0]):
                    return False
    return True


def _check_group(mesh_device, cluster_axis):
    """G of the group along cluster_axis; a group the mesh cannot form is a caller error (ValueError)."""
    if cluster_axis not in (0, 1):
        raise ValueError(f"matmul_reduce_scatter: cluster_axis must be 0 or 1, got {cluster_axis}")
    G = tuple(mesh_device.shape)[cluster_axis]
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has size {G}; nothing to reduce")
    return G


def _resolve_links(mesh_device, cluster_axis, topology):
    """(ring, usable links on every hop of the group). Raises ValueError for what the live cluster cannot carry."""
    _check_group(mesh_device, cluster_axis)
    ring = _uses_ring(mesh_device, cluster_axis, topology)
    return ring, _discovered_links(mesh_device, cluster_axis, ring)


def _buffer_type(memory_config):
    return ttnn.BufferType.DRAM if memory_config is None else memory_config.buffer_type


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(
    input_tensor,
    weight,
    *,
    cluster_axis,
    scatter_dim=-2,
    topology=Topology.Linear,
    num_links=None,
    memory_config=None,
    split_width=None,
    split_memory_config=None,
):
    a_shape, w_shape = tuple(input_tensor.shape), tuple(weight.shape)
    if num_links is None:
        num_links = _resolve_links(input_tensor.device(), cluster_axis, topology)[1]
    axes = {
        "dtype": input_tensor.dtype,
        "weight_dtype": weight.dtype,
        "layout": input_tensor.layout,
        "cluster_axis": cluster_axis,
        "scatter_dim": _canonical_scatter_dim(scatter_dim, len(a_shape)),
        "topology": topology,
        "num_links": num_links,
        "output_split": "split" if split_width is not None else "none",
        "output_buffer_type": _buffer_type(memory_config),
        "split_buffer_type": (
            "none"
            if split_width is None
            else _buffer_type(split_memory_config if split_memory_config is not None else memory_config)
        ),
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((a_shape, w_shape), axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Public entry point: the registered C++ operation
# ---------------------------------------------------------------------------

matmul_reduce_scatter = ttnn.matmul_reduce_scatter
