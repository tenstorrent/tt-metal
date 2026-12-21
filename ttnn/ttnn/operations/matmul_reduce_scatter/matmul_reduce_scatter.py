# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused matmul + SUM reduce-scatter over one mesh axis, as ONE ttnn.generic_op dispatch.

Every device holds A (..., M, K) and W (K, N); the group of G devices along cluster_axis sums the partials A @ W and
device p keeps block p of the scattered dim. Design: op_design.md (bidirectional ring, 2-D multicast matmul with A
resident, partial sums added in the matmul's fp32 DEST as they pass, landing in L1).
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

# ttnn.Topology is bound only after ttnn.operations has been imported (ttnn/__init__.py); take it from its source.
Topology = ttnn._ttnn.operations.ccl.Topology

from .matmul_reduce_scatter_program_descriptor import (
    create_mesh_program_descriptor,
    make_plan,
    matmul_core_range,
    port_core_list,
)

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape (..., M, K), inputs[1] = W shape (K, N): tile_aligned when M, K and N are multiples of 32."""
    a_shape, w_shape = inputs[0], inputs[1]
    m, k, n = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if m % 32 == 0 and k % 32 == 0 and n % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}

# ---------------------------------------------------------------------------
# 2. SUPPORTED — the singleton values of this clone's TARGET (deepseek_v3_o_proj on a 1x4 ring)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat8_b],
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
# 3. EXCLUSIONS — the single permitted combination is valid
# ---------------------------------------------------------------------------

EXCLUSIONS = []


def default_compute_kernel_config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


# ---------------------------------------------------------------------------
# Cluster discovery (host queries only; no device round trip)
# ---------------------------------------------------------------------------


def _node(mesh_device, coord):
    return mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))


def _groups(mesh_shape, cluster_axis):
    rows, cols = mesh_shape
    if cluster_axis == 1:
        return [[(r, c) for c in range(cols)] for r in range(rows)]
    return [[(r, c) for r in range(rows)] for c in range(cols)]


def _hop_links(mesh_device, src, dst):
    return list(ttnn.get_forwarding_link_indices(mesh_device, _node(mesh_device, src), _node(mesh_device, dst)))


def _usable_links(mesh_device, cluster_axis):
    """Fewest links over every ring hop (both directions) of every group along cluster_axis."""
    fewest = None
    for grp in _groups(tuple(mesh_device.shape), cluster_axis):
        G = len(grp)
        for p in range(G):
            for q in ((p + 1) % G, (p - 1) % G):
                if q == p:
                    continue
                n = len(_hop_links(mesh_device, grp[p], grp[q]))
                fewest = n if fewest is None else min(fewest, n)
    return fewest or 0


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _buffer_type(memory_config):
    return (memory_config or ttnn.DRAM_MEMORY_CONFIG).buffer_type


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
    """Support refusals (UnsupportedAxisValue / ExcludedCell) for cells outside SUPPORTED / inside EXCLUSIONS."""
    split = split_width is not None
    first = _buffer_type(memory_config)
    if num_links is None:
        try:
            num_links = _usable_links(input_tensor.device(), cluster_axis)
        except Exception:  # noqa: BLE001 — an axis the mesh does not have is a caller error, raised later
            num_links = None
    axes = {
        "dtype": input_tensor.dtype,
        "weight_dtype": weight.dtype,
        "layout": input_tensor.layout,
        "cluster_axis": cluster_axis,
        "scatter_dim": scatter_dim,
        "topology": topology,
        "num_links": num_links,
        "output_split": "split" if split else "none",
        "output_buffer_type": first,
        "split_buffer_type": (_buffer_type(split_memory_config) if split_memory_config is not None else first)
        if split
        else "none",
    }
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger((tuple(input_tensor.shape), tuple(weight.shape)), axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Caller errors (a request the live cluster cannot satisfy): ValueError
# ---------------------------------------------------------------------------



def _fabric_wraps(fabric_config, cluster_axis):
    fc = ttnn.FabricConfig
    if fabric_config in (fc.FABRIC_2D_TORUS_XY, fc.FABRIC_1D_RING):
        return True
    if fabric_config == fc.FABRIC_2D_TORUS_X:
        return cluster_axis == 1
    if fabric_config == fc.FABRIC_2D_TORUS_Y:
        return cluster_axis == 0
    return False


def _check_interleaved_dram(t, what):
    mc = t.memory_config()
    if t.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"matmul_reduce_scatter: {what} must be TILE layout")
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved, got {mc}")


def _caller_checks(mesh_device, a, w, cluster_axis, scatter_dim, topology, num_links, memory_config):
    a_shape, w_shape = list(a.shape), list(w.shape)
    if len(a_shape) < 2 or any(d != 1 for d in a_shape[:-2]) or len(w_shape) != 2:
        raise ValueError(f"matmul_reduce_scatter: A must be (..1, M, K), W (K, N); got {a_shape}, {w_shape}")
    if a_shape[-1] != w_shape[0]:
        raise ValueError(f"matmul_reduce_scatter: K mismatch {a_shape[-1]} vs {w_shape[0]}")
    _check_interleaved_dram(a, "input_tensor")
    _check_interleaved_dram(w, "weight")
    mesh_shape = tuple(mesh_device.shape)
    if cluster_axis not in (0, 1):
        raise ValueError(f"matmul_reduce_scatter: cluster_axis {cluster_axis} must be 0 or 1")
    G = mesh_shape[cluster_axis]
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis {cluster_axis} has {G} device(s)")
    extent = a_shape[-2] if scatter_dim == -2 else w_shape[-1]
    if extent % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: scattered extent {extent} does not split into {G} tile blocks")
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: the output placement must be interleaved (DRAM or L1)")
    if topology == Topology.Ring:
        if not _fabric_wraps(ttnn.get_fabric_config(mesh_device), cluster_axis):
            raise ValueError(
                f"matmul_reduce_scatter: a Ring along cluster_axis {cluster_axis} needs a fabric config that wraps it"
            )
    links = _usable_links(mesh_device, cluster_axis)
    if num_links is not None and num_links > links:
        raise ValueError(f"matmul_reduce_scatter: num_links={num_links} but only {links} usable link(s) per hop")
    return G, (num_links if num_links is not None else links)


# ---------------------------------------------------------------------------
# Per-mesh caches: plan, ring map, landing / staging buffers, global semaphores (created once; their blocking
# initial write means no host synchronize is needed before the first call increments a neighbour's counter)
# ---------------------------------------------------------------------------

_CACHE = {}


def _resources(mesh_device, a, w, cluster_axis, num_links):
    grid = mesh_device.compute_with_storage_grid_size()
    Mt, Kt, Nt = a.shape[-2] // 32, a.shape[-1] // 32, w.shape[-1] // 32
    G = tuple(mesh_device.shape)[cluster_axis]
    key = (id(mesh_device), grid.x, grid.y, Mt, Kt, Nt, G, cluster_axis, num_links)
    if key in _CACHE:
        return _CACHE[key][1]
    plan = make_plan(grid, Mt, Kt, Nt, G, num_links,
                     dram_banks=int(ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM).num_banks))
    chips = {}
    for grp in _groups(tuple(mesh_device.shape), cluster_axis):
        for s, coord in enumerate(grp):
            peer = {0: grp[(s + 1) % G], 1: grp[(s - 1) % G]}
            links = {}
            for d in (0, 1):
                hop = _hop_links(mesh_device, coord, peer[d])
                if len(hop) < num_links:
                    raise ValueError(
                        f"matmul_reduce_scatter: {coord} -> {peer[d]} has {len(hop)} usable link(s), {num_links} requested"
                    )
                links[d] = hop[:num_links]
            chips[coord] = {"s": s, "peer": peer, "links": links}
    mm = matmul_core_range(plan)
    ncores = plan.C * plan.R

    def sharded(tiles_per_core):
        spec = ttnn.ShardSpec(mm, [tiles_per_core * 32, 32], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, ncores * tiles_per_core * 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, mc
        )

    landing = sharded(plan.n_land * plan.item_tiles)
    staging = sharded(plan.out_slots * plan.item_tiles)
    ports = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in port_core_list(plan)])
    sems = (
        ttnn.create_global_semaphore(mesh_device, mm, 0),  # arrivals travelling East
        ttnn.create_global_semaphore(mesh_device, mm, 0),  # arrivals travelling West
        ttnn.create_global_semaphore(mesh_device, ports, 0),  # ready fence
    )
    res = {"plan": plan, "chips": chips, "landing": landing, "staging": staging, "sems": sems}
    _CACHE[key] = (mesh_device, res)  # keeps the mesh, the buffers and the semaphore handles alive
    return res


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def matmul_reduce_scatter(
    input_tensor: ttnn.Tensor,
    weight: ttnn.Tensor,
    *,
    cluster_axis: int,
    scatter_dim: int = -2,
    topology: ttnn.Topology = Topology.Linear,
    num_links: int | None = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    memory_config: ttnn.MemoryConfig | None = None,
    split_width: int | None = None,
    split_memory_config: ttnn.MemoryConfig | None = None,
):
    validate(
        input_tensor,
        weight,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=num_links,
        memory_config=memory_config,
        split_width=split_width,
        split_memory_config=split_memory_config,
    )
    mesh_device = input_tensor.device()
    G, links = _caller_checks(
        mesh_device, input_tensor, weight, cluster_axis, scatter_dim, topology, num_links, memory_config
    )
    cfg = compute_kernel_config or default_compute_kernel_config()
    # fp32_dest_acc_en is a precision floor: the cross-chip adds always accumulate in fp32 DEST.
    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=cfg.math_fidelity, fp32_dest_acc_en=True, math_approx_mode=False
    )
    res = _resources(mesh_device, input_tensor, weight, cluster_axis, links)
    a_shape = list(input_tensor.shape)
    out_shape = [*a_shape[:-1], weight.shape[-1] // G]
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    sems = tuple(int(ttnn.get_global_semaphore_address(s)) for s in res["sems"])
    desc = create_mesh_program_descriptor(
        mesh_device,
        input_tensor,
        weight,
        output,
        res["landing"],
        res["staging"],
        sems,
        res["chips"],
        res["plan"],
        compute_config,
    )
    return ttnn.generic_op([input_tensor, weight, res["landing"], res["staging"], output], desc)
