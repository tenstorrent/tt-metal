# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter: fused row-parallel linear. Each device of a TP group (cluster_axis) holds A (..., M, K) and
W (K, N); chip p of the group gets block p of sum_g A_g @ W_g, rows (scatter_dim -2) or columns (-1). One
ttnn.generic_op dispatch per call (a MeshProgramDescriptor, one program per chip). Design: op_design.md."""

from __future__ import annotations

import os

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology

from .matmul_reduce_scatter_program_descriptor import (
    E,
    FLAG_WORDS,
    W,
    all_cores,
    strip_cells,
    place_ports,
    build_program,
    knob,
    make_plan,
)

# ---------------------------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape, inputs[1] = W shape: tile_aligned when M, K and N are all multiples of 32."""
    a_shape, w_shape = inputs[0], inputs[1]
    m, k, n = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if (m % 32 == 0 and k % 32 == 0 and n % 32 == 0) else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}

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

EXCLUSIONS = []


def _axes(
    input_tensor,
    weight,
    *,
    cluster_axis,
    scatter_dim,
    topology,
    num_links,
    memory_config,
    split_width,
    split_memory_config,
):
    out_bt = memory_config.buffer_type if memory_config is not None else ttnn.BufferType.DRAM
    if split_width is None:
        split_bt = "none"
    else:
        split_bt = split_memory_config.buffer_type if split_memory_config is not None else out_bt
    axes = {
        "dtype": input_tensor.dtype,
        "weight_dtype": weight.dtype,
        "layout": input_tensor.layout,
        "cluster_axis": cluster_axis,
        "scatter_dim": scatter_dim,
        "topology": topology,
        "num_links": num_links,
        "output_split": "none" if split_width is None else "split",
        "output_buffer_type": out_bt,
        "split_buffer_type": split_bt,
    }
    inputs = (tuple(input_tensor.shape), tuple(weight.shape))
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)
    return axes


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
    """Support contract: SUPPORTED per axis, then EXCLUSIONS. num_links=None means "all usable" (resolved against the
    cluster later) and is not refused here."""
    axes = _axes(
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
    for axis, allowed in SUPPORTED.items():
        if axis == "num_links" and axes[axis] is None:
            continue
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------------------------------------------
# Cluster
# ---------------------------------------------------------------------------------------------------------------

_SEM_CACHE = {}
_FLAGS_CACHE = {}
_LANDING_CACHE = {}


def _wraps(fabric_config, cluster_axis):
    fc = ttnn.FabricConfig
    if fabric_config in (fc.FABRIC_2D_TORUS_XY, fc.FABRIC_1D_RING):
        return True
    if fabric_config == fc.FABRIC_2D_TORUS_X:
        return cluster_axis == 1
    if fabric_config == fc.FABRIC_2D_TORUS_Y:
        return cluster_axis == 0
    return False


def _groups(mesh_device, cluster_axis):
    rows, cols = tuple(mesh_device.shape)
    if cluster_axis == 1:
        return [[(r, c) for c in range(cols)] for r in range(rows)]
    return [[(r, c) for r in range(rows)] for c in range(cols)]


def _resolve_cluster(mesh_device, cluster_axis, topology, num_links):
    """(G, ring, L, per-chip neighbours and links). Raises ValueError for requests the live cluster cannot satisfy."""
    groups = _groups(mesh_device, cluster_axis)
    G = len(groups[0])
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has {G} device(s); nothing to reduce")
    ring = topology == Topology.Ring and G > 2
    fabric_config = ttnn.get_fabric_config(mesh_device)
    if topology == Topology.Ring and G > 2 and not _wraps(fabric_config, cluster_axis):
        raise ValueError(
            f"matmul_reduce_scatter: Ring along cluster_axis={cluster_axis} needs a fabric config that "
            f"wraps it (got {fabric_config})"
        )
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    chips = {}
    min_links = None
    for grp in groups:
        for p, coord in enumerate(grp):
            peers, links = {}, {}
            for d, q in ((E, p + 1), (W, p - 1)):
                if ring:
                    q %= G
                if not 0 <= q < G:
                    peers[d], links[d] = None, []
                    continue
                peer = grp[q]
                ls = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(peer)))
                if not ls:
                    what = "wrap link" if ring and abs(q - p) != 1 else "link"
                    raise ValueError(f"matmul_reduce_scatter: no {what} from {coord} to {peer} under {fabric_config}")
                peers[d], links[d] = ttnn.MeshCoordinate(*peer), ls
                min_links = len(ls) if min_links is None else min(min_links, len(ls))
            chips[coord] = (p, peers, links)
    L = min_links if num_links is None else num_links
    if L <= 0 or L > min_links:
        raise ValueError(f"matmul_reduce_scatter: num_links={num_links} but only {min_links} usable link(s) per hop")
    return G, ring, L, chips


def _global_sems(mesh_device, cores, plan_key=None):
    # plan_key: a set is reused only by the plan that made it (another plan would start from the counts this
    # one leaves; the kernels zero the counters by subtracting what they expect)
    key = (id(mesh_device), tuple(sorted((c.x, c.y) for c in cores)), plan_key)
    if key not in _SEM_CACHE:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        sems = tuple(ttnn.create_global_semaphore(mesh_device, crs, 0) for _ in range(3))
        ttnn.synchronize_device(mesh_device)  # every counter is 0 on every chip before any chip increments a peer's
        _SEM_CACHE[key] = (mesh_device, sems)
    return tuple(int(ttnn.get_global_semaphore_address(s)) for s in _SEM_CACHE[key][1])


def _landing(mesh_device, pages, P):
    """DRAM landing pages of the "dram" transport mode (one per (piece, direction, core))."""
    key = (id(mesh_device), pages, P)
    if key not in _LANDING_CACHE:
        t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([pages, P * 1024]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
        )
        _LANDING_CACHE[key] = (mesh_device, t)
    return _LANDING_CACHE[key][1]


def _flags(mesh_device, cells):
    """The ports' hand-off flags: FLAG_WORDS zeroed uint32 per transport-strip cell, persistent (cached) and returned to
    0 by every call. A small L1 buffer: the same address on every core, under the CB region's ceiling."""
    key = (id(mesh_device), tuple(sorted((c.x, c.y) for c in cells)))
    if key not in _FLAGS_CACHE:
        import torch

        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cells])
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [1, FLAG_WORDS], ttnn.ShardOrientation.ROW_MAJOR),
        )
        t = ttnn.from_torch(
            torch.zeros(len(cells), FLAG_WORDS, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        ttnn.synchronize_device(mesh_device)
        _FLAGS_CACHE[key] = (mesh_device, t)
    return _FLAGS_CACHE[key][1]


_PLACEMENT_CACHE = {}


def _placement(plan, mesh_device, chips):
    key = (id(mesh_device), plan.strip, plan.gx, plan.gy, plan.L, plan.ring, tuple(sorted(chips)))
    if key not in _PLACEMENT_CACHE:
        _PLACEMENT_CACHE[key] = (mesh_device, place_ports(plan, mesh_device, chips))
    return _PLACEMENT_CACHE[key][1]


def _check_placement(mc, what):
    if mc is None:
        return
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or mc.buffer_type not in (
        ttnn.BufferType.DRAM,
        ttnn.BufferType.L1,
    ):
        raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM or L1 interleaved, got {mc}")


# ---------------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------------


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
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if len(a_shape) < 2 or len(a_shape) > 4 or any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be rank 2-4 with leading dims 1, got {a_shape}")
    if len(w_shape) != 2 or w_shape[0] != a_shape[-1]:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N) with K = A's K, got A {a_shape} W {w_shape}")
    for t, what in ((input_tensor, "A"), (weight, "W")):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved")
    _check_placement(memory_config, "memory_config")
    _check_placement(split_memory_config, "split_memory_config")
    out_mc = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    split_mc = split_memory_config if split_memory_config is not None else out_mc

    G, ring, L, chips = _resolve_cluster(mesh_device, cluster_axis, topology, num_links)
    M, K = a_shape[-2], a_shape[-1]
    N = w_shape[-1]
    sd = -1 if scatter_dim in (-1, len(a_shape) - 1) else -2
    scattered = N if sd == -1 else M
    if scattered % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: scattered extent {scattered} does not split into {G} tile blocks")
    out_rows, out_cols = (M, N // G) if sd == -1 else (M // G, N)
    if split_width is not None and (split_width % 32 or not 0 < split_width < out_cols):
        raise ValueError(
            f"matmul_reduce_scatter: split_width {split_width} is not a whole-tile width inside the "
            f"output width {out_cols}"
        )

    grid = mesh_device.compute_with_storage_grid_size()
    tA = int(input_tensor.buffer_aligned_page_size())
    tW = int(weight.buffer_aligned_page_size())
    out_tiles = (out_rows // 32) * (out_cols // 32)
    l1_reserved = 0
    for mc in {out_mc.buffer_type, split_mc.buffer_type} if split_width is not None else {out_mc.buffer_type}:
        if mc == ttnn.BufferType.L1:
            l1_reserved += 2 * (-(-out_tiles // (grid.x * grid.y))) * 2048 + 32 * 1024
    # The circular buffers must end below every L1 buffer already live on the cores (a caller's L1 tensors, this
    # op's cached global semaphores): what the lowest of them takes from the CB budget is reserved too.
    low = mesh_device.lowest_occupied_compute_l1_address()
    if low is not None:
        free = int(low) - int(ttnn.get_allocator_base_address(mesh_device, ttnn.BufferType.L1)) - 4096
        l1_reserved += max(0, knob("l1_budget") - free)
    if os.environ.get("MRS_L1_TRACE") == "1":
        print(f"[mrs-l1] lowest occupied L1 {low}, l1_reserved {l1_reserved}", flush=True)
    plan = make_plan(
        Mt=M // 32,
        Kt=K // 32,
        Nt=N // 32,
        G=G,
        ring=ring,
        L=L,
        scatter_dim=sd,
        gx=grid.x,
        gy=grid.y,
        tA=tA,
        tW=tW,
        l1_reserved=l1_reserved,
        max_payload=int(ttnn.get_tt_fabric_max_payload_size_bytes()),
    )

    sems = _global_sems(mesh_device, all_cores(plan), repr(plan))
    lead = a_shape[:-2]
    if split_width is None:
        outs = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape(lead + [out_rows, out_cols]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, out_mc
            )
        ]
        split_tiles = out_cols // 32
    else:
        outs = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape(lead + [out_rows, split_width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, out_mc
            ),
            ttnn.allocate_tensor_on_device(
                ttnn.Shape(lead + [out_rows, out_cols - split_width]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                mesh_device,
                split_mc,
            ),
        ]
        split_tiles = split_width // 32

    flags = _flags(mesh_device, strip_cells(plan))
    # the DRAM landing only in the "dram" mode; otherwise the flags stand in for its (unused) accessor
    landing = (
        _landing(mesh_device, plan.G * 2 * plan.C * 2 * plan.gm * plan.gn, plan.P) if plan.rx_mode == "dram" else flags
    )
    placement = _placement(plan, mesh_device, chips)

    cfg = compute_kernel_config
    compute_config = ttnn.ComputeConfigDescriptor()
    compute_config.math_fidelity = cfg.math_fidelity if cfg is not None else ttnn.MathFidelity.HiFi2
    compute_config.math_approx_mode = bool(cfg.math_approx_mode) if cfg is not None else False
    compute_config.fp32_dest_acc_en = True  # every cross-device add and the K accumulation in fp32
    compute_config.dst_full_sync_en = False

    mesh_desc = ttnn.MeshProgramDescriptor()
    for (r, c), (p, peers, links) in chips.items():
        coord = ttnn.MeshCoordinate(r, c)
        program = build_program(
            plan,
            mesh_device,
            p,
            coord,
            peers,
            links,
            input_tensor,
            weight,
            int(flags.buffer_address()),
            landing,
            outs,
            sems,
            compute_config,
            split_tiles,
            out_cols // 32,
            placement,
        )
        mesh_desc[ttnn.MeshCoordinateRange(coord, coord)] = program

    io = [input_tensor, weight, flags] + ([landing] if landing is not flags else [])
    ttnn.generic_op(io + outs, mesh_desc)
    return outs[0] if split_width is None else (outs[0], outs[1])
