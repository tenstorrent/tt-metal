# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused matmul + SUM reduce-scatter over one mesh axis, one generic_op dispatch per call.

Each chip of the group holds A_p (..., M, K) and W_p (K, N); chip p returns column block p (scatter_dim=-1) of
sum_g A_g @ W_g. The matmul (2D multicast over the worker grid) produces the partials in the order a bidirectional
ring consumes them, and every chip adds its partial in fp32 as a block half passes on its way to the owner. See
op_design.md.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter_program_descriptor as mrs_pd

# ttnn.Topology is bound after ttnn imports its operation packages; take it from the binding module directly.
Topology = ttnn._ttnn.operations.ccl.Topology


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
    "scatter_dim": [-1],
    "topology": [Topology.Ring],
    "num_links": [2],
    "output_split": ["none"],
    "output_buffer_type": [ttnn.BufferType.DRAM],
    "split_buffer_type": ["none"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — SUPPORTED is a single cell, which is supported: nothing to exclude.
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
        "output_split": "split" if split_width is not None else "none",
        "output_buffer_type": first,
        "split_buffer_type": (split_memory_config.buffer_type if split_memory_config is not None else first)
        if split_width is not None
        else "none",
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((tuple(input_tensor.shape), tuple(weight.shape)), axes)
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
    """Support refusals (UnsupportedAxisValue / ExcludedCell) for cells outside SUPPORTED / inside EXCLUSIONS."""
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
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Caller errors (ValueError): requests the live cluster or the shapes cannot satisfy
# ---------------------------------------------------------------------------
_RING_CONFIGS_AXIS1 = ("FABRIC_2D_TORUS_X", "FABRIC_2D_TORUS_XY", "FABRIC_1D_RING")


def _check_call(mesh_device, input_tensor, weight, *, cluster_axis, scatter_dim, topology, num_links, memory_config):
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if len(a_shape) < 2 or len(a_shape) > 4 or any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be rank 2-4 with every leading dim 1, got {a_shape}")
    if len(w_shape) != 2 or w_shape[0] != a_shape[-1]:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N) with K = A's last dim, got A {a_shape} W {w_shape}")
    for t, what in ((input_tensor, "A"), (weight, "W")):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved")
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: the output must be interleaved (DRAM or L1), not sharded")
    rows, cols = tuple(mesh_device.shape)
    G = (rows, cols)[cluster_axis]
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has {G} device(s)")
    extent = w_shape[-1] if scatter_dim == -1 else a_shape[-2]
    if extent % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: the scattered extent {extent} does not split into {G} tile blocks")
    if topology == Topology.Ring:
        cfg = str(ttnn.get_fabric_config(mesh_device)).split(".")[-1]
        if cfg not in _RING_CONFIGS_AXIS1:
            raise ValueError(f"matmul_reduce_scatter: a Ring along cluster_axis={cluster_axis} needs a fabric config "
                             f"that wraps it, got {cfg}")
        last = (0, cols - 1) if cluster_axis == 1 else (rows - 1, 0)
        node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
        if not list(ttnn.get_forwarding_link_indices(mesh_device, node(last), node((0, 0)))):
            raise ValueError(f"matmul_reduce_scatter: no wrap link along cluster_axis={cluster_axis}")


# ---------------------------------------------------------------------------
# Per-mesh resources: cross-chip counters (global semaphores: created with a blocking write, so every chip holds 0
# before any chip's first call) and the ports' mailbox (intra-chip only; zeroed by a CQ-ordered write). They live as
# long as the mesh and keep the same addresses, so repeated calls and trace replays reuse them.
# ---------------------------------------------------------------------------
_RESOURCES = {}


def _resources(mesh_device):
    key = id(mesh_device)
    if key not in _RESOURCES:
        import torch

        grid = mesh_device.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        arrival = ttnn.create_global_semaphore(mesh_device, cores, 0)
        ready = ttnn.create_global_semaphore(mesh_device, cores, 0)
        n = grid.x * grid.y
        words = mrs_pd.MAILBOX_WORDS
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, (1, words), ttnn.ShardOrientation.ROW_MAJOR),
        )
        mailbox = ttnn.from_torch(
            torch.zeros((n, words), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=mem,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        _RESOURCES[key] = (mesh_device, arrival, ready, mailbox)
    _, arrival, ready, mailbox = _RESOURCES[key]
    return (
        int(ttnn.get_global_semaphore_address(arrival)),
        int(ttnn.get_global_semaphore_address(ready)),
        int(mailbox.buffer_address()),
    )


def default_compute_kernel_config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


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
    _check_call(
        mesh_device,
        input_tensor,
        weight,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=num_links,
        memory_config=memory_config,
    )
    config = compute_kernel_config or default_compute_kernel_config()
    # compute_kernel_config is a precision floor: the fidelity is honoured, fp32 DEST is always on.
    math_fidelity = config.math_fidelity
    a_shape, w_shape = tuple(input_tensor.shape), tuple(weight.shape)
    p = mrs_pd.plan(mesh_device, a_shape, w_shape, cluster_axis=cluster_axis, num_links=num_links)
    out_shape = list(a_shape[:-1]) + [w_shape[-1] // p["G"]]
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    arrival_addr, ready_addr, mailbox_addr = _resources(mesh_device)
    desc = mrs_pd.create_mesh_program_descriptor(
        mesh_device,
        input_tensor,
        weight,
        output,
        p,
        arrival_addr=arrival_addr,
        ready_addr=ready_addr,
        mailbox_addr=mailbox_addr,
        math_fidelity=math_fidelity,
    )
    return ttnn.generic_op([input_tensor, weight, output], desc)
