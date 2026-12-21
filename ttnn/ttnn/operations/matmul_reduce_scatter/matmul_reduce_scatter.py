# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused matmul + SUM reduce-scatter over a ring of chips, one ttnn.generic_op per call.

Every chip p of a group of G chips along `cluster_axis` holds A_p (..., M, K) and W_p (K, N). The op computes
P = sum_g A_g @ W_g and leaves chip p the block p of P along `scatter_dim` (rows for -2). With `split_width` the
block is returned split by columns as (lo, hi): lo = columns [0, split_width) in `memory_config`, hi = the rest in
`split_memory_config`.

Design (op_design.md): a bidirectional ring. Each block is cut into two column halves, one per ring direction; the
matmul grid is split into two halves, one per direction, each a 2D multicast matmul. Every chip computes its
partials in transport order (the block whose chain starts here first, its own block last), adds what arrived from
the upstream chip in fp32 DEST and hands the bf16 sum to a port core (one per direction and link), which sends it
straight into the consuming core's L1 on the next chip. See matmul_reduce_scatter_program_descriptor.py.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .matmul_reduce_scatter_program_descriptor import create_mesh_program_descriptor, plan_for

# ttnn.operations loads every op package while ttnn itself is still importing (before ttnn.Topology is bound), so the
# registry reads the enum from the C++ module directly.
_Topology = ttnn._ttnn.operations.ccl.Topology

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape (..., M, K), inputs[1] = W shape (K, N): every one of M, K, N a whole number of tiles."""
    a_shape, w_shape = inputs[0], inputs[1]
    m, k, n = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if m % 32 == 0 and k % 32 == 0 and n % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}

# ---------------------------------------------------------------------------
# 2. SUPPORTED — the singleton values of this clone's TARGET (glm53_qkv_a_rows)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "weight_dtype": [ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "cluster_axis": [1],
    "scatter_dim": [-2],
    "topology": [_Topology.Ring],
    "num_links": [2],
    "output_split": ["split"],
    "output_buffer_type": [ttnn.BufferType.L1],
    "split_buffer_type": [ttnn.BufferType.DRAM],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — the single permitted combination is valid
# ---------------------------------------------------------------------------

EXCLUSIONS = []

# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def default_compute_kernel_config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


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


def validate(input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=_Topology.Linear, num_links=None,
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


# ---------------------------------------------------------------------------
# Caller errors: requests the live cluster cannot satisfy (ValueError, not a support refusal)
# ---------------------------------------------------------------------------

_TORUS_FOR_AXIS = {
    0: ("FABRIC_2D_TORUS_Y", "FABRIC_2D_TORUS_XY", "FABRIC_1D_RING"),
    1: ("FABRIC_2D_TORUS_X", "FABRIC_2D_TORUS_XY", "FABRIC_1D_RING"),
}


def _fabric_config_name(mesh_device):
    try:
        cfg = ttnn.get_fabric_config()
    except TypeError:
        cfg = ttnn.get_fabric_config(mesh_device)
    return str(cfg).rsplit(".", 1)[-1]


def _check_interleaved(mc, what):
    if mc is not None and mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"matmul_reduce_scatter: {what} must be interleaved (DRAM or L1), got {mc.memory_layout}")


def _check_call(input_tensor, weight, *, cluster_axis, scatter_dim, topology, memory_config, split_width,
                split_memory_config):
    mesh_device = input_tensor.device()
    shape = tuple(mesh_device.shape)
    if cluster_axis not in (0, 1) or shape[cluster_axis] < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has no group on mesh {shape}")
    G = shape[cluster_axis]
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if a_shape[-1] != w_shape[-2]:
        raise ValueError(f"matmul_reduce_scatter: K mismatch, A {a_shape} vs W {w_shape}")
    extent = a_shape[-2] if scatter_dim == -2 else w_shape[-1]
    if extent % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: scattered extent {extent} does not split into {G} tile blocks")
    if topology == _Topology.Ring:
        name = _fabric_config_name(mesh_device)
        if name not in _TORUS_FOR_AXIS[cluster_axis]:
            raise ValueError(f"matmul_reduce_scatter: a Ring along axis {cluster_axis} needs a torus fabric, got {name}")
    width = w_shape[-1] if scatter_dim == -2 else w_shape[-1] // G
    if split_width is not None and (split_width % 32 or not 0 < split_width < width):
        raise ValueError(f"matmul_reduce_scatter: split_width {split_width} is not a whole-tile width inside {width}")
    _check_interleaved(memory_config, "memory_config")
    _check_interleaved(split_memory_config, "split_memory_config")


# ---------------------------------------------------------------------------
# Per-mesh resources: two cross-chip counters (global semaphores) on the port cores
# ---------------------------------------------------------------------------

# Created once per (mesh, port cores) on the first call. Creating a global semaphore writes its initial value with a
# blocking write, so every chip holds 0 before any chip's first program can increment a neighbour's counter; that
# write is the op's only host synchronization, on the first call only (not traceable: trace after a warm-up call).
# Every call leaves both counters at 0. The handles live as long as the process (the op keeps the only reference).
_SEMAPHORES = {}


def _semaphores(mesh_device, port_cores):
    key = (id(mesh_device), tuple(sorted((c.x, c.y) for c in port_cores)))
    if key not in _SEMAPHORES:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in port_cores])
        sems = tuple(ttnn.create_global_semaphore(mesh_device, crs, 0) for _ in range(2))
        _SEMAPHORES[key] = (mesh_device, sems)
    ready, arrive = _SEMAPHORES[key][1]
    return int(ttnn.get_global_semaphore_address(ready)), int(ttnn.get_global_semaphore_address(arrive))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def matmul_reduce_scatter(
    input_tensor: ttnn.Tensor,
    weight: ttnn.Tensor,
    *,
    cluster_axis: int,
    scatter_dim: int = -2,
    topology=_Topology.Linear,
    num_links: int | None = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    memory_config: ttnn.MemoryConfig | None = None,
    split_width: int | None = None,
    split_memory_config: ttnn.MemoryConfig | None = None,
):
    validate(input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
             num_links=num_links, memory_config=memory_config, split_width=split_width,
             split_memory_config=split_memory_config)
    _check_call(input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
                memory_config=memory_config, split_width=split_width, split_memory_config=split_memory_config)
    mesh_device = input_tensor.device()
    cfg = compute_kernel_config or default_compute_kernel_config()
    # fp32 accumulation is the floor this op always runs at; the fidelity is the caller's (never lowered)
    math_fidelity = cfg.math_fidelity

    plan = plan_for(mesh_device, tuple(input_tensor.shape), tuple(weight.shape), cluster_axis=cluster_axis,
                    num_links=num_links, split_width=split_width)
    ready_addr, arrive_addr = _semaphores(mesh_device, plan.port_cores())

    lo_mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    hi_mc = split_memory_config or lo_mc
    rows = plan.M // plan.G
    lo = ttnn.allocate_tensor_on_device(
        ttnn.Shape([*list(input_tensor.shape)[:-2], rows, split_width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, lo_mc
    )
    hi = ttnn.allocate_tensor_on_device(
        ttnn.Shape([*list(input_tensor.shape)[:-2], rows, plan.N - split_width]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh_device,
        hi_mc,
    )
    desc = create_mesh_program_descriptor(
        mesh_device, plan, input_tensor, weight, lo, hi, ready_addr=ready_addr, arrive_addr=arrive_addr,
        math_fidelity=math_fidelity,
    )
    ttnn.generic_op([input_tensor, weight, lo, hi], desc)
    return lo, hi
