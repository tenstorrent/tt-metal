# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused matmul + reduce-scatter (SUM) over one mesh axis, as ONE ttnn.generic_op.

Each device (r, c) holds A[r, c] (..., M, K) and W[r, c] (K, N). With G devices in a group along cluster_axis and
the device at group position p: P = sum_g A[g] @ W[g]; scatter_dim -2 gives device p rows [p M/G, (p+1) M/G) of P.

Built for the mimo_v26_flash_o_proj call (op_design.md): a bidirectional ring reduce-scatter whose partials are
produced by a 2D-multicast matmul in transport order, land in the next chip's L1 and are summed in fp32 DEST.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from . import matmul_reduce_scatter_program_descriptor as pd

# ttnn.operations imports every op package while ttnn itself is still initializing (before ttnn.Topology exists):
# module-level names come from ttnn._ttnn.
_Topology = ttnn._ttnn.operations.ccl.Topology


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape (..., M, K), inputs[1] = W shape (K, N)."""
    a_shape, w_shape = inputs[0], inputs[1]
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if (M % 32 == 0 and K % 32 == 0 and N % 32 == 0) else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — the singleton values of TARGET (feature_spec.py)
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
    "output_split": ["none"],
    "output_buffer_type": [ttnn.BufferType.DRAM],
    "split_buffer_type": ["none"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none: the single permitted combination is valid.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


def default_compute_kernel_config():
    """The op's default: HiFi2, fp32 DEST accumulation."""
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _axes(input_tensor, weight, cluster_axis, scatter_dim, topology, num_links, memory_config, split_width,
          split_memory_config):
    first = (memory_config or ttnn.DRAM_MEMORY_CONFIG).buffer_type
    split = split_width is not None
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
        "split_buffer_type": (split_memory_config.buffer_type if split_memory_config is not None else first)
        if split
        else "none",
    }
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger((tuple(input_tensor.shape), tuple(weight.shape)), axes)
    return axes


def validate(input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=_Topology.Linear, num_links=None,
             memory_config=None, split_width=None, split_memory_config=None, **_):
    axes = _axes(input_tensor, weight, cluster_axis, scatter_dim, topology, num_links, memory_config, split_width,
                 split_memory_config)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination: {exc}")


# ---------------------------------------------------------------------------
# Caller errors (ValueError): what the live cluster or the tensors cannot satisfy
# ---------------------------------------------------------------------------

def _wraps(cluster_axis):
    """Fabric configs whose routing wraps `cluster_axis` (TORUS_Y wraps axis 0, TORUS_X axis 1)."""
    fc = ttnn.FabricConfig
    torus = fc.FABRIC_2D_TORUS_Y if cluster_axis == 0 else fc.FABRIC_2D_TORUS_X
    return (torus, fc.FABRIC_2D_TORUS_XY, fc.FABRIC_1D_RING)


def _check_tensor(t, what):
    mc = t.memory_config()
    if t.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"matmul_reduce_scatter: {what} must be TILE layout")
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved")


def _groups(mesh_shape, cluster_axis):
    rows, cols = mesh_shape
    if cluster_axis == 1:
        return [[(r, c) for c in range(cols)] for r in range(rows)]
    return [[(r, c) for r in range(rows)] for c in range(cols)]


def _check_call(input_tensor, weight, cluster_axis, scatter_dim, topology, num_links, memory_config):
    mesh_device = input_tensor.device()
    _check_tensor(input_tensor, "input_tensor")
    _check_tensor(weight, "weight")
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if not 2 <= len(a_shape) <= 4 or any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: input_tensor must be rank 2-4 with leading dims 1, got {a_shape}")
    if len(w_shape) != 2 or w_shape[0] != a_shape[-1]:
        raise ValueError(f"matmul_reduce_scatter: weight must be (K, N) with K = {a_shape[-1]}, got {w_shape}")
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: the output must be interleaved (DRAM or L1), not sharded")
    mesh_shape = tuple(mesh_device.shape)
    if cluster_axis not in (0, 1):
        raise ValueError(f"matmul_reduce_scatter: cluster_axis must be 0 or 1, got {cluster_axis}")
    G = mesh_shape[cluster_axis]
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has {G} device(s)")
    M = a_shape[-2]
    if M % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: M={M} does not split into {G} tile-aligned row blocks")
    if w_shape[-1] % 64:
        raise ValueError(f"matmul_reduce_scatter: N={w_shape[-1]} does not split into two whole-tile ring halves")
    if topology == _Topology.Ring:
        cfg = ttnn.get_fabric_config(mesh_device)
        if cfg not in _wraps(cluster_axis):
            raise ValueError(f"matmul_reduce_scatter: Ring along cluster_axis={cluster_axis} needs a fabric config that "
                             f"wraps it, the mesh runs {cfg}")
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    links = {}
    for ring in _groups(mesh_shape, cluster_axis):
        for p, coord in enumerate(ring):
            for d, peer in ((0, ring[(p + 1) % G]), (1, ring[(p - 1) % G])):
                found = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(peer)))
                if not found:
                    raise ValueError(f"matmul_reduce_scatter: no fabric link {coord} -> {peer} (a Ring needs the "
                                     f"wrap link along cluster_axis={cluster_axis})")
                if len(found) < num_links:
                    raise ValueError(f"matmul_reduce_scatter: {coord} -> {peer} has {len(found)} usable link(s), "
                                     f"num_links={num_links} requested")
                links[(coord, d)] = found[:num_links]
    return mesh_device, _groups(mesh_shape, cluster_axis), links


# ---------------------------------------------------------------------------
# Per-mesh resources: global semaphores and multicast channels (created once, kept alive here)
# ---------------------------------------------------------------------------

_SEM_CACHE = {}
_MCAST_CACHE = {}


def _global_semaphores(mesh_device, mm_set, port_set, key):
    """ARRIVAL on the matmul cores, READY on the port cores. Created once per mesh and core layout; the creation
    writes the initial value with a blocking write, so every chip holds 0 before any chip's first increment. Every
    call leaves both at 0."""
    hit = _SEM_CACHE.get(key)
    if hit is None or hit[0] is not mesh_device:
        hit = (mesh_device, ttnn.create_global_semaphore(mesh_device, mm_set, 0),
               ttnn.create_global_semaphore(mesh_device, port_set, 0))
        _SEM_CACHE[key] = hit
    return int(ttnn.get_global_semaphore_address(hit[1])), int(ttnn.get_global_semaphore_address(hit[2]))


def _mcasts(mesh_device, plan, mm_set, key):
    hit = _MCAST_CACHE.get(key)
    if hit is None or hit[0] is not mesh_device:
        # A: on the writer RISC, NoC1; the LAST core of each grid row sends (a NoC1 multicast travels -x). W: on the
        # reader, NoC0; the TOP core of each half-column sends every round (ColumnMajor groups of used_rows = the
        # half-columns, sender index 0; a NoC0 multicast travels +y, so from the top it needs no wrap around the
        # column ring). No receiver handshake, Counter signal: every round lands at its own place of the resident
        # cb_weight slice (reserved once per call, never reused) and one sender sends the rounds in K order
        # (reader kernel head).
        a_mc = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=pd.NOC1), mm_set, plan["used_cols"],
                          ttnn.McastFixedSenderConfig(sender_index=plan["used_cols"] - 1), ttnn.McastCoreOrder.RowMajor)
        w_mc = ttnn.Mcast(mesh_device,
                          ttnn.McastConfig(noc=pd.NOC0, handshake=False, data_ready=ttnn.McastDataReady.Counter),
                          mm_set, plan["used_rows"], ttnn.McastFixedSenderConfig(sender_index=0),
                          ttnn.McastCoreOrder.ColumnMajor)
        hit = (mesh_device, a_mc, w_mc)
        _MCAST_CACHE[key] = hit
    return hit[1], hit[2]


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
    mesh_device, groups, links = _check_call(input_tensor, weight, cluster_axis, scatter_dim, topology, num_links,
                                             memory_config)
    config = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    G = len(groups[0])
    a_shape, w_shape = list(input_tensor.padded_shape), list(weight.padded_shape)
    Mt, Kt, Nt = a_shape[-2] // 32, a_shape[-1] // 32, w_shape[-1] // 32
    plan = pd.plan_cores(mesh_device, Mt, Nt, G, num_links)
    kb = pd._k_block(Kt)
    need = pd.footprint_bytes(plan, G, Kt, kb, pd._tile_bytes(input_tensor.dtype), pd._tile_bytes(weight.dtype),
                              pd._tile_bytes(ttnn.bfloat16), pd.fidelity_phases(config.math_fidelity))
    budget = int(mesh_device.l1_size_per_core()) if hasattr(mesh_device, "l1_size_per_core") else 1_461_120
    if need > budget:
        raise ValueError(f"matmul_reduce_scatter: per-core L1 {need} B exceeds {budget} B for this shape")

    mm_set, port_set = pd.matmul_core_set(plan), pd.port_core_set(plan)
    key = (id(mesh_device), str(mm_set), str(port_set))
    arrival_addr, ready_addr = _global_semaphores(mesh_device, mm_set, port_set, key)
    mcasts = _mcasts(mesh_device, plan, mm_set, (key, plan["used_cols"], plan["used_rows"]))

    out_shape = list(input_tensor.shape)
    out_shape[-2] //= G
    out_shape[-1] = w_shape[-1]
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    desc = pd.create_mesh_program_descriptor(
        mesh_device, input_tensor, weight, output, groups=groups, plan=plan, links=links,
        arrival_addr=arrival_addr, ready_addr=ready_addr, math_fidelity=config.math_fidelity, mcasts=mcasts,
    )
    return ttnn.generic_op([input_tensor, weight, output], desc)
