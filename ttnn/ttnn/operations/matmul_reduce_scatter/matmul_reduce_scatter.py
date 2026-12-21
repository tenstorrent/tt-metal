# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter: fused matmul + SUM reduce-scatter over one mesh axis, ONE native dispatch (ttnn.generic_op).

Per device at group position p of G (cluster_axis):
    P = sum over the group's devices g of A_g @ W_g;   out_p = block p of P along scatter_dim.

Design (op_design.md): a balanced bidirectional ring fused with a 2D multicast matmul. Each owner block is cut in two
halves (one per ring direction); every matmul core computes its 2D tile of each block in transport order (chain starts
first, its own block last), adds the arrived partial of the upstream chip in fp32 DEST, and hands the bf16 sum to a
port core that sends it over the fabric straight into the same core's L1 on the downstream chip. The owner's last add
writes the output. Registry model: INPUT_TAGGERS / SUPPORTED / EXCLUSIONS / validate() below (eval/op_template.py).
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology

# ---------------------------------------------------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape (..., M, K), inputs[1] = W shape (K, N): tile_aligned iff M, K and N are all % 32."""
    a_shape, w_shape = inputs[0], inputs[1]
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if M % 32 == 0 and K % 32 == 0 and N % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}

# ---------------------------------------------------------------------------------------------------------------------
# 2. SUPPORTED: the singleton values of this run's TARGET (kimi_k31_o_proj)
# ---------------------------------------------------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------------------------------------------------
# 3. EXCLUSIONS: the one permitted combination is valid, so nothing inside the SUPPORTED rectangle is refused.
# ---------------------------------------------------------------------------------------------------------------------

EXCLUSIONS = []

PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "math_fidelity": {"value": ["LoFi", "HiFi2", "HiFi3", "HiFi4"], "source": "declared"},
}

# ---------------------------------------------------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------------------------------------------------


def call_axes(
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
    **_,
):
    """The registry cell of a call (the same reconstruction the golden harness's classify_call makes)."""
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


def check_axes(axes):
    """SUPPORTED per axis, then EXCLUSIONS (cell-level): the support refusals of the registry model."""
    for axis, allowed in SUPPORTED.items():
        if axes.get(axis) not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes.get(axis)!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")


def validate(input_tensor, weight, **kwargs):
    check_axes(call_axes(input_tensor, weight, **kwargs))


# ---------------------------------------------------------------------------------------------------------------------
# Caller errors (ValueError): requests the live cluster or the inputs cannot satisfy
# ---------------------------------------------------------------------------------------------------------------------

_WRAPS = None


def _config_wraps(fabric_config, axis):
    global _WRAPS
    if _WRAPS is None:
        fc = ttnn.FabricConfig
        _WRAPS = {
            fc.FABRIC_2D_TORUS_X: {1},
            fc.FABRIC_2D_TORUS_Y: {0},
            fc.FABRIC_2D_TORUS_XY: {0, 1},
            fc.FABRIC_1D_RING: {0, 1},
        }
    return axis in _WRAPS.get(fabric_config, set())


_LINKS_CACHE = {}


def _group_links(mesh_device, cluster_axis, ring):
    """{(coord, peer): [link index, ...]} for every hop of every group, as discovered under the active config."""
    key = (id(mesh_device), cluster_axis, ring, str(ttnn.get_fabric_config()))
    hit = _LINKS_CACHE.get(key)
    if hit is not None and hit[0] is mesh_device:
        return hit[1]
    rows, cols = tuple(mesh_device.shape)
    G = (rows, cols)[cluster_axis]
    out = {}
    for r in range(rows):
        for c in range(cols):
            p = (r, c)[cluster_axis]
            for step in (1, -1):
                q = p + step
                if ring:
                    q %= G
                elif not 0 <= q < G:
                    continue
                peer = (q, c) if cluster_axis == 0 else (r, q)
                src = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
                dst = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*peer))
                out[((r, c), peer)] = list(ttnn.get_forwarding_link_indices(mesh_device, src, dst))
    _LINKS_CACHE[key] = (mesh_device, out)
    return out


def _check_tensor(t, what):
    if t.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"matmul_reduce_scatter: {what} must be TILE layout")
    mc = t.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved, got {mc}")


# ---------------------------------------------------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------------------------------------------------


def default_compute_kernel_config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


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
    from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter_planner as planner
    from ttnn.operations.matmul_reduce_scatter.matmul_reduce_scatter_program_descriptor import (
        create_mesh_program_descriptor,
        mesh_resources,
    )

    mesh_device = input_tensor.device()
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if not 2 <= len(a_shape) <= 4 or any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be rank 2-4 with leading dims 1, got {a_shape}")
    if len(w_shape) != 2 or w_shape[0] != a_shape[-1]:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N) with K = A's last dim, got A {a_shape}, W {w_shape}")
    _check_tensor(input_tensor, "input_tensor")
    _check_tensor(weight, "weight")
    out_mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if out_mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: the output placement must be interleaved (DRAM or L1)")
    rows, cols = tuple(mesh_device.shape)
    if cluster_axis not in (0, 1):
        raise ValueError(f"matmul_reduce_scatter: cluster_axis must be 0 or 1, got {cluster_axis}")
    G = (rows, cols)[cluster_axis]
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis {cluster_axis} has size {G}")
    rank = len(a_shape)
    sdim = scatter_dim - rank if scatter_dim >= 0 else scatter_dim
    if sdim not in (-1, -2):
        raise ValueError(f"matmul_reduce_scatter: scatter_dim must be -1 or -2, got {scatter_dim}")
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    extent = M if sdim == -2 else N
    if extent % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: scattered extent {extent} does not split into {G} tile blocks")
    ring = topology == Topology.Ring and G >= 3
    if ring and not _config_wraps(ttnn.get_fabric_config(), cluster_axis):
        raise ValueError(
            f"matmul_reduce_scatter: Ring along axis {cluster_axis} needs a fabric config that wraps it "
            f"(active: {ttnn.get_fabric_config()})"
        )
    group_links = _group_links(mesh_device, cluster_axis, ring)
    avail = min((len(v) for v in group_links.values()), default=0)
    if avail == 0:
        raise ValueError("matmul_reduce_scatter: a hop of the group has no usable fabric link (no wrap link?)")
    L = avail if num_links is None else num_links
    if not 0 < L <= avail:
        raise ValueError(f"matmul_reduce_scatter: num_links={num_links}, but a hop has only {avail} link(s)")

    cfg = compute_kernel_config or default_compute_kernel_config()
    kind = planner.LINE if not ring else (planner.RING_BALANCED if G % 2 == 0 else planner.RING_UNBALANCED)
    grid = mesh_device.compute_with_storage_grid_size()
    res = mesh_resources(mesh_device)  # before the budget: the live L1 it takes is below the headroom
    del res
    pin = planner.PlanInputs(
        G=G,
        kind=kind,
        L=L,
        Mt=M // 32,
        Kt=K // 32,
        Nt=N // 32,
        block_m=(M // 32) // G if sdim == -2 else M // 32,
        block_n=N // 32 if sdim == -2 else (N // 32) // G,
        gx=grid.x,
        gy=grid.y,
        tA=int(input_tensor.buffer_aligned_page_size()),
        tW=int(weight.buffer_aligned_page_size()),
        scatter_dim=sdim,
        budget=_l1_budget(mesh_device),
        column_major_ccl=True,
    )
    plan = planner.solve_plan(pin)

    out_shape = [*a_shape[:-1], N]
    out_shape[sdim] //= G
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, out_mc
    )
    desc = create_mesh_program_descriptor(
        mesh_device,
        input_tensor,
        weight,
        output,
        plan=plan,
        G=G,
        cluster_axis=cluster_axis,
        ring=ring,
        num_links=L,
        scatter_dim=sdim,
        math_fidelity=cfg.math_fidelity,
        math_approx_mode=bool(cfg.math_approx_mode),
        group_links=group_links,
    )
    return ttnn.generic_op([input_tensor, weight, output], desc)


_BUDGET_CACHE = {}


def _l1_budget(mesh_device):
    """Bytes per core the op's CBs may take: the L1 bank above the allocator base, minus a headroom that also covers
    the persistent semaphores and mailbox at the top of L1."""
    key = id(mesh_device)
    if key not in _BUDGET_CACHE:
        from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter_planner as planner

        base = int(ttnn._ttnn.device.GetAllocatorBaseAddress(mesh_device, ttnn.BufferType.L1))
        # L1 per Tensix core (no Python binding reports it): Blackhole 1.5 MiB, Wormhole 1464 KiB
        l1_size = 1536 * 1024 if mesh_device.arch() == ttnn.device.Arch.BLACKHOLE else 1464 * 1024
        _BUDGET_CACHE[key] = l1_size - base - planner.L1_HEADROOM
    return _BUDGET_CACHE[key]
