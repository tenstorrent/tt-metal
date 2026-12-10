# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter: P = sum over the cluster_axis group of A[g] @ W[g], scattered by group position.

One native dispatch per call: a single ttnn.generic_op of one MeshProgramDescriptor (one program per chip) that runs
the 2D-multicast matmul and the bidirectional ring (or line) reduce-scatter over the fabric, sending each piece of
the output as soon as its partial is complete (op_design.md).
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology

from . import matmul_reduce_scatter_program_descriptor as _pd


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """A (..., M, K) and W (K, N): every matmul dim a whole number of tiles."""
    a_shape, w_shape = inputs[0], inputs[1]
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if M % 32 == 0 and K % 32 == 0 and N % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_FABRIC_WRAPS = {
    # fabric config -> mesh axes it closes into a ring
    "FABRIC_2D_TORUS_X": (1,),
    "FABRIC_2D_TORUS_Y": (0,),
    "FABRIC_2D_TORUS_XY": (0, 1),
    "FABRIC_1D_RING": (0, 1),
}


def _canon_scatter_dim(scatter_dim, rank):
    return scatter_dim - rank if scatter_dim >= 0 else scatter_dim


def _schedule(mesh, cluster_axis, topology):
    G = tuple(mesh.shape)[cluster_axis]
    if topology == Topology.Ring and G >= 3:
        return _pd.RING
    return _pd.LINE


def _resolve_links(mesh, cluster_axis, topology, num_links):
    """num_links=None -> every usable link on every hop; else must be within what was discovered (ValueError)."""
    schedule = _schedule(mesh, cluster_axis, topology)
    usable = _pd.links_per_hop(mesh, cluster_axis, schedule)
    if num_links is None:
        if usable < 1:
            raise ValueError("matmul_reduce_scatter: no usable fabric link on some hop of the group")
        return usable
    if num_links <= 0 or num_links > usable:
        raise ValueError(
            f"matmul_reduce_scatter: num_links={num_links} must be in [1, {usable}] (usable links on every hop)"
        )
    return num_links


def _check_caller(input_tensor, weight, cluster_axis, scatter_dim, topology, memory_config):
    """Requests the live cluster or the shapes cannot satisfy: caller errors (ValueError)."""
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
    if topology == Topology.Ring and G >= 3:
        cfg = str(ttnn.get_fabric_config(mesh)).split(".")[-1]
        if cluster_axis not in _FABRIC_WRAPS.get(cfg, ()):
            raise ValueError(
                f"matmul_reduce_scatter: topology=Ring needs a fabric config that wraps cluster_axis={cluster_axis} "
                f"(active: {cfg})"
            )
    return sd


def validate(
    input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=Topology.Linear, num_links=None, memory_config=None
):
    """Caller errors (ValueError) first, then the support gate: SUPPORTED per axis, then EXCLUSIONS."""
    sd = _check_caller(input_tensor, weight, cluster_axis, scatter_dim, topology, memory_config)
    mesh = input_tensor.device()
    links = _resolve_links(mesh, cluster_axis, topology, num_links)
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


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def default_compute_kernel_config():
    """The config a call without compute_kernel_config runs: HiFi2, fp32 DEST (a floor), no approx, half sync."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
        dst_full_sync_en=False,
    )


def matmul_reduce_scatter(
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
    """Fused matmul + reduce-scatter (SUM) over the devices along `cluster_axis`, in one dispatch.

    Each device holds A (..., M, K) and W (K, N): a K-slice of a row-parallel linear. Device p of the group gets
    block p of sum_g A[g] @ W[g] along scatter_dim (-2: rows, -1: columns), in bfloat16, TILE layout.
    """
    scatter_dim, links = validate(
        input_tensor,
        weight,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=num_links,
        memory_config=memory_config,
    )
    mesh = input_tensor.device()
    G = tuple(mesh.shape)[cluster_axis]
    schedule = _schedule(mesh, cluster_axis, topology)
    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    # math_fidelity as given; fp32_dest_acc_en is a floor (fp32 DEST always: the cross-chip adds accumulate in the
    # matmul's DEST, so False is accepted and runs fp32 anyway); math_approx_mode has no effect (no SFPU op);
    # dst_full_sync_en=True is honoured; the plan may run full sync anyway (DEST_SYNC, larger subblocks, same precision).
    fidelity = getattr(cfg, "math_fidelity", None) or ttnn.MathFidelity.HiFi2
    a_shape, w_shape = tuple(input_tensor.shape), tuple(weight.shape)
    out_shape = list(a_shape[:-1]) + [w_shape[-1]]
    out_shape[scatter_dim] //= G
    # the output first: an L1 output then sits below the plan's L1 budget (make_plan reads the lowest L1 buffer)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh,
        memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG,
    )
    plan = _pd.make_plan(
        mesh,
        a_shape,
        w_shape,
        G=G,
        scatter_dim=scatter_dim,
        schedule=schedule,
        fidelity=fidelity,
        a_dtype=input_tensor.dtype,
        w_dtype=weight.dtype,
        dst_full_sync_en=bool(getattr(cfg, "dst_full_sync_en", False)),
    )
    mesh_desc, scratch = _pd.create_mesh_program_descriptor(
        mesh,
        input_tensor,
        weight,
        out,
        plan,
        cluster_axis=cluster_axis,
        schedule=schedule,
        num_links=links,
        fidelity=fidelity,
        payload_bytes=int(ttnn.get_tt_fabric_max_payload_size_bytes()),
        math_approx_mode=bool(getattr(cfg, "math_approx_mode", False)),
        dst_full_sync_en=bool(getattr(cfg, "dst_full_sync_en", False)),
    )
    return ttnn.generic_op([input_tensor, weight, *scratch, out], mesh_desc)
