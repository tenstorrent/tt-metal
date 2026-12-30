# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused row-parallel linear: every chip multiplies its K-slice, the group sums the G partials
(fp32 adds, bf16 on the wire) and each chip keeps its 1/G block of rows (scatter_dim -2) or columns (scatter_dim -1).

One ttnn.generic_op dispatch of one MeshProgramDescriptor per call (op_design.md): a 2D multicast matmul per piece in
transport order, a bidirectional ring relay (or the line schedule) over 2 x num_links port cores, L1 (or DRAM) landing.
"""

from __future__ import annotations

import json
import os

from loguru import logger

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology

from ttnn.operations.matmul_reduce_scatter.variants.s1fix import matmul_reduce_scatter_program_descriptor as pd
from ttnn.operations.matmul_reduce_scatter.variants.s1fix import strip_descriptor as sp

# Plan overrides for regime pinning and perf rounds (op_design.md, Parameters): keys "chunks", "landing" ("l1" /
# "dram"), "res_kt", "strip" ("col" / "row"), "kb". Mutated in place by tests; part of the plan cache key.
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
# helpers: group, links, fabric
# ---------------------------------------------------------------------------


def _canonical_scatter_dim(scatter_dim, rank):
    if isinstance(scatter_dim, int) and -rank <= scatter_dim < rank:
        return scatter_dim - rank if scatter_dim >= 0 else scatter_dim
    return scatter_dim


def _group_hops(mesh_device, cluster_axis, ring):
    """Every directed hop (src node, dst node) the op's groups use."""
    groups = pd.build_groups(tuple(mesh_device.shape), cluster_axis)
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


# (mesh id, src node, dst node) -> (mesh, connectable): keeps the mesh alive, like the other per-mesh caches below
_WRAP_CONNECTABLE: dict = {}


def _wrap_hop_connectable(mesh_device, src, dst, link):
    """Whether a worker can be connected to the ring's wrap hop src -> dst.

    Under 1D routing the host's connection setup (append_fabric_connection_rt_args, tt_metal/fabric/fabric.cpp) looks
    the destination up among the chip's mesh neighbours, which leave out the ring's wrap link (the #22524 workaround
    there): on a FABRIC_1D_RING mesh the wrap hop is routable (get_forwarding_link_indices lists its links) but
    setup_fabric_connection raises for it. Checked once per mesh with a scratch descriptor."""
    key = (id(mesh_device), int(src.mesh_id), int(src.chip_id), int(dst.mesh_id), int(dst.chip_id))
    if key not in _WRAP_CONNECTABLE:
        try:
            ttnn.setup_fabric_connection(mesh_device, src, dst, link, ttnn.ProgramDescriptor(), ttnn.CoreCoord(0, 0))
            ok = True
        except RuntimeError:
            ok = False
            logger.warning(
                f"matmul_reduce_scatter: topology=Ring under {ttnn.get_fabric_config(mesh_device)}: no worker can "
                f"connect to the wrap hop {src} -> {dst} (1D connection setup has no wraparound neighbour); running "
                f"the line schedule (both directions, same result, the wrap link idle)"
            )
        _WRAP_CONNECTABLE[key] = (mesh_device, ok)
    return _WRAP_CONNECTABLE[key][1]


def _uses_ring(mesh_device, cluster_axis, topology):
    """Ring schedule iff a Ring of >= 3 chips; raises ValueError when the cluster cannot carry the Ring.

    A Ring whose wrap hop is routable but not connectable by a worker (FABRIC_1D_RING, see _wrap_hop_connectable)
    runs the line schedule: correct, both directions used, only the wrap link idle."""
    G = tuple(mesh_device.shape)[cluster_axis]
    if topology != Topology.Ring:
        # s1fix: a Linear call on a fabric that wraps this axis (the wrap links exist and a worker can connect to
        # them) runs the ring schedule: same result, every chip uses all 2 x L port cores instead of the line ends'
        # L. Off by default (production Kimi K3 TP axis has no wrap link); MRS_LINE_AS_RING=1 enables it.
        if os.environ.get("MRS_LINE_AS_RING", "0") in ("", "0") or G < 3:
            return False
        if not _config_wraps(ttnn.get_fabric_config(mesh_device), cluster_axis):
            return False
        try:
            return _uses_ring(mesh_device, cluster_axis, Topology.Ring)
        except ValueError:
            return False
    if G < 3:
        return False  # a 2-chip ring is the line
    cfg = ttnn.get_fabric_config(mesh_device)
    if not _config_wraps(cfg, cluster_axis):
        raise ValueError(
            f"matmul_reduce_scatter: topology=Ring along cluster_axis={cluster_axis} needs a fabric config that wraps "
            f"that axis (active: {cfg})"
        )
    groups = pd.build_groups(tuple(mesh_device.shape), cluster_axis)
    node = lambda c: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*c))
    for grp in groups:
        if not ttnn.get_forwarding_link_indices(mesh_device, node(grp[-1]), node(grp[0])):
            raise ValueError(
                f"matmul_reduce_scatter: topology=Ring along cluster_axis={cluster_axis}: no wrap link between "
                f"{grp[-1]} and {grp[0]}"
            )
    if cfg == getattr(ttnn.FabricConfig, "FABRIC_1D_RING", None):  # the one wrapping config with 1D routing
        for grp in groups:
            for a, b in ((grp[-1], grp[0]), (grp[0], grp[-1])):
                links = ttnn.get_forwarding_link_indices(mesh_device, node(a), node(b))
                if not _wrap_hop_connectable(mesh_device, node(a), node(b), links[0]):
                    return False
    return True


# s1fix strip path: small Ring calls (tile-MACs per chip Mt * Kt * Nt <= STRIP_MAX_WORK) run the low-latency strip
# design (strip_descriptor.py, from Milan's solo_04): A's band resident, W in one-column strips relayed on the ring as
# each finishes, fp32 adds on the port cores. Measured: deepseek_v3_q_a_proj 31.3 us vs 35.3 (piece path); the piece
# path wins from kimi_k27_dflash_fc (250k tile-MACs, 92.7 vs 100.9 us) up. MRS_STRIP=0 turns it off, MRS_STRIP=1
# ignores the size rule (measurement only).
STRIP_MAX_WORK = 100_000


def _strip_call(input_tensor, weight, mesh_device, *, ring, links, sd, cluster_axis, cfg, memory_config, split_width):
    mode = os.environ.get("MRS_STRIP", "auto")
    if mode == "0" or not ring or sd != -1 or split_width is not None or cluster_axis != 1 or links != 2:
        return None
    if input_tensor.dtype != ttnn.bfloat16 or weight.dtype != ttnn.bfloat8_b:
        return None
    if memory_config is not None and memory_config.buffer_type != ttnn.BufferType.DRAM:
        return None
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if any(v != 1 for v in a_shape[:-2]) or len(w_shape) != 2:
        return None
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    if mode != "1" and (M // 32) * (K // 32) * (N // 32) > STRIP_MAX_WORK:
        return None
    try:
        p = sp.plan(mesh_device, cluster_axis=cluster_axis, num_links=links, M=M, K=K, N=N)
    except (NotImplementedError, ValueError):
        return None
    buffers = sp.scratch(mesh_device, p)
    out_shape = a_shape[:-1] + [N // p["G"]]
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
    )
    desc = sp.create_mesh_program_descriptor(
        mesh_device, input_tensor, weight, output, p, buffers, math_fidelity=cfg.math_fidelity
    )
    io = [input_tensor, weight, buffers["partial"], buffers["flags"], buffers["landing"], output]
    return ttnn.generic_op(io, desc)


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
        # the resolved value is the axis; a group / Ring the cluster cannot carry is a caller error (ValueError),
        # never a refusal of a meaningless "num_links=0"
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
# caller errors (ValueError): what the live cluster / the call cannot satisfy
# ---------------------------------------------------------------------------


def _check_call(
    input_tensor,
    weight,
    *,
    cluster_axis,
    scatter_dim,
    topology,
    num_links,
    memory_config,
    split_width=None,
    split_memory_config=None,
):
    mesh_device = input_tensor.device()
    G = _check_group(mesh_device, cluster_axis)
    a_shape, w_shape = tuple(input_tensor.shape), tuple(weight.shape)
    if not 2 <= len(a_shape) <= 4 or any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be rank 2-4 with every leading dim 1, got {a_shape}")
    if len(w_shape) != 2 or w_shape[0] != a_shape[-1]:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N) with K = A's K, got A {a_shape}, W {w_shape}")
    for t, what in ((input_tensor, "input_tensor"), (weight, "weight")):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved")
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: the output must be DRAM or L1 interleaved (sharded placement)")
    if split_memory_config is not None and split_memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: the second output must be DRAM or L1 interleaved (sharded placement)")
    extent = a_shape[-2] if scatter_dim == -2 else w_shape[-1]
    if extent % (32 * G):
        raise ValueError(
            f"matmul_reduce_scatter: the scattered dim ({extent}) does not split into {G} tile-aligned blocks "
            f"(scatter_dim={scatter_dim})"
        )
    if split_width is not None:
        width = w_shape[-1] if scatter_dim == -2 else w_shape[-1] // G  # each device's output width
        if not isinstance(split_width, int) or split_width <= 0 or split_width % 32 or split_width >= width:
            raise ValueError(
                f"matmul_reduce_scatter: split_width={split_width!r} must be a positive multiple of 32 strictly "
                f"inside each device's output width {width}"
            )
    ring, found = _resolve_links(mesh_device, cluster_axis, topology)
    links = found if num_links is None else num_links
    if links <= 0 or links > found:
        raise ValueError(
            f"matmul_reduce_scatter: num_links={num_links}: every hop of the group has {found} usable link(s)"
        )
    return ring, links


# ---------------------------------------------------------------------------
# persistent per-mesh resources (created once; later calls only patch runtime args)
# ---------------------------------------------------------------------------

# Every entry keeps its mesh alive (and with it the id the key uses), so a reopened mesh never hits a stale entry.
_RESOURCE_CACHE: dict = {}
_PLAN_CACHE: dict = {}


def _mesh_resources(mesh_device, plan):
    ports = pd.port_cells(plan)
    port_cells = tuple(sorted(ports.values()))
    key = ("strip", id(mesh_device), port_cells, tuple(plan.rect))
    # a caller (or a test harness cleaning up after a failure) may have deallocated the cached mailbox: rebuild it
    if key in _RESOURCE_CACHE and not _RESOURCE_CACHE[key][1]["mailbox"].is_allocated():
        del _RESOURCE_CACHE[key]
    if key not in _RESOURCE_CACHE:
        import torch

        port_crs = pd._crs(port_cells)
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(port_crs, (pd.MAX_PORT_CORES, 4), ttnn.ShardOrientation.ROW_MAJOR),
        )
        mailbox = ttnn.from_torch(
            torch.zeros((len(port_cells) * pd.MAX_PORT_CORES, 4), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=mem,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        ready = ttnn.create_global_semaphore(mesh_device, port_crs, 0)
        # per-core arrival counters, one per stream, on the whole matmul rectangle: the upstream port's fused increment
        # on each core's last packet bumps that core's own counter (cut-through arrivals, no lander)
        arrived = [ttnn.create_global_semaphore(mesh_device, pd._rect_crs(*plan.rect), 0) for _ in range(2)]
        # every chip's counters and mailboxes are zero before any chip's first call can increment a neighbour's
        ttnn.synchronize_device(mesh_device)
        _RESOURCE_CACHE[key] = (mesh_device, dict(mailbox=mailbox, ready=ready, arrived=arrived))
    res = dict(_RESOURCE_CACHE[key][1])
    res["ready_addr"] = int(ttnn.get_global_semaphore_address(res["ready"]))
    res["arrived_addr"] = [int(ttnn.get_global_semaphore_address(a)) for a in res["arrived"]]
    res["scratch"] = None
    if plan.land_dram:
        n_cores = sum(len(h.cores()) for h in plan.geo["halves"] if not h.empty)
        P = plan.geo["P"]
        skey = ("scratch", id(mesh_device), n_cores * plan.n_land_slots, P)
        if skey in _RESOURCE_CACHE and not _RESOURCE_CACHE[skey][1].is_allocated():
            del _RESOURCE_CACHE[skey]
        if skey not in _RESOURCE_CACHE:
            scratch = ttnn.allocate_tensor_on_device(
                ttnn.Shape([n_cores * plan.n_land_slots, P * 1024]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                mesh_device,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            _RESOURCE_CACHE[skey] = (mesh_device, scratch)
        res["scratch"] = _RESOURCE_CACHE[skey][1]
    return res


def _default_compute_config():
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
    a_shape, w_shape = tuple(input_tensor.shape), tuple(weight.shape)
    sd = _canonical_scatter_dim(scatter_dim, len(a_shape))
    ring, links = _check_call(
        input_tensor,
        weight,
        cluster_axis=cluster_axis,
        scatter_dim=sd,
        topology=topology,
        num_links=num_links,
        memory_config=memory_config,
        split_width=split_width,
        split_memory_config=split_memory_config,
    )
    mesh_device = input_tensor.device()
    cfg = compute_kernel_config or _default_compute_config()
    strip_out = _strip_call(
        input_tensor,
        weight,
        mesh_device,
        ring=ring,
        links=links,
        sd=sd,
        cluster_axis=cluster_axis,
        cfg=cfg,
        memory_config=memory_config,
        split_width=split_width,
    )
    if strip_out is not None:
        return strip_out
    # dst_full_sync_en: the caller's half sync (the default) overlaps each subblock's fp32 pack with the next
    # subblock's math (4-tile subblocks); the plan falls back to full sync (8-tile subblocks) where the half-sync
    # subblock would be unpack-bound (pd.half_sync_ok). fp32_dest_acc_en is a precision floor (always fp32 DEST).
    half_ok = not bool(cfg.dst_full_sync_en)
    # MRS_PLAN_OVERRIDES (JSON, measurement runs only) under PLAN_OVERRIDES: the perf harness cannot reach the dict
    env_overrides = json.loads(os.environ.get("MRS_PLAN_OVERRIDES", "{}") or "{}")
    merged = {**env_overrides, **PLAN_OVERRIDES}
    overrides = {k: merged[k] for k in pd.PLAN_KEYS if merged.get(k) is not None}
    # the output(s): shapes and placements (a split's second output defaults to the first's placement); every
    # L1-interleaved output takes its per-bank pages out of the L1 budget
    G = tuple(mesh_device.shape)[cluster_axis]
    out_shape = list(a_shape[:-1]) + [w_shape[-1]]
    out_shape[sd] //= G
    mc_lo = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    if split_width is None:
        outs = [(out_shape, mc_lo)]
    else:
        mc_hi = split_memory_config if split_memory_config is not None else mc_lo
        outs = [(out_shape[:-1] + [split_width], mc_lo), (out_shape[:-1] + [out_shape[-1] - split_width], mc_hi)]
    l1_out_bytes = pd.l1_out_share(mesh_device, [shp for shp, mc in outs if mc.buffer_type == ttnn.BufferType.L1])
    pkey = (
        id(mesh_device),
        a_shape,
        w_shape,
        input_tensor.dtype,
        weight.dtype,
        cluster_axis,
        sd,
        ring,
        links,
        cfg.math_fidelity,
        half_ok,
        tuple(sorted(overrides.items())),
        ttnn.get_tt_fabric_max_payload_size_bytes(),
        tuple(mc.buffer_type for _, mc in outs),
        split_width,
        l1_out_bytes,
    )
    if pkey not in _PLAN_CACHE:
        plan = pd.make_plan(
            mesh_device,
            a_shape,
            w_shape,
            input_tensor.dtype,
            weight.dtype,
            cluster_axis=cluster_axis,
            scatter_dim=sd,
            ring=ring,
            num_links=links,
            fidelity=cfg.math_fidelity,
            overrides=overrides,
            l1_out_bytes=l1_out_bytes,
            half_ok=half_ok,
        )
        _PLAN_CACHE[pkey] = (mesh_device, plan)
    plan = _PLAN_CACHE[pkey][1]
    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=cfg.math_fidelity,
        math_approx_mode=cfg.math_approx_mode,
        fp32_dest_acc_en=True,
        dst_full_sync_en=not plan.half_sync,
    )
    if plan.dr_spill:  # dest_resident_k: the DEST save / restore reloads cb_spill losslessly (fp32 straight to DEST)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[pd.CB_SPILL] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_config.unpack_to_dest_mode = modes
    res = _mesh_resources(mesh_device, plan)

    # the output(s), written directly by the writer's store_block (one dispatch; no slice or copy op after it)
    tensors = [
        ttnn.allocate_tensor_on_device(ttnn.Shape(shp), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, mc)
        for shp, mc in outs
    ]
    desc = pd.create_mesh_program_descriptor(
        mesh_device,
        plan,
        input_tensor,
        weight,
        tensors[0],
        res,
        compute_config=compute_config,
        cluster_axis=cluster_axis,
        out_hi=tensors[1] if split_width is not None else None,
        split_cols=split_width // pd.TILE if split_width is not None else None,
    )
    io = [input_tensor, weight, res["mailbox"]]
    if res["scratch"] is not None:
        io.append(res["scratch"])
    io += tensors
    last = ttnn.generic_op(io, desc)  # generic_op hands back the last io tensor: the output, or output hi
    return last if split_width is None else (tensors[0], last)
