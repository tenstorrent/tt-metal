# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""all_gather_rms_norm — fused all-gather over Fabric 2D + RMSNorm over the gathered hidden dim.

Every device of a cluster_axis group holds a (..., M, W_local) slice of the hidden dim and returns the full
rms_norm(concat_p x[p], (W,), gamma, eps), W = G * W_local, as ONE ttnn.generic_op (one program per chip):
each chip squares and row-reduces its slice (fp32), the per-row partials cross the fabric in fp32, each chip
normalizes its own slice with the group's 1/RMS, and the normalized slices are all-gathered over the fabric.
See op_design.md.
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology

from .all_gather_rms_norm_program_descriptor import create_mesh_program_descriptor, plan


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (per-device input shape inputs[0])
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    shape = inputs[0]
    h, w = shape[-2], shape[-1]
    if w % 32 != 0:
        return "w_non_aligned"
    if h % 32 != 0:
        return "h_non_aligned"
    return "tile_aligned"


def tag_rank(inputs, axes):
    return len(inputs[0])


INPUT_TAGGERS = {
    "alignment": tag_alignment,
    "rank": tag_rank,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.float32, ttnn.bfloat16],
    "fp32_dest_acc_en": [True],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    "rank": [2, 3, 4],
    "gamma_mode": ["gamma", "no_gamma"],
    "gamma_dtype": [ttnn.float32, ttnn.bfloat16, "none"],
    "gamma_layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, "none"],
    "memory_layout": [ttnn.TensorMemoryLayout.INTERLEAVED],
    "cluster_axis": [0, 1],
    "topology": [Topology.Linear, Topology.Ring],
    "num_links": [1, 2],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = [
    # float32 input needs fp32 accumulation (precision_convention.md): refused, not INVALID.
    {"dtype": ttnn.float32, "fp32_dest_acc_en": False},
]


# ---------------------------------------------------------------------------
# Default compute config — the single source of truth for `None`
# ---------------------------------------------------------------------------


def default_compute_kernel_config():
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _per_device_shape(t):
    return tuple(int(d) for d in t.shape)


def validate(
    input_tensor,
    *,
    cluster_axis,
    gamma=None,
    topology=Topology.Linear,
    num_links=None,
    compute_kernel_config=None,
):
    shape = _per_device_shape(input_tensor)
    if len(shape) < 2:
        raise ValueError(f"all_gather_rms_norm: input rank must be >= 2 (got {len(shape)})")
    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    axes = {
        "dtype": input_tensor.dtype,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
        "layout": input_tensor.layout,
        "gamma_mode": "gamma" if gamma is not None else "no_gamma",
        "gamma_dtype": gamma.dtype if gamma is not None else "none",
        "gamma_layout": gamma.layout if gamma is not None else "none",
        "memory_layout": input_tensor.memory_config().memory_layout,
        "cluster_axis": cluster_axis,
        "topology": topology,
        "num_links": num_links,
    }
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger((shape,), axes)

    for axis, allowed in SUPPORTED.items():
        value = axes[axis]
        if axis == "num_links" and value is None:
            continue  # None = every usable link: checked against the live cluster in plan()
        if value not in allowed:
            raise UnsupportedAxisValue(f"all_gather_rms_norm: {axis}={value!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"all_gather_rms_norm: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Persistent per-mesh state: cross-chip counters + the stats scratch (same address on every core of every chip)
# ---------------------------------------------------------------------------

_SEM_CACHE = {}
_SCRATCH_CACHE = {}


def _grid_set(mesh_device):
    g = mesh_device.compute_with_storage_grid_size()
    return g, ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])


def _global_semaphores(mesh_device):
    key = id(mesh_device)
    if key not in _SEM_CACHE:
        _, cores = _grid_set(mesh_device)
        sems = tuple(ttnn.create_global_semaphore(mesh_device, cores, 0) for _ in range(3))  # arrival, ready, stats
        # every chip's counters must be zero before any chip's first increment can arrive
        ttnn.synchronize_device(mesh_device)
        _SEM_CACHE[key] = (mesh_device, sems)
    return _SEM_CACHE[key][1]


def _stats_scratch(mesh_device, nbytes):
    key = (id(mesh_device), nbytes)
    if key not in _SCRATCH_CACHE:
        import torch

        g, cores = _grid_set(mesh_device)
        words = nbytes // 4
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, (1, words), ttnn.ShardOrientation.ROW_MAJOR),
        )
        t = ttnn.from_torch(
            torch.zeros((g.x * g.y, words), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=mem,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        _SCRATCH_CACHE[key] = (mesh_device, t)
    return _SCRATCH_CACHE[key][1]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def all_gather_rms_norm(
    input_tensor: ttnn.Tensor,
    *,
    cluster_axis: int,
    gamma: ttnn.Tensor | None = None,
    epsilon: float = 1e-6,
    topology: ttnn.Topology = Topology.Linear,
    num_links: int | None = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    memory_config: ttnn.MemoryConfig | None = None,
    output_tensor: ttnn.Tensor | None = None,
) -> ttnn.Tensor:
    validate(
        input_tensor,
        cluster_axis=cluster_axis,
        gamma=gamma,
        topology=topology,
        num_links=num_links,
        compute_kernel_config=compute_kernel_config,
    )
    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    mesh_device = input_tensor.device()
    pl = plan(mesh_device, cluster_axis=cluster_axis, topology=topology, num_links=num_links)
    G = pl["G"]

    shape = list(_per_device_shape(input_tensor))
    out_shape = shape[:-1] + [G * shape[-1]]
    W = out_shape[-1]
    if gamma is not None:
        gshape = list(_per_device_shape(gamma))
        want = [1, 1, 1, W] if gamma.layout == ttnn.TILE_LAYOUT else [1, 1, -(-W // 32), 32]
        if gshape != want:
            raise ValueError(f"all_gather_rms_norm: gamma ({gamma.layout}) must be {want} for W={W} (got {gshape})")
    if output_tensor is not None:
        if (
            list(_per_device_shape(output_tensor)) != out_shape
            or output_tensor.dtype != input_tensor.dtype
            or output_tensor.layout != input_tensor.layout
        ):
            raise ValueError(
                f"all_gather_rms_norm: output_tensor must be {out_shape} {input_tensor.dtype} {input_tensor.layout} "
                f"(got {list(output_tensor.shape)} {output_tensor.dtype} {output_tensor.layout})"
            )
        output = output_tensor
    else:
        mc = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
        output = ttnn.allocate_tensor_on_device(
            ttnn.Shape(out_shape), input_tensor.dtype, input_tensor.layout, mesh_device, mc
        )
    omc = output.memory_config()
    if omc.buffer_type != ttnn.BufferType.DRAM or omc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise UnsupportedAxisValue(
            "all_gather_rms_norm: the output must be DRAM interleaved (sharded output: refinement)"
        )

    from .all_gather_rms_norm_program_descriptor import STATS_SLOT_BYTES, plan_workers

    padded = list(input_tensor.padded_shape)
    Wt = padded[-1] // 32
    Mt = 1
    for d in padded[:-2]:
        Mt *= d
    Mt = Mt * padded[-2] // 32
    _, NG, _ = plan_workers(Mt, Wt, G, len(pl["workers"]))
    scratch = _stats_scratch(mesh_device, G * Mt * NG * STATS_SLOT_BYTES)
    sems = _global_semaphores(mesh_device)
    staging = None
    if shape[-1] % 32 != 0:
        # W_local not tile-aligned: the slices are gathered tile-aligned per slice into this staging buffer and
        # re-tiled into the dense output by every chip (op_design.md, regime R5).
        staging = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, Mt * 32, G * Wt * 32]),
            input_tensor.dtype,
            ttnn.TILE_LAYOUT,
            mesh_device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
    sem_addrs = tuple(int(ttnn.get_global_semaphore_address(s)) for s in sems)

    desc = create_mesh_program_descriptor(
        mesh_device,
        input_tensor,
        gamma,
        output,
        staging,
        int(scratch.buffer_address()),
        sem_addrs,
        pl,
        epsilon=epsilon,
        compute_kernel_config=cfg,
    )
    io = [input_tensor] + ([gamma] if gamma is not None else []) + ([staging] if staging is not None else [])
    io += [scratch, output]
    return ttnn.generic_op(io, desc)
