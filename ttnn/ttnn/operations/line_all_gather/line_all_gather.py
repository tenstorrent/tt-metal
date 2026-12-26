# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""line_all_gather — all-gather over one axis of a 2D mesh, over Fabric, as ONE ttnn.generic_op.

Every device (r, c) holds x[r, c] of shape (1, 1, H, W); afterwards every member of its group along cluster_axis holds
the group's shards concatenated along `dim` in group-position order (p = r for cluster_axis 0, p = c for 1).
Pure page movement (bfloat8_b tiles move with their shared exponents): see line_all_gather_program_descriptor.py.
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology

from .line_all_gather_program_descriptor import Plan, build_mesh_descriptor, config_wraps, usable_links


# 1. INPUT_TAGGERS -------------------------------------------------------------------------------------------------
def tag_alignment(inputs, axes):
    shape = inputs[0]
    return "tile_aligned" if shape[-1] % 32 == 0 and shape[-2] % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {"alignment": tag_alignment}

# 2. SUPPORTED -----------------------------------------------------------------------------------------------------
SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "memory_layout": [ttnn.TensorMemoryLayout.INTERLEAVED],
    "buffer_type": [ttnn.BufferType.DRAM],
    "dim": [2, 3],
    "cluster_axis": [0, 1],
    "topology": [Topology.Linear, Topology.Ring],
    "num_links": [1, 2],
}

# 3. EXCLUSIONS ----------------------------------------------------------------------------------------------------
EXCLUSIONS = []


# Host caches -------------------------------------------------------------------------------------------------------
# Plan: once per (mesh, fabric config, mesh shape, cluster_axis, topology, num_links). Usable links: once per
# (mesh, fabric config, mesh shape, cluster_axis). Descriptors: once per (plan, shape, dtype, dim, addresses).
_LINKS_CACHE = {}
_PLAN_CACHE = {}
_DESC_CACHE = {}
_DESC_CACHE_MAX = 512
# Tests only: run Ring on a line by letting the fabric route the wrap hop through the chips in between (validates the
# ring schedule's kernels on a box without a wrap link). Never set in production.
_TEST_ROUTED_WRAP = False


def _mesh_key(mesh_device):
    fc = ttnn.get_fabric_config(mesh_device) if hasattr(ttnn, "get_fabric_config") else None
    return (id(mesh_device), str(fc), tuple(mesh_device.shape))


def _usable_links(mesh_device, cluster_axis):
    key = (*_mesh_key(mesh_device), cluster_axis)
    hit = _LINKS_CACHE.get(key)
    if hit is None or hit[0] is not mesh_device:
        hit = _LINKS_CACHE[key] = (mesh_device, usable_links(mesh_device, cluster_axis))
    return hit[1]


def _normalize_dim(dim):
    if dim not in (2, 3, -2, -1):
        raise ValueError(f"line_all_gather: dim must be one of 2, 3, -2, -1 (got {dim})")
    return dim + 4 if dim < 0 else dim


# 4. validate() ----------------------------------------------------------------------------------------------------
def validate(input_tensor, *, dim, cluster_axis, topology=Topology.Linear, num_links=None, memory_config=None):
    """Caller errors raise ValueError; cells outside the support contract raise a support refusal. Returns the
    resolved num_links."""
    shape = tuple(input_tensor.shape)
    if len(shape) != 4 or shape[0] != 1 or shape[1] != 1:
        raise ValueError(f"line_all_gather: input must be rank 4 with leading dims 1 (got {list(shape)})")
    ndim = _normalize_dim(dim)
    if memory_config is not None and (
        memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        or memory_config.buffer_type != ttnn.BufferType.DRAM
    ):
        raise ValueError("line_all_gather: memory_config must be None or DRAM interleaved")
    if cluster_axis not in (0, 1):
        raise ValueError(f"line_all_gather: cluster_axis must be 0 or 1 (got {cluster_axis})")
    if num_links is not None and num_links <= 0:
        raise ValueError(f"line_all_gather: num_links must be > 0 (got {num_links})")
    mem = input_tensor.memory_config()
    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "memory_layout": mem.memory_layout,
        "buffer_type": mem.buffer_type,
        "dim": ndim,
        "cluster_axis": cluster_axis,
        "topology": topology,
        "num_links": num_links,
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((shape,), axes)
    for axis, allowed in SUPPORTED.items():
        if axis == "num_links" and num_links is None:
            continue  # resolved below from the live cluster
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"line_all_gather: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"line_all_gather: unsupported combination (refinement candidate): {exc}")
    # What the live cluster can satisfy (cached per mesh, fabric config and axis).
    mesh_device = input_tensor.device()
    G = tuple(mesh_device.shape)[cluster_axis]
    if G < 2:
        raise ValueError(f"line_all_gather: cluster_axis {cluster_axis} has size 1 on mesh {tuple(mesh_device.shape)}")
    if topology == Topology.Ring and G > 2 and not _TEST_ROUTED_WRAP:
        fc = _mesh_key(mesh_device)[1]
        if not config_wraps(fc, cluster_axis):
            raise ValueError(
                f"line_all_gather: Ring along cluster_axis {cluster_axis} needs a fabric config that wraps it "
                f"(FABRIC_2D_TORUS_X wraps axis 1, _Y axis 0, _XY both, FABRIC_1D_RING), got {fc}"
            )
    avail = _usable_links(mesh_device, cluster_axis)
    if topology == Topology.Ring and _TEST_ROUTED_WRAP:
        avail //= 2  # the routed wrap takes the other half of the link planes
    if num_links is None:
        num_links = avail
        if num_links not in SUPPORTED["num_links"]:
            raise UnsupportedAxisValue(f"line_all_gather: {num_links} usable links not in SUPPORTED")
    elif num_links > avail:
        raise ValueError(f"line_all_gather: num_links={num_links} above the {avail} usable link(s) per hop")
    if avail < 1:
        raise ValueError("line_all_gather: no usable fabric link along cluster_axis (is the fabric open?)")
    return num_links


# Public entry point ------------------------------------------------------------------------------------------------
def line_all_gather(
    input_tensor: ttnn.Tensor,
    *,
    dim: int,
    cluster_axis: int,
    topology=Topology.Linear,
    num_links: int | None = None,
    memory_config: ttnn.MemoryConfig | None = None,
) -> ttnn.Tensor:
    num_links = validate(
        input_tensor,
        dim=dim,
        cluster_axis=cluster_axis,
        topology=topology,
        num_links=num_links,
        memory_config=memory_config,
    )
    ndim = _normalize_dim(dim)
    mesh_device = input_tensor.device()
    mkey = _mesh_key(mesh_device)
    pkey = (*mkey, cluster_axis, str(topology), num_links, _TEST_ROUTED_WRAP)
    hit = _PLAN_CACHE.get(pkey)
    if hit is None or hit[0] is not mesh_device:
        ring = topology == Topology.Ring
        hit = _PLAN_CACHE[pkey] = (
            mesh_device,
            Plan(mesh_device, cluster_axis, num_links, ring=ring, routed_wrap=ring and _TEST_ROUTED_WRAP),
        )
    plan = hit[1]
    shape = list(input_tensor.shape)
    out_shape = list(shape)
    out_shape[ndim] *= plan.G
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), input_tensor.dtype, input_tensor.layout, mesh_device, ttnn.DRAM_MEMORY_CONFIG
    )
    sig = (pkey, tuple(shape), str(input_tensor.dtype), ndim)
    dkey = (sig, int(input_tensor.buffer_address()), int(output.buffer_address()))
    desc = _DESC_CACHE.get(dkey)
    if desc is None:
        if len(_DESC_CACHE) >= _DESC_CACHE_MAX:
            _DESC_CACHE.pop(next(iter(_DESC_CACHE)))
        sig_key = f"{mkey[1]}|{mkey[2]}|{cluster_axis}|{topology}|{num_links}|{shape}|{input_tensor.dtype}|{ndim}"
        desc = _DESC_CACHE[dkey] = build_mesh_descriptor(plan, input_tensor, output, ndim, sig_key)
    return ttnn.generic_op([input_tensor, output], desc)
