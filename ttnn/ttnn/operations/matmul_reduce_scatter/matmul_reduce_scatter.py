# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused multi-device matmul + reduce-scatter (SUM) over one mesh axis, in ONE generic_op
dispatch (op_design.md).

Every device holds A (..., M, K) and W (K, N); the group along `cluster_axis` sums the partials A @ W with the stock
line chain (bit-exact with ttnn.linear(fp32) + ttnn.reduce_scatter(Linear)) and device p keeps slice p of the
scattered dim.
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology

from . import matmul_reduce_scatter_program_descriptor as pd

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs = (A shape, W shape): tile_aligned when M, K and N are all multiples of 32."""
    a_shape, w_shape = inputs[0], inputs[1]
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if M % 32 == 0 and K % 32 == 0 and N % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {"alignment": tag_alignment}

# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "weight_dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "cluster_axis": [0, 1],
    "scatter_dim": [-1, -2],
    "topology": [Topology.Linear, Topology.Ring],
    "num_links": [1, 2],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


def default_compute_kernel_config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=Topology.Linear, num_links=None, **_):
    axes = {
        "dtype": input_tensor.dtype,
        "weight_dtype": weight.dtype,
        "layout": input_tensor.layout,
        "cluster_axis": cluster_axis,
        "scatter_dim": scatter_dim,
        "topology": topology,
        "num_links": num_links,
    }
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger((tuple(input_tensor.shape), tuple(weight.shape)), axes)
    for axis, allowed in SUPPORTED.items():
        if axis == "num_links" and axes[axis] is None:
            continue  # None = every usable link: checked against the live cluster below (ValueError)
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    if weight.layout != ttnn.TILE_LAYOUT:
        raise UnsupportedAxisValue(f"matmul_reduce_scatter: weight layout {weight.layout} not in SUPPORTED")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_DESC_CACHE = {}


def _check_inputs(input_tensor, weight, scatter_dim, G):
    a_shape, w_shape = tuple(input_tensor.shape), tuple(weight.shape)
    if not 2 <= len(a_shape) <= 4 or any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be rank 2-4 with leading dims 1, got {a_shape}")
    if len(w_shape) != 2 or w_shape[0] != a_shape[-1]:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N) with K = {a_shape[-1]}, got {w_shape}")
    for t, what in ((input_tensor, "input"), (weight, "weight")):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved, got {mc}")
    extent = a_shape[-2] if scatter_dim == -2 else w_shape[-1]
    if extent % (32 * G):
        raise ValueError(
            f"matmul_reduce_scatter: scattered extent {extent} does not split into {G} tile-aligned blocks"
        )
    return a_shape, w_shape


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
    output_dtype=ttnn.bfloat16,
):
    validate(
        input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology, num_links=num_links
    )
    mesh = input_tensor.device()
    usable, ring = pd.links_and_ring(mesh, cluster_axis, topology)
    if num_links is None:
        L = usable
    elif num_links <= 0 or num_links > usable:
        raise ValueError(
            f"matmul_reduce_scatter: num_links={num_links}, the cluster has {usable} usable link(s) per hop"
        )
    else:
        L = num_links
    G = len(pd.group_coords(mesh, cluster_axis)[0])
    a_shape, w_shape = _check_inputs(input_tensor, weight, scatter_dim, G)
    if output_dtype not in (ttnn.bfloat16, ttnn.float32):
        raise ValueError(f"matmul_reduce_scatter: output_dtype must be bfloat16 or float32, got {output_dtype}")
    cfg = compute_kernel_config or default_compute_kernel_config()
    memory_config = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: the output memory_config must be interleaved")

    out_shape = [*a_shape[:-1], w_shape[-1]]
    out_shape[scatter_dim] //= G
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), output_dtype, ttnn.TILE_LAYOUT, mesh, memory_config)

    pkey = (
        id(mesh),
        a_shape,
        w_shape,
        input_tensor.dtype,
        weight.dtype,
        output_dtype,
        cluster_axis,
        scatter_dim,
        ring,
        L,
    )
    plan_entry = _DESC_CACHE.get(("plan",) + pkey)
    if plan_entry is None:
        plan = pd.make_plan(
            mesh,
            a_shape,
            w_shape,
            G=G,
            ring=ring,
            scatter_dim=scatter_dim,
            a_dtype=input_tensor.dtype,
            w_dtype=weight.dtype,
            o_dtype=output_dtype,
        )
        offsets = pd.slot_layout(plan, G, ring)
        plan_entry = (plan, offsets)
        _DESC_CACHE[("plan",) + pkey] = plan_entry
    plan, offsets = plan_entry
    slots = pd.alloc_slots(mesh, plan, offsets[3])
    dkey = pkey + (
        str(cfg.math_fidelity),
        int(input_tensor.buffer_address()),
        int(weight.buffer_address()),
        int(out.buffer_address()),
        int(slots.buffer_address()),
        str(memory_config.buffer_type),
    )
    desc = _DESC_CACHE.get(dkey)
    if desc is None:
        desc = pd.create_mesh_program_descriptor(
            mesh,
            input_tensor,
            weight,
            out,
            slots,
            plan,
            cluster_axis=cluster_axis,
            ring=ring,
            L=L,
            fidelity=cfg.math_fidelity,
            out_dtype=output_dtype,
            slot_offsets=offsets[:3],
        )
        if len(_DESC_CACHE) > 64:
            _DESC_CACHE.clear()
        _DESC_CACHE[dkey] = desc
    result = ttnn.generic_op([input_tensor, weight, slots, out], desc)
    return result
