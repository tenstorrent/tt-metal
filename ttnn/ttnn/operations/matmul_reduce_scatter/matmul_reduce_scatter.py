# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter: fused matmul + SUM reduce-scatter over one mesh axis, as ONE native generic_op dispatch.

Per chip: out_p = (sum over the cluster_axis group of A_g @ W_g) scattered along scatter_dim, chip p keeping block p.
The program (bidirectional ring, adds fused on the matmul cores, partials landing in L1) is described in
op_design.md and built by matmul_reduce_scatter_program_descriptor.py.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .matmul_reduce_scatter_program_descriptor import (
    RING_CONFIGS,
    Geometry,
    create_mesh_program_descriptor,
    global_semaphores,
    ring_plan,
    usable_links,
)

# ttnn.operations is imported while ttnn/__init__.py runs, before it binds ttnn.Topology: take it from the C module.
Topology = ttnn._ttnn.operations.ccl.Topology

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape (..., M, K), inputs[1] = W shape (K, N): tile_aligned when M, K and N are all % 32."""
    a, w = inputs[0], inputs[1]
    return "tile_aligned" if a[-2] % 32 == 0 and a[-1] % 32 == 0 and w[-1] % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {"alignment": tag_alignment}

# ---------------------------------------------------------------------------
# 2. SUPPORTED — the singleton TARGET of this run (kimi_k3_kda_o_proj_ring)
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
# 3. EXCLUSIONS — none: SUPPORTED is one cell
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _resolved_links(input_tensor, cluster_axis, num_links):
    """num_links=None means every usable link of the ring hops."""
    if num_links is not None:
        return num_links
    return usable_links(input_tensor.device(), cluster_axis)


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
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger((tuple(input_tensor.shape), tuple(weight.shape)), axes)
    return axes


def validate(input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=Topology.Linear, num_links=None,
             memory_config=None, split_width=None, split_memory_config=None, **_):
    """Caller errors first (ValueError: a malformed call, or one the live cluster cannot satisfy), then the support
    refusals (ttnn.operations._op_contract): SUPPORTED per axis, then EXCLUSIONS."""
    _check_call(input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
                num_links=num_links, memory_config=memory_config, split_width=split_width,
                split_memory_config=split_memory_config)
    axes = _axes(
        input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
        num_links=_resolved_links(input_tensor, cluster_axis, num_links) if cluster_axis in (0, 1) else num_links,
        memory_config=memory_config, split_width=split_width, split_memory_config=split_memory_config,
    )
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination: {exc}")


# ---------------------------------------------------------------------------
# Caller errors (ValueError): requests the live cluster or the call itself cannot satisfy
# ---------------------------------------------------------------------------


def _check_call(input_tensor, weight, *, cluster_axis, scatter_dim, topology, num_links, memory_config, split_width,
                split_memory_config):
    """ValueError for a call the op can never run as asked: malformed shapes or placements, or a request the live
    cluster cannot satisfy (links, wrap, scatter split, split width, sharded output)."""
    a, w = list(input_tensor.shape), list(weight.shape)
    if len(a) < 2 or any(d != 1 for d in a[:-2]) or len(w) != 2 or a[-1] != w[0]:
        raise ValueError(f"matmul_reduce_scatter: A {a} and W {w} must be (..., M, K) with leading dims 1 and (K, N)")
    for t, name in ((input_tensor, "A"), (weight, "W")):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {name} must be DRAM interleaved")
    for mc, what in ((memory_config, "memory_config"), (split_memory_config, "split_memory_config")):
        if mc is not None and mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM or L1 interleaved")
    if cluster_axis not in (0, 1):
        raise ValueError(f"matmul_reduce_scatter: cluster_axis must be 0 or 1, got {cluster_axis}")
    if scatter_dim not in (-1, -2):
        raise ValueError(f"matmul_reduce_scatter: scatter_dim must be -1 or -2, got {scatter_dim}")
    mesh_device = input_tensor.device()
    G = tuple(mesh_device.shape)[cluster_axis]
    extent = a[-2] if scatter_dim == -2 else w[-1]
    if extent % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: scattered extent {extent} does not split into {G} tile blocks")
    if split_width is not None:
        width = w[-1] if scatter_dim == -2 else w[-1] // G
        if split_width % 32 or not 0 < split_width < width:
            raise ValueError(f"matmul_reduce_scatter: split_width {split_width} is not a whole-tile width inside {width}")
    available = usable_links(mesh_device, cluster_axis)
    if num_links is not None and num_links > available:
        raise ValueError(f"matmul_reduce_scatter: num_links={num_links} but the ring hops offer {available}")
    if topology == Topology.Ring:
        if ttnn.get_fabric_config() not in RING_CONFIGS:
            raise ValueError(
                f"matmul_reduce_scatter: topology=Ring needs a fabric config that wraps cluster_axis {cluster_axis} "
                f"(got {ttnn.get_fabric_config()})"
            )
        if available == 0:
            raise ValueError(f"matmul_reduce_scatter: cluster_axis {cluster_axis} has no wrap link for a Ring")


def default_compute_kernel_config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _compute_config(cfg):
    """compute_kernel_config is a precision floor: keep its fidelity, always accumulate in fp32 DEST."""
    cfg = cfg or default_compute_kernel_config()
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=cfg.math_fidelity,
        fp32_dest_acc_en=True,
        math_approx_mode=cfg.math_approx_mode,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def matmul_reduce_scatter(
    input_tensor: ttnn.Tensor,
    weight: ttnn.Tensor,
    *,
    cluster_axis: int,
    scatter_dim: int = -2,
    topology: Topology = Topology.Linear,
    num_links: int | None = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    memory_config: ttnn.MemoryConfig | None = None,
    split_width: int | None = None,
    split_memory_config: ttnn.MemoryConfig | None = None,
):
    validate(input_tensor, weight, cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology,
             num_links=num_links, memory_config=memory_config, split_width=split_width,
             split_memory_config=split_memory_config)
    mesh_device = input_tensor.device()
    num_links = _resolved_links(input_tensor, cluster_axis, num_links)
    G = tuple(mesh_device.shape)[cluster_axis]
    chips = ring_plan(mesh_device, cluster_axis, num_links)
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    geo = Geometry(mesh_device, a_shape, w_shape, G, num_links)
    out_shape = [*a_shape[:-1], w_shape[-1] // G]
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    sems = global_semaphores(mesh_device, geo)
    desc = create_mesh_program_descriptor(
        mesh_device, input_tensor, weight, output, geo, chips, _compute_config(compute_kernel_config), sems
    )
    return ttnn.generic_op([input_tensor, weight, output], desc)
