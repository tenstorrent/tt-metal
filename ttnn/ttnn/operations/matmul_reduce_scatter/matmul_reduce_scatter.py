# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused matmul + SUM reduce-scatter over one mesh axis, one ttnn.generic_op dispatch.

Every device holds A (..., M, K) and W (K, N); the group of G devices along `cluster_axis` sums its partials
A_g @ W_g and device p keeps block p of the scattered dim. Design: op_design.md (bidirectional ring relay; the
matmul produces each step's blocks in transport order; partials land in the consuming core's L1 on the next chip and
are added in fp32 on the matmul cores).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .matmul_reduce_scatter_program_descriptor import build_mesh_program, plan_call

# ttnn imports every ttnn.operations package before it binds ttnn.Topology: take the enum from its binding.
_Topology = ttnn._ttnn.operations.ccl.Topology

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape (..., M, K), inputs[1] = W shape (K, N): tile-aligned iff M, K and N are multiples of 32."""
    a_shape, w_shape = inputs[0], inputs[1]
    m, k, n = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if m % 32 == 0 and k % 32 == 0 and n % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}

# ---------------------------------------------------------------------------
# 2. SUPPORTED — the singleton TARGET of this run (kimi_k3_dense_ffn_down_packed4_ring)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "weight_dtype": [ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "cluster_axis": [1],
    "scatter_dim": [-1],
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
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _axes_of_call(input_tensor, weight, *, cluster_axis, scatter_dim, topology, num_links, memory_config, split_width,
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
        "split_buffer_type": (
            (split_memory_config.buffer_type if split_memory_config is not None else first) if split_width else "none"
        ),
    }
    inputs = (tuple(input_tensor.shape), tuple(weight.shape))
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)
    return axes


def validate(input_tensor, weight, **kwargs):
    """Support gate: SUPPORTED per axis, then EXCLUSIONS (cell level). Raises a typed support refusal."""
    axes = _axes_of_call(input_tensor, weight, **kwargs)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(
                f"matmul_reduce_scatter: {axis}={axes[axis]!r} is not supported (supported: {allowed})"
            )
    for cell in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in cell.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: excluded cell {cell}")
    return axes


def _check_caller(input_tensor, weight, *, cluster_axis, scatter_dim, topology, num_links, memory_config):
    """Requests the live cluster cannot satisfy: caller errors (ValueError), not support refusals."""
    mesh = input_tensor.device()
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if len(a_shape) < 2 or len(w_shape) != 2 or a_shape[-1] != w_shape[0]:
        raise ValueError(f"matmul_reduce_scatter: A {a_shape} and W {w_shape} do not form A @ W")
    if any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A's leading dims must be 1, got {a_shape}")
    for name, t in (("input_tensor", input_tensor), ("weight", weight)):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"matmul_reduce_scatter: {name} must be DRAM interleaved, got {mc}")
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("matmul_reduce_scatter: the output placement must be interleaved (DRAM or L1)")
    if cluster_axis not in (0, 1):
        raise ValueError(f"matmul_reduce_scatter: cluster_axis must be 0 or 1, got {cluster_axis}")
    G = tuple(mesh.shape)[cluster_axis]
    extent = a_shape[-2] if scatter_dim == -2 else w_shape[-1]
    if extent % (32 * G):
        raise ValueError(f"matmul_reduce_scatter: scattered extent {extent} does not split into {G} tile blocks")
    if topology == _Topology.Ring:
        cfg = ttnn.get_fabric_config(mesh)
        wraps = {
            ttnn.FabricConfig.FABRIC_2D_TORUS_XY: (0, 1),
            ttnn.FabricConfig.FABRIC_2D_TORUS_X: (1,),
            ttnn.FabricConfig.FABRIC_2D_TORUS_Y: (0,),
            ttnn.FabricConfig.FABRIC_1D_RING: (0, 1),
        }.get(cfg, ())
        if cluster_axis not in wraps:
            raise ValueError(f"matmul_reduce_scatter: a Ring along axis {cluster_axis} needs a torus fabric, got {cfg}")


def matmul_reduce_scatter(
    input_tensor: ttnn.Tensor,
    weight: ttnn.Tensor,
    *,
    cluster_axis: int,
    scatter_dim: int = -2,
    topology: ttnn.Topology = _Topology.Linear,  # == ttnn.Topology.Linear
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
    _check_caller(
        input_tensor,
        weight,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=num_links,
        memory_config=memory_config,
    )
    cfg = compute_kernel_config or default_compute_kernel_config()
    mesh = input_tensor.device()
    plan = plan_call(mesh, input_tensor, weight, cluster_axis=cluster_axis, num_links=num_links)
    a_shape = list(input_tensor.shape)
    out_shape = [*a_shape[:-1], weight.shape[-1] // plan["G"]]
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    desc = build_mesh_program(mesh, plan, input_tensor, weight, output, cfg)
    return ttnn.generic_op([input_tensor, weight, output], desc)
