# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — fused matmul + SUM reduce-scatter over one axis of a 2D device mesh (registry model).

Every device (r, c) holds A (..., M, K) and W (K, N); with G devices along `cluster_axis` and the device at group
position p:  P = sum_g A_g @ W_g;  scatter_dim -2: out_p = P[..., p M/G : (p+1) M/G, :].

One fused native dispatch: a bidirectional ring reduce-scatter fused with a 2-D multicast matmul (op_design.md).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .matmul_reduce_scatter_program_descriptor import build_and_launch, check_cluster

# ttnn.Topology is bound after ttnn.operations is imported (ttnn/__init__.py); use the extension's enum directly.
_Topology = ttnn._ttnn.operations.ccl.Topology


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """inputs[0] = A shape (..., M, K), inputs[1] = W shape (K, N): tile_aligned when M, K and N are all % 32."""
    a_shape, w_shape = inputs[0], inputs[1]
    m, k, n = a_shape[-2], a_shape[-1], w_shape[-1]
    return "tile_aligned" if m % 32 == 0 and k % 32 == 0 and n % 32 == 0 else "non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — the singleton values of this clone's TARGET (glm53_q_a_proj_rows)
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
    "output_buffer_type": [ttnn.BufferType.L1],
    "split_buffer_type": ["none"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none: SUPPORTED is a single cell, and that cell is valid.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


def default_compute_kernel_config():
    """The op's default precision floor: HiFi2 with fp32 DEST accumulation."""
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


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
        "output_split": "split" if split_width is not None else "none",
        "output_buffer_type": first,
        "split_buffer_type": (split_memory_config.buffer_type if split_memory_config is not None else first)
        if split_width is not None
        else "none",
    }
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger((tuple(input_tensor.shape), tuple(weight.shape)), axes)
    return axes


def validate(
    input_tensor,
    weight,
    *,
    cluster_axis,
    scatter_dim=-2,
    topology=_Topology.Linear,
    num_links=None,
    memory_config=None,
    split_width=None,
    split_memory_config=None,
    **_,
):
    """Support gate: SUPPORTED per axis, then EXCLUSIONS. num_links=None means "all usable links": it is resolved
    against the live cluster first, so a caller on a 2-link ring that passes None gets the supported cell."""
    if num_links is None and cluster_axis in (0, 1):
        try:
            num_links = ttnn.get_num_links(input_tensor.device(), cluster_axis)
        except Exception:  # noqa: BLE001 — no fabric: leave None, refused below
            num_links = None
    axes = _axes(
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
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul_reduce_scatter: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul_reduce_scatter: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def matmul_reduce_scatter(
    input_tensor: ttnn.Tensor,
    weight: ttnn.Tensor,
    *,
    cluster_axis: int,
    scatter_dim: int = -2,
    topology: _Topology = _Topology.Linear,
    num_links: int | None = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    memory_config: ttnn.MemoryConfig | None = None,
    split_width: int | None = None,
    split_memory_config: ttnn.MemoryConfig | None = None,
):
    """Per device: (..., M, K) @ (K, N), summed over the `cluster_axis` group, scattered by group position along
    `scatter_dim`. Returns the (..., M/G, N) bf16 TILE output in `memory_config` (default DRAM)."""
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
    mesh_device = input_tensor.device()
    cluster = check_cluster(
        mesh_device,
        input_tensor,
        weight,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=num_links,
        memory_config=memory_config,
    )
    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    return build_and_launch(
        mesh_device,
        input_tensor,
        weight,
        cluster,
        math_fidelity=cfg.math_fidelity,
        memory_config=memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG,
    )
