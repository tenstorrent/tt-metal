# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""relu2_expert_ffn — routed-expert FFN of one MoE chip (16 local experts) in ONE device program.

    y[r] = relu(16 * tanh((x[r] @ W1[e]) / 16))^2 @ W2[e]   for r in [off[e], off[e] + cnt[e])

Offsets and counts are device-resident and read only by the kernels (never on the host). See op_design.md.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .relu2_expert_ffn_program_descriptor import (
    N_EXPERTS,
    create_program_descriptor,
    derive_geometry,
    DEFAULT_GRID,
)


def default_compute_kernel_config() -> ttnn.ComputeConfigDescriptor:
    """The replaced op's corner: LoFi, 16-bit DEST."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi,
        fp32_dest_acc_en=False,
        math_approx_mode=False,
        dst_full_sync_en=False,
    )


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — inputs = ((L, I, total_rows), ...)
# ---------------------------------------------------------------------------


def tag_geometry(inputs, axes):
    """Whether (L, I) maps onto the I-split weight-stationary scheme on the Blackhole Galaxy grid."""
    L, I = int(inputs[0][0]), int(inputs[0][1])
    return "mappable" if derive_geometry(L, I, DEFAULT_GRID) is not None else "unmappable"


INPUT_TAGGERS = {
    "geometry": tag_geometry,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "weight_dtype": [ttnn.bfloat8_b],
    "x_layout": [ttnn.ROW_MAJOR_LAYOUT],
    "fp32_dest_acc_en": [False],
    "geometry": ["mappable"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(x, expert_offsets, expert_counts, w1s, w2s, *, compute_kernel_config=None):
    cfg = compute_kernel_config or default_compute_kernel_config()
    axes = {
        "dtype": x.dtype,
        "weight_dtype": w1s[0].dtype,
        "x_layout": x.layout,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(((x.shape[-1], w1s[0].shape[-1], x.shape[-2]),), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"relu2_expert_ffn: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"relu2_expert_ffn: unsupported combination (refinement candidate): {exc}")

    # Structural contract (not registry axes).
    if len(w1s) != N_EXPERTS or len(w2s) != N_EXPERTS:
        raise ValueError(f"relu2_expert_ffn: expected {N_EXPERTS} w1s / w2s, got {len(w1s)} / {len(w2s)}")
    R, L = int(x.shape[-2]), int(x.shape[-1])
    I = int(w1s[0].shape[-1])
    if R % 32 or L % 32 or I % 32:
        raise ValueError("relu2_expert_ffn: R, L, I must be multiples of 32")
    for w1, w2 in zip(w1s, w2s):
        if (int(w1.shape[-2]), int(w1.shape[-1])) != (L, I) or (int(w2.shape[-2]), int(w2.shape[-1])) != (I, L):
            raise ValueError("relu2_expert_ffn: every W1 must be [L, I] and every W2 [I, L]")
        if w1.dtype != ttnn.bfloat8_b or w2.dtype != ttnn.bfloat8_b or w1.layout != ttnn.TILE_LAYOUT:
            raise UnsupportedAxisValue("relu2_expert_ffn: weights must be bfloat8_b TILE")
    if expert_offsets.dtype != ttnn.uint32 or expert_counts.dtype != ttnn.uint32:
        raise ValueError("relu2_expert_ffn: expert_offsets / expert_counts must be uint32")
    grid = x.device().compute_with_storage_grid_size()
    if derive_geometry(L, I, (grid.x, grid.y)) is None:
        raise UnsupportedAxisValue(f"relu2_expert_ffn: (L={L}, I={I}) does not map onto the {grid.x}x{grid.y} grid")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def relu2_expert_ffn(
    x: ttnn.Tensor,
    expert_offsets: ttnn.Tensor,
    expert_counts: ttnn.Tensor,
    w1s,
    w2s,
    *,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
) -> ttnn.Tensor:
    validate(x, expert_offsets, expert_counts, w1s, w2s, compute_kernel_config=compute_kernel_config)
    cfg = compute_kernel_config or default_compute_kernel_config()

    device = x.device()
    R, L = int(x.shape[-2]), int(x.shape[-1])
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape([R, L]),
        ttnn.bfloat8_b,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    descriptor = create_program_descriptor(x, expert_offsets, expert_counts, list(w1s), list(w2s), output, cfg)
    # Output tensor last.
    return ttnn.generic_op([x, expert_offsets, expert_counts, *w1s, *w2s, output], descriptor)
