# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP over each expert's intermediate dimension, with two shared slices."""

import os

import torch

import ttnn

from .layer import upload

# Diagnostic selection from reference.sensitivity on the pinned weights.
# No eval prompts or task outcomes entered the ranking.
CALIBRATED = {
    1: "up",
    3: "up",
    17: "up",
    31: "up",
    34: "up",
    36: "up",
    38: "up",
    45: "up",
    47: "up",
    49: "up",
    51: "up",
}


def bias_rows(bias):
    # Q24 converts by truncation towards zero. FP32 values remain exact
    # under a power-of-two scale. The row offset leaves the stored bit
    # patterns normal, finite and positive even for equal corrections.
    if bias.shape != (128,) or not bias.isfinite().all() or bias.abs().max() >= 126:
        raise ValueError("Invalid expert correction vector")
    q = (bias.double() * (1 << 24)).trunc().long()
    if q.max() - q.min() >= (1 << 23):
        raise ValueError("Correction range exceeds compact rank capacity")
    priorities = 0x10000000 + ((q - q.min()) << 7) + torch.arange(127, -1, -1)
    rows = bias.float().expand(32, 128).clone()
    rows[1] = priorities.int().view(torch.float32)
    return rows


def gate_planes(weights):
    """Store successive K tiles as (upper, remainder) with exact BF16 reconstruction."""
    assert weights.shape == (128, 2688)
    x = weights.float().reshape(128, -1, 8)
    scale = torch.exp2(torch.frexp(x.abs().amax(-1, keepdim=True))[1].float() - 5)
    coeff = (x / scale).round()
    if os.getenv("CASCADE_GATE_CLIP", "0") == "1":
        # A carry into bit five raises the exponent of the entire aligned
        # product group. Leave that last unit in the exact low component.
        coeff.clamp_(-31, 31)
    upper = coeff * scale
    planes = torch.stack((upper, x - upper)).bfloat16()
    assert torch.equal(planes.float().sum(0), x)
    return planes.reshape(2, 128, 84, 32).permute(2, 0, 3, 1).reshape(5376, 128)


def prepare(mesh, state, *, snapshot=None, index=None, paired_gate=False):
    w = state["gate.weight"]
    gate = upload(mesh, gate_planes(w) if paired_gate else w.T)
    bias = bias_rows(state["gate.e_score_correction_bias"])
    bias = ttnn.from_torch(
        bias.contiguous(),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )

    precision = os.environ.get("CASCADE_EXPERT_PRECISION", "bf16")
    if precision in ("tail", "last_kv"):
        # Keep the first six or five attention caches at control
        # precision. Only the last_kv trial changes layer 42 inputs.
        if index is None:
            raise ValueError("Post-attention expert storage requires a layer index")
        boundary = 42 if precision == "tail" else 33
        precision = "both" if index > boundary else "bf16"
    if precision == "calibrated":
        if index is None:
            raise ValueError("Per-layer calibration requires an expert layer index")
        precision = CALIBRATED.get(index, "bf16")
    if precision not in ("bf16", "up", "down", "both"):
        raise ValueError(f"Unknown expert precision {precision}")

    def matrix(kind):
        # Each rank owns 464 columns of each expert. Zero pad to 15 tiles.
        down = kind == "down"
        buf = torch.zeros((4, 130, 480, 2688), dtype=torch.bfloat16)

        def copy(idx, w):
            buf[:, idx, :464].copy_(w.reshape(4, 464, 2688))

        for i in range(128):
            w = state[f"experts.{i}.{kind}_proj.weight"]
            copy(i, w.T if down else w)
        w = state[f"shared_experts.{kind}_proj.weight"]
        for j, part in enumerate((w.T if down else w).chunk(2, dim=0)):
            copy(128 + j, part)
        return buf if down else buf.transpose(-1, -2)

    def packed(kind):
        dtype = ttnn.bfloat8_b if precision in (kind, "both") else ttnn.bfloat16
        if snapshot is None:
            return upload(mesh, matrix(kind), True, dtype=dtype)
        from .weight_cache import expert

        return expert(mesh, snapshot, index, kind, dtype, lambda: matrix(kind))

    return gate, packed("up"), packed("down"), bias


def cbs():
    return {
        5: (120, ttnn.bfloat16),
        9: (1, ttnn.bfloat16),
        10: (1, ttnn.float32),
        11: (4, ttnn.float32),
        12: (4, ttnn.float32),
        13: (1, ttnn.bfloat16),
        14: (1, ttnn.bfloat16),
        15: (30, ttnn.bfloat16),
        16: (1, ttnn.bfloat16),
    }


def prompt_weights(mesh, snapshot, index, state):
    """Cache each high and residual plane separately, by its physical format."""
    from .projection_planes import clipped_experts, expert_pair
    from .weight_cache import expert

    compact = os.getenv("CASCADE_COMPACT_EXPERT", "0") == "1"
    dtype = ttnn.bfloat8_b if compact else ttnn.bfloat16
    clip = clipped_experts()
    tag = "-clip" if clip else ""
    planes = None

    def get(i, down=False):
        nonlocal planes
        if planes is None:
            planes = expert_pair(state, compact=compact, down=down, clip=clip)
        return planes[i]

    hi = expert(mesh, snapshot, index, f"up{tag}-k8-high", dtype, lambda: get(0))
    lo = expert(mesh, snapshot, index, f"up{tag}-k8-low", dtype, lambda: get(1))
    compact_down = os.getenv("CASCADE_COMPACT_DOWN", "0") == "1"
    if compact_down:
        assert compact
    if compact_down or (clip and not compact):
        planes = None
        dh = expert(mesh, snapshot, index, f"down{tag}-k8-high", dtype, lambda: get(0, True))
        dl = expert(mesh, snapshot, index, f"down{tag}-k8-low", dtype, lambda: get(1, True))
        return hi, lo, dh, dl
    return hi, lo
