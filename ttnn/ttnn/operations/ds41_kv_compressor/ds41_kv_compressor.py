# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""ds41_kv_compressor — DeepSeek-V4.1-Flash fused KV compressor (one chip, prefill).

p (fp32 projection output) -> [pair pool, ratio 2] -> bf16 (RNE) -> RMSNorm -> bf16 latent (OUTPUT 1)
-> RoPE on the last 64 values -> bf16 -> rows >= valid zeroed -> 320-byte bfloat4_b row records (OUTPUT 2).

One generic_op dispatch per call; see op_design.md.
"""

from __future__ import annotations

import struct

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .ds41_kv_compressor_program_descriptor import create_program_descriptor

D = 512
ROPE = 64
RECORD_BYTES = 320


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (total: never raise, any shape gets a value)
# ---------------------------------------------------------------------------


def tag_ratio(inputs, axes):
    """p's last dim: 1024 -> 2 ([kv | gate]), 512 -> 1, anything else -> 0 (refused)."""
    try:
        width = int(inputs[0][-1])
    except Exception:  # noqa: BLE001 — a tagger never raises
        return 0
    return {1024: 2, 512: 1}.get(width, 0)


def tag_rows(inputs, axes):
    """p's row count (second-to-last dim); 0 for a rank < 2 shape."""
    try:
        shape = inputs[0]
        return int(shape[-2]) if len(shape) >= 2 else 0
    except Exception:  # noqa: BLE001
        return 0


INPUT_TAGGERS = {
    "ratio": tag_ratio,
    "rows": tag_rows,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "memory_layout": [ttnn.TensorMemoryLayout.INTERLEAVED],
    "buffer_type": [ttnn.BufferType.DRAM],
    "fp32_dest_acc_en": [True],
    "bf16_rounding": ["rne"],
    "tail": ["full", "partial"],
    "ratio": [2, 1],
    "rows": [256, 512, 640, 1024],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


def default_compute_kernel_config() -> ttnn.ComputeConfigDescriptor:
    """HiFi2, fp32 DEST, no approximate SFPU modes (the prompt's precision contract)."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _axes(p, valid, bf16_rounding, compute_kernel_config):
    mc = p.memory_config()
    cfg = compute_kernel_config or default_compute_kernel_config()
    axes = {
        "dtype": p.dtype,
        "layout": p.layout,
        "memory_layout": mc.memory_layout,
        "buffer_type": mc.buffer_type,
        "fp32_dest_acc_en": bool(getattr(cfg, "fp32_dest_acc_en", True)),
        "bf16_rounding": bf16_rounding,
    }
    shape = tuple(int(d) for d in p.shape)
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger((shape,), axes)
    n = axes["rows"] // axes["ratio"] if axes["ratio"] else None
    axes["tail"] = "full" if n is not None and int(valid) == n else "partial"
    return axes, shape


def validate(p, norm_weight, cos, sin, *, valid, eps, bf16_rounding="rne", compute_kernel_config=None):
    axes, shape = _axes(p, valid, bf16_rounding, compute_kernel_config)

    # 1. SUPPORTED — per axis (typed support refusal)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"ds41_kv_compressor: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    # 2. EXCLUSIONS — none today
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"ds41_kv_compressor: unsupported combination: {exc}")

    # 3. Contract violations (not registry axes): ValueError
    cfg = compute_kernel_config or default_compute_kernel_config()
    if getattr(cfg, "math_approx_mode", False):
        raise ValueError("ds41_kv_compressor: math_approx_mode must be False (precise exp / divide / rsqrt)")
    if len(shape) != 4 or shape[0] != 1 or shape[1] != 1:
        raise ValueError(f"ds41_kv_compressor: p must be [1, 1, rows, width], got {list(shape)}")
    ratio, rows = axes["ratio"], axes["rows"]
    n = rows // ratio
    if list(norm_weight.shape) != [1, 1, 1, D] or norm_weight.dtype != ttnn.bfloat16:
        raise ValueError(
            f"ds41_kv_compressor: norm_weight must be [1, 1, 1, {D}] bfloat16, got "
            f"{list(norm_weight.shape)} {norm_weight.dtype}"
        )
    if norm_weight.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("ds41_kv_compressor: norm_weight must be ROW_MAJOR")
    for name, t in (("cos", cos), ("sin", sin)):
        if list(t.shape) != [1, 1, n, ROPE] or t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(
                f"ds41_kv_compressor: {name} must be [1, 1, {n}, {ROPE}] bfloat16 TILE, got "
                f"{list(t.shape)} {t.dtype} {t.layout}"
            )
        tmc = t.memory_config()
        if tmc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or tmc.buffer_type != ttnn.BufferType.DRAM:
            raise ValueError(f"ds41_kv_compressor: {name} must be DRAM interleaved")
    wmc = norm_weight.memory_config()
    if wmc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or wmc.buffer_type != ttnn.BufferType.DRAM:
        raise ValueError("ds41_kv_compressor: norm_weight must be DRAM interleaved")
    if not isinstance(valid, int) or isinstance(valid, bool) or valid < 0 or valid > n:
        raise ValueError(f"ds41_kv_compressor: valid must be an int in [0, {n}], got {valid!r}")
    if not (float(eps) > 0.0):
        raise ValueError(f"ds41_kv_compressor: eps must be > 0, got {eps!r}")
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def ds41_kv_compressor(
    p: ttnn.Tensor,
    norm_weight: ttnn.Tensor,
    cos: ttnn.Tensor,
    sin: ttnn.Tensor,
    *,
    valid: int,
    eps: float,
    bf16_rounding: str = "rne",
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
):
    axes = validate(
        p,
        norm_weight,
        cos,
        sin,
        valid=valid,
        eps=eps,
        bf16_rounding=bf16_rounding,
        compute_kernel_config=compute_kernel_config,
    )
    cfg = compute_kernel_config or default_compute_kernel_config()
    ratio, rows = axes["ratio"], axes["rows"]
    n = rows // ratio
    device = p.device()

    latent = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    records = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n, RECORD_BYTES]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    descriptor = create_program_descriptor(
        p,
        norm_weight,
        cos,
        sin,
        latent,
        records,
        ratio=ratio,
        rows=rows,
        valid=int(valid),
        eps_bits=eps_bits,
        compute_config=cfg,
    )
    ttnn.generic_op([p, norm_weight, cos, sin, latent, records], descriptor)
    return latent, records
