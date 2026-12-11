# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN linear-branch operations on device: frame statistics, fp32-grade split matmuls and the boundary-state
gather (the solve and the scans are kernels, `kernels_openvdn`).

Reference: OpenVDN/vdn-minimax-h3 @e262cb57, `src/models/linear_attention/{scan,delta_rule}.py`.

Precision. The reference keeps `A`, the inverse and the scan in fp32. An fp32 multiply through the FPU keeps only
~11 significand bits (see `MiniMaxH3.md`, "Audio decode precision"), which is not enough to invert `I + A` with a
condition number up to ~1000. Every fp32 product here is therefore split: an fp32 operand becomes `hi = bf16(x)`
plus bf16 residuals, and the partial products are summed in fp32 (`split_matmul`). Measured on Blackhole, a
bf16 x bf16 -> fp32 matmul is itself accurate only to ~3e-4 relative to |a||b| (not exact), which is the floor of
everything here.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

import ttnn

from ....utils import tensor


def compute_config(device: ttnn.MeshDevice) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def split_bf16(x: ttnn.Tensor, parts: int) -> list[ttnn.Tensor]:
    """`x ~= sum(parts)`, each part bf16: `hi = bf16(x)`, then bf16 of each remaining residual. A bf16 input is
    returned as is."""
    if x.dtype == ttnn.bfloat16:
        return [x]
    out = []
    residual = x
    for i in range(parts):
        part = ttnn.typecast(residual, ttnn.bfloat16)
        out.append(part)
        if i < parts - 1:
            residual = ttnn.subtract(residual, ttnn.typecast(part, ttnn.float32))
    return out


def split_matmul(
    a: ttnn.Tensor | list[ttnn.Tensor],
    b: ttnn.Tensor | list[ttnn.Tensor],
    *,
    config: ttnn.DeviceComputeKernelConfig,
) -> ttnn.Tensor:
    """fp32-grade `a @ b`: both operands split into bf16 hi/lo parts, cross terms below the leading residual
    dropped."""
    a_parts = a if isinstance(a, list) else split_bf16(a, 2)
    b_parts = b if isinstance(b, list) else split_bf16(b, 2)
    keep = max(len(a_parts), len(b_parts))
    out = None
    for i, ai in enumerate(a_parts):
        for j, bj in enumerate(b_parts):
            if i + j >= keep:
                continue
            term = ttnn.matmul(ai, bj, dtype=ttnn.float32, compute_kernel_config=config)
            out = term if out is None else ttnn.add(out, term)
    return out


#: `(id(device), ...) -> (device, tensor)`. Holding the device keeps its id from being reused by a later device.
_constants: dict[tuple, tuple[ttnn.MeshDevice, ttnn.Tensor]] = {}


def cached(device: ttnn.MeshDevice, key: tuple, make) -> ttnn.Tensor:
    key = (id(device), *key)
    if key not in _constants:
        _constants[key] = (device, make())
    return _constants[key][1]


def release(device: ttnn.MeshDevice) -> None:
    """Free every tensor cached for `device`; the next use makes them again. Some are per sequence length."""
    for key in [k for k in _constants if k[0] == id(device)]:
        ttnn.deallocate(_constants.pop(key)[1])


def constant(device: ttnn.MeshDevice, key: tuple, make, dtype: ttnn.DataType) -> ttnn.Tensor:
    """A host-built constant uploaded once per device (no host writes per call, so a forward can be traced)."""
    return cached(device, (dtype, *key), lambda: tensor.from_torch(make(), device=device, dtype=dtype))


def zeros(
    device: ttnn.MeshDevice, shape: Sequence[int], dtype: ttnn.DataType, layout: ttnn.Layout = ttnn.TILE_LAYOUT
) -> ttnn.Tensor:
    """A zero tensor made once per device, shape, dtype and layout and reused (read-only)."""
    return cached(
        device,
        ("zeros", tuple(shape), dtype, layout),
        lambda: ttnn.zeros(list(shape), dtype=dtype, layout=layout, device=device),
    )


def _transpose(x: ttnn.Tensor) -> ttnn.Tensor:
    return ttnn.transpose(x, -2, -1)


def rows_to_heads(rows: ttnn.Tensor, num_frames: int, num_heads: int, head_dim: int) -> ttnn.Tensor:
    """`[1, 1, F, H*d]` -> `[F, H, 1, d]`: the per-frame, per-key-channel vectors (alpha, bridges) as row
    broadcasts over a `[F, H, d_v, d_k]` bank."""
    rows = ttnn.to_layout(rows, ttnn.ROW_MAJOR_LAYOUT)
    rows = ttnn.reshape(rows, [num_frames, num_heads, 1, head_dim])
    return ttnn.to_layout(rows, ttnn.TILE_LAYOUT)


def frame_statistics(
    key: ttnn.Tensor, value: ttnn.Tensor, beta: ttnn.Tensor, *, config: ttnn.DeviceComputeKernelConfig
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """Per frame and head: `A = K^T diag(beta) K` (fp32, symmetrised) and `B = V^T diag(beta) K` (bf16 operands,
    fp32 result), as in the reference's `_frame_statistics_pass` with `a_fp32=True`.

    key, value: `[F, H, S, d]` bf16. beta: `[F, H, S, 1]` bf16. Returns `[F, H, d, d]` fp32 twice.

    `k * beta` of two bf16 values has at most 16 significant bits, so its two bf16 parts hold it exactly and `A` is
    exact up to fp32 accumulation.
    """
    scaled = ttnn.multiply(ttnn.typecast(key, ttnn.float32), ttnn.typecast(beta, ttnn.float32))
    a = split_matmul([_transpose(p) for p in split_bf16(scaled, 2)], key, config=config)
    a = ttnn.multiply(ttnn.add(a, _transpose(a)), 0.5)

    value_beta = ttnn.multiply(value, beta)  # bf16, as the reference's `vf * beta`
    b = ttnn.matmul(_transpose(value_beta), key, dtype=ttnn.float32, compute_kernel_config=config)
    return a, b


def gather_indices(bounds: Sequence[tuple[int, int]], num_frames: int) -> dict[str, list]:
    """Host copy of the reference's `_gather_indices`."""
    last_before = [lo - 1 for lo, _ in bounds]
    first_after = [hi + 1 for _, hi in bounds]
    return dict(
        before_idx=[max(i, 0) for i in last_before],
        after_idx=[min(i, num_frames - 1) for i in first_after],
        has_before=[i >= 0 for i in last_before],
        has_after=[i < num_frames for i in first_after],
        bridge_before=[max(i + 1, 0) for i in last_before],
        bridge_after=[min(i, num_frames) for i in first_after],
    )


def bridge_matrices(bounds: Sequence[tuple[int, int]], num_frames: int) -> tuple[torch.Tensor, torch.Tensor]:
    """0/1 matrices `[F, F]` whose product with `log(alpha)` gives the reference's bridge exponents:
    before: `sum_{u = bridge_before[t]}^{t}`, after: `sum_{u = t}^{bridge_after[t] - 1}` (the reference's differences
    of the exclusive log-prefix sum)."""
    idx = gather_indices(bounds, num_frames)
    before = torch.zeros(num_frames, num_frames)
    after = torch.zeros(num_frames, num_frames)
    for t in range(num_frames):
        before[t, idx["bridge_before"][t] : t + 1] = 1.0
        after[t, t : idx["bridge_after"][t]] = 1.0
    return before, after


def gather_linear_state(
    prefix: ttnn.Tensor,
    suffix: ttnn.Tensor,
    alpha_rows: ttnn.Tensor,
    bounds: Sequence[tuple[int, int]],
    *,
    text_state: ttnn.Tensor | None = None,
    config: ttnn.DeviceComputeKernelConfig,
) -> ttnn.Tensor:
    """`gather_linear_state` with `bridge="alpha"`: per query frame, the states just outside its window, decayed
    in to it. prefix, suffix: `[F, H, d_v, d_k]` fp32. alpha_rows: `[1, 1, F, H*d]` fp32. Returns
    `[F, H, d_v, d_k]` fp32.

    The window bounds are static per shape, so the gather is slices, and the bridge exponents are a 0/1 matrix
    times `log(alpha)` (split three ways, so the sums are fp32-exact).
    """
    num_frames, heads, dv, dk = prefix.shape
    device = prefix.device()
    idx = gather_indices(bounds, num_frames)
    outside = text_state if text_state is not None else zeros(device, [1, heads, dv, dk], prefix.dtype)

    def pick(bank: ttnn.Tensor, rows: list[int], valid: list[bool]) -> ttnn.Tensor:
        cache = {}
        picked = []
        for r, ok in zip(rows, valid):
            if not ok:
                picked.append(outside)
                continue
            if r not in cache:
                cache[r] = ttnn.slice(bank, [r, 0, 0, 0], [r + 1, heads, dv, dk])
            picked.append(cache[r])
        return ttnn.concat(picked, dim=0)

    before = pick(prefix, idx["before_idx"], idx["has_before"])
    after = pick(suffix, idx["after_idx"], idx["has_after"])

    log_alpha = ttnn.log(ttnn.clamp(alpha_rows, min=1e-12))
    log_parts = split_bf16(log_alpha, 3)
    exps = []
    for side in (0, 1):
        sel_tt = constant(
            device,
            ("bridge", side, tuple(bounds), num_frames),
            lambda: bridge_matrices(bounds, num_frames)[side].reshape(1, 1, num_frames, num_frames),
            ttnn.bfloat16,
        )
        exps.append(split_matmul(sel_tt, log_parts, config=config))
    bridge_before, bridge_after = (rows_to_heads(ttnn.exp(e), num_frames, heads, dk) for e in exps)

    return ttnn.add(ttnn.multiply(before, bridge_before), ttnn.multiply(after, bridge_after))
