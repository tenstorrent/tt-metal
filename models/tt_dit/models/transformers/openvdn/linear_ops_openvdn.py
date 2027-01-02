# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-side helpers of the OpenVDN linear branch: per-device cached constants and the boundary-gather geometry
(the computations themselves are kernels, `kernels_openvdn`).

Reference: OpenVDN/vdn-minimax-h3 @e262cb57, `src/models/linear_attention/scan.py`.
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
