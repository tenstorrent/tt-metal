# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def upload_projection(device, weight: torch.Tensor) -> ttnn.Tensor:
    """Transpose [out, in] for matmul, preserving leading group dimensions."""
    return ttnn.from_torch(weight.mT.contiguous(), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)


def projection_compute_config():
    return ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
