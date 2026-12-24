# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def upload_projection(device, weight: torch.Tensor, *, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    """Transpose [out, in] for matmul, preserving leading group dimensions."""
    if dtype == ttnn.bfloat8_b:
        # Quantize once from the decoded checkpoint, without a BF16 intermediate.
        weight = weight.float()
    return ttnn.from_torch(weight.mT.contiguous(), dtype=dtype, device=device, layout=ttnn.TILE_LAYOUT)


def projection_compute_config(*, weight_dtype=ttnn.bfloat16):
    return ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2 if weight_dtype == ttnn.bfloat8_b else ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
