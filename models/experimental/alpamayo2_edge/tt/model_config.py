# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Precision shared by the TTNN vision tower and language model.

Activations are bf16. Matmul weights are bfloat8_b; norm weights, biases and the embedding and
rotary tables are bf16. Every op runs at HiFi2 but the
prefill's last-token selection, a copy that HiFi4 keeps exact. Matmuls and norms accumulate in fp32, SDPA in bf16.
"""

import math

import ttnn

TILE = 32
WEIGHT_DTYPE = ttnn.bfloat8_b


def round_up_to_tile(n: int) -> int:
    return math.ceil(n / TILE) * TILE


def matmul_compute_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def norm_compute_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def sdpa_compute_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
