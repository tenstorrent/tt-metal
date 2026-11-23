# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Precision and weight formats shared by the TTNN vision tower and language model.

Activations are bf16 and weights bfloat8_b; every op runs at HiFi2. Matmuls and norms
accumulate in fp32.
"""

import math

import torch.nn.functional as F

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


def linear_weight(state_dict, name, in_features=None, out_features=None):
    """HF ``[out, in]`` weight -> ``[in, out]``, zero-padded to the given sizes."""
    w = state_dict[f"{name}.weight"].T
    in_pad = (in_features or w.shape[0]) - w.shape[0]
    out_pad = (out_features or w.shape[1]) - w.shape[1]
    return F.pad(w, (0, out_pad, 0, in_pad)).contiguous()


def linear_bias(state_dict, name, out_features=None):
    b = state_dict[f"{name}.bias"]
    return F.pad(b, (0, (out_features or b.shape[0]) - b.shape[0]))


def as_weight(tensor, device):
    """A ``[in, out]`` matmul weight, tiled in DRAM."""
    return ttnn.as_tensor(
        tensor, dtype=WEIGHT_DTYPE, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def as_bias(tensor, device):
    """A ``[n]`` bias as ``[1, n]`` bf16 tiles in DRAM; biases stay bf16 whatever the weight format."""
    return ttnn.as_tensor(
        tensor.reshape(1, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
