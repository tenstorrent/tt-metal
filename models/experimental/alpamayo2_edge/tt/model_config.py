# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Precision, kernel and layout settings for the TTNN vision tower."""

import math

import ttnn

TILE = 32
WEIGHT_DTYPE = ttnn.bfloat8_b
# Fast GELU for both the encoder MLP (tanh GELU in the reference) and the projector (erf GELU).
ACTIVATION = "gelu_approx"
SDPA_CHUNK = 256
# The projector folds four rows into one, and the result must still be whole tiles.
MERGE_ROWS = 4
SEQ_ALIGN = math.lcm(SDPA_CHUNK, MERGE_ROWS * TILE)


def padded_seq_len(num_patches: int) -> int:
    return math.ceil(num_patches / SEQ_ALIGN) * SEQ_ALIGN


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
        math_fidelity=ttnn.MathFidelity.HiFi4,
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


def sdpa_program_config(device):
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=SDPA_CHUNK,
        k_chunk_size=SDPA_CHUNK,
        exp_approx_mode=False,
    )


def as_weight(tensor, device, dtype=WEIGHT_DTYPE):
    """A ``[in, out]`` matmul weight or a ``[n]`` bias, tiled in DRAM."""
    if tensor.ndim == 1:
        tensor = tensor.reshape(1, -1)
        dtype = ttnn.bfloat16
    return ttnn.as_tensor(
        tensor,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
