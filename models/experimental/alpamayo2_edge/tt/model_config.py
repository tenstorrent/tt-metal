# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Precision, kernel and layout settings for the TTNN vision tower."""

import math

import ttnn

TILE = 32
WEIGHT_DTYPE = ttnn.bfloat8_b
# Activations stay in L1 for the whole forward; weights stream from DRAM.
ACTIVATION_MEMORY_CONFIG = ttnn.L1_MEMORY_CONFIG
# Frames run through the tower in groups of at most this many patches, so a group's
# largest live set (the fused QKV output next to the split heads) fits in L1.
GROUP_MAX_PATCHES = 4096
# Fast GELU, fused into the matmul, for both the encoder MLP (tanh GELU in the reference) and the
# projector (erf GELU).
ACTIVATION = ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 1.0)
# Small enough that SDPA's circular buffers fit below a group's activations in L1.
SDPA_CHUNK = 128
# Rows per matmul pass; bounds each core's output block so the circular buffers fit in L1.
MATMUL_ROWS = 1024
PROJECTOR_MATMUL_ROWS = 256
# The projector folds four rows into one, and the result must still be whole tiles.
MERGE_ROWS = 4
SEQ_ALIGN = math.lcm(SDPA_CHUNK, MERGE_ROWS * TILE, MATMUL_ROWS)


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
