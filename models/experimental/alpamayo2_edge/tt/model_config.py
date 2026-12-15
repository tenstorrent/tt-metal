# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Precision and program-config helpers shared by the TTNN vision tower, language model and action expert.

Activations are bf16, except the expert's flow actions, which stay fp32 (``tt/expert/model_config.py``).
Matmul weights are bfloat8_b; norm weights, biases and the embedding and rotary tables are bf16. Every op
runs at HiFi2. Matmuls and norms accumulate in fp32, SDPA in bf16.
"""

import math

import ttnn

TILE = 32
WEIGHT_DTYPE = ttnn.bfloat8_b
# Output tiles the destination register holds with fp32 accumulation (``fp32_dest_acc_en`` in
# ``matmul_compute_config`` and ``norm_compute_config``), the bound on an output subblock.
DEST_TILES = 4
# The decoder MLPs' ``relu(x) ** 2``; prefill fuses the relu into fc1 and squares after it.
RELU = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
RELU_SQUARE = [RELU, ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]
# Device memory for the prefill's, the decode step's and the flow's recorded commands: headroom, not a
# measured size.
TRACE_REGION_SIZE = 512 << 20


def round_up_to_tile(n: int) -> int:
    return math.ceil(n / TILE) * TILE


def largest_divisor(n: int, limit: int) -> int:
    return max(d for d in range(1, limit + 1) if n % d == 0)


def sdpa_program_config(device, q_chunk: int, k_chunk: int) -> ttnn.SDPAProgramConfig:
    """On the whole grid; zero chunk sizes let the decode op pick them for the cache length."""
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
        exp_approx_mode=False,
    )


def sharded_norm_program_config(grid: tuple[int, int], block_h: int, block_w: int):
    """A norm over block shards of ``block_h`` x ``block_w`` tiles on ``grid`` (x, y), writing the same shards."""
    return ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=grid,
        subblock_w=largest_divisor(block_w, DEST_TILES),
        block_h=block_h,
        block_w=block_w,
        inplace=False,
    )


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
