# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""``x @ w + b`` with an optional fused activation, on the 2D multicast matmul.

Activations live in L1, where the matmul's circular buffers have to fit next to
them. A linear given ``sharded`` block sizes writes its output block-sharded on the
residual grid, reading its input sharded or interleaved. Any other runs on
interleaved L1 with each core's output block ``per_core_M x per_core_N`` tiles, so
its rows run in chunks of ``max_rows``: the batch dimension of the reshaped input,
which the matmul walks with the same blocks.
"""

import math

import torch.nn.functional as F

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    MATMUL_ROWS,
    TILE,
    WEIGHT_DTYPE,
    as_weight,
    ShardedMatmul,
    largest_divisor,
    matmul_compute_config,
    sharded_matmul_program_config,
    sharded_memory_config,
)

# With fp32 accumulation the destination register holds four tiles.
MAX_SUBBLOCK_TILES = 4
MAX_IN0_BLOCK_W = 4


def linear_weight(state_dict, name, in_features=None, out_features=None):
    """HF ``[out, in]`` weight -> ``[in, out]``, zero-padded to the given sizes."""
    w = state_dict[f"{name}.weight"].T
    in_pad = (in_features or w.shape[0]) - w.shape[0]
    out_pad = (out_features or w.shape[1]) - w.shape[1]
    return F.pad(w, (0, out_pad, 0, in_pad)).contiguous()


def linear_bias(state_dict, name, out_features=None):
    b = state_dict[f"{name}.bias"]
    return F.pad(b, (0, (out_features or b.shape[0]) - b.shape[0]))


def matmul_program_config(grid, rows: int, k: int, n: int, fused_activation=None):
    mt, kt, nt = rows // TILE, k // TILE, n // TILE
    per_core_M = math.ceil(mt / grid.y)
    per_core_N = math.ceil(nt / grid.x)
    subblock_h, subblock_w = max(
        (
            (h, w)
            for h in range(1, per_core_M + 1)
            for w in range(1, per_core_N + 1)
            if per_core_M % h == 0 and per_core_N % w == 0 and h * w <= MAX_SUBBLOCK_TILES
        ),
        key=lambda hw: (hw[0] * hw[1], hw[1]),
    )
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        # Only as many rows and columns of cores as the blocks need.
        compute_with_storage_grid_size=(math.ceil(nt / per_core_N), math.ceil(mt / per_core_M)),
        in0_block_w=largest_divisor(kt, MAX_IN0_BLOCK_W),
        out_subblock_h=subblock_h,
        out_subblock_w=subblock_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fused_activation=fused_activation,
        fuse_batch=False,
    )


class TtLinear(LightweightModule):
    def __init__(
        self,
        device,
        weight,
        bias,
        activation=None,
        max_rows=MATMUL_ROWS,
        weight_dtype=WEIGHT_DTYPE,
        sharded: ShardedMatmul | None = None,
    ):
        """``weight`` is ``[in, out]`` and ``bias`` ``[out]``, both already padded to whole tiles."""
        super().__init__()
        self.k, self.n = weight.shape
        self.weight = as_weight(weight, device, weight_dtype)
        self.bias = as_weight(bias, device)
        self.activation = activation
        self.max_rows = max_rows
        self.sharded = sharded
        self.grid = device.compute_with_storage_grid_size()
        self.compute_config = matmul_compute_config(device)

    def forward(self, x):
        rows = x.shape[-2]
        if self.sharded:
            return ttnn.linear(
                x,
                self.weight,
                bias=self.bias,
                dtype=ttnn.bfloat16,
                memory_config=sharded_memory_config(rows, self.n),
                program_config=sharded_matmul_program_config(rows, self.n, self.sharded, self.activation),
                compute_kernel_config=self.compute_config,
            )
        chunk = min(rows, self.max_rows)
        assert rows % chunk == 0, f"{rows} rows do not split into chunks of {chunk}"
        if rows > chunk:
            x = ttnn.reshape(x, (1, rows // chunk, chunk, self.k))
        out = ttnn.linear(
            x,
            self.weight,
            bias=self.bias,
            dtype=ttnn.bfloat16,
            memory_config=ACTIVATION_MEMORY_CONFIG,
            program_config=matmul_program_config(self.grid, chunk, self.k, self.n, self.activation),
            compute_kernel_config=self.compute_config,
        )
        if rows > chunk:
            out = ttnn.reshape(out, (1, 1, rows, self.n))
        return out
