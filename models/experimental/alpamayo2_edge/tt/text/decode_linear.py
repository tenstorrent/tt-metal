# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""``x @ w`` for one decode token on the DRAM-sharded matmul.

A decode matmul reads its whole weight for one tile row of activations, so it is bound by
DRAM bandwidth. The weight is width-sharded over the DRAM banks, and several cores next to
each bank split its columns (the multi-core pipeline). The activation is width-sharded in L1
over the input's columns, and so is the output, over the output's columns.
"""

import math

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.matmul_config import DecodeMatmulConfig
from models.experimental.alpamayo2_edge.tt.model_config import TILE, WEIGHT_DTYPE, matmul_compute_config
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_ROWS, width_sharded_memory_config


class TtDecodeLinear(LightweightModule):
    def __init__(self, device, weight, config: DecodeMatmulConfig):
        """``weight`` is ``[in, out]``."""
        super().__init__()
        self.k, self.n = weight.shape
        output_cores = config.output_cores or config.input_cores
        assert (
            self.k % (TILE * config.input_cores) == 0
        ), f"{self.k} inputs do not split over {config.input_cores} cores"
        # The matmul writes its output on as many cores as its per-core width fills, which is output_cores
        # only when the output tiles split evenly over them.
        assert self.n % (TILE * output_cores) == 0, f"{self.n} outputs do not split over {output_cores} cores"
        banks = device.dram_grid_size().x
        # The DRAM shards cover the output columns padded to a whole tile per bank; the tensor keeps its width.
        shard_width = math.ceil(self.n / (TILE * banks)) * TILE
        dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
        self.weight = ttnn.as_tensor(
            weight,
            dtype=WEIGHT_DTYPE,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.DRAM,
                ttnn.ShardSpec(dram_grid, (self.k, shard_width), ttnn.ShardOrientation.ROW_MAJOR),
            ),
        )
        self.input_memory_config = width_sharded_memory_config(device, self.k, config.input_cores)
        # The pipeline takes no fused activation; the caller runs it on the output.
        self.program_config = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=config.in0_block_w,
            per_core_M=DECODE_ROWS // TILE,
            per_core_N=self.n // TILE // output_cores,
            fused_activation=None,
            num_workers_per_dram_bank=config.workers_per_bank,
            use_multicore_pipeline=True,
        )
        self.compute_config = matmul_compute_config(device)

    def forward(self, x):
        """``x`` ``[1, 1, DECODE_ROWS, in]``, L1 interleaved or already sharded as ``input_memory_config``;
        returns ``[1, 1, DECODE_ROWS, out]`` width-sharded in L1. Does not consume ``x``."""
        if x.is_sharded():
            assert (
                x.memory_config() == self.input_memory_config
            ), f"input sharded as {x.memory_config()}, the matmul reads {self.input_memory_config}"
            sharded = x
        else:
            sharded = ttnn.interleaved_to_sharded(x, self.input_memory_config)
        out = ttnn.linear(
            sharded,
            self.weight,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.program_config,
            compute_kernel_config=self.compute_config,
        )
        if sharded is not x:
            ttnn.deallocate(sharded)
        return out
