# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Replicated linear layer. Bias is supported, though MoonViT has none."""

from __future__ import annotations

import torch

import ttnn

from .bucket_config import Matmul2DBlocks, MatmulBlocks
from .module import Module, Parameter

# `activation_fn` names -> the unary op `ttnn.linear` applies for the same name.
_ACTIVATIONS = {
    "gelu": lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 0.0),  # exact erf GELU
    "gelu_tanh": lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH),
}


class Linear(Module):
    """`y = x @ W.T`, weight stored transposed as [in, out]; loads a torch `nn.Linear` state.

    The weight is DRAM interleaved; the input may be in DRAM or L1, and `memory_config` is the output's.
    `forward` takes `blocks`, since each bucket has its own (`bucket_config.OpConfigs`), and they pick the op:
    `bucket_config.MatmulBlocks` runs `ttnn.experimental.minimal_matmul` with those block sizes on the device's whole
    worker grid; `bucket_config.Matmul2DBlocks` runs `ttnn.linear` with a 2D multicast program config.

    `output_chunks` splits the output's columns into that many equal tensors, each in `memory_config`: the layer
    then runs `ttnn.experimental.minimal_matmul_split` with `blocks` (`MatmulBlocks`) and
    `forward` returns the list. No activation with it.

    `activation_fn` is `"gelu"` (exact) or `"gelu_tanh"`. It runs as a separate eltwise op on the
    matmul's output, as `ttnn.linear` applies it without a `core_grid`, not fused into the matmul.

    `output_dtype` sets the output's dtype (default: the input's). fp32 keeps the fp32 accumulator
    instead of rounding it to bf16; the layers that write the fp32 residual stream use it.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool,
        mesh_device: ttnn.MeshDevice,
        compute_kernel_config,
        memory_config: ttnn.MemoryConfig,
        activation_fn: str | None = None,
        output_dtype: ttnn.DataType | None = None,
        output_chunks: int | None = None,
    ) -> None:
        super().__init__()
        if activation_fn is not None and activation_fn not in _ACTIVATIONS:
            raise ValueError(f"activation_fn {activation_fn!r} is not one of {sorted(_ACTIVATIONS)}")
        if output_chunks is not None and activation_fn is not None:
            raise ValueError("output_chunks takes no activation_fn")
        self.in_features = in_features
        self.out_features = out_features
        self.mesh_device = mesh_device
        self.compute_kernel_config = compute_kernel_config
        self.activation_fn = activation_fn
        self.output_dtype = output_dtype
        self.output_chunks = output_chunks
        self.memory_config = memory_config
        self.weight = Parameter(shape=(in_features, out_features), device=mesh_device)
        self.bias = Parameter(shape=(1, out_features), device=mesh_device) if bias else None

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = state["weight"].transpose(0, 1)
        if "bias" in state:
            state["bias"] = state["bias"].reshape(1, -1)

    def _minimal_matmul_config(self, blocks: MatmulBlocks) -> ttnn.MinimalMatmulConfig:
        """`blocks` as the config of `minimal_matmul` or `minimal_matmul_split`, on the device's whole worker grid."""
        grid = self.mesh_device.compute_with_storage_grid_size()
        return ttnn.MinimalMatmulConfig(
            M_block_size=blocks.m,
            K_block_size=blocks.k,
            N_block_size=blocks.n,
            subblock_h=blocks.subblock_h,
            subblock_w=blocks.subblock_w,
            compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
        )

    def _linear_program_config(
        self, x: ttnn.Tensor, blocks: Matmul2DBlocks
    ) -> ttnn.MatmulMultiCoreReuseMultiCastProgramConfig:
        """`blocks` as `ttnn.linear`'s 2D program config, for the row count of `x`."""
        row_tiles = x.padded_shape[-2] // ttnn.TILE_SIZE
        per_core_rows = -(-row_tiles // blocks.grid_y)
        per_core_columns = -(-self.out_features // ttnn.TILE_SIZE // blocks.grid_x)
        # The output block must divide the per-core rows: the largest divisor no larger than `blocks`'.
        out_block_h = max(h for h in range(1, blocks.out_block_h + 1) if per_core_rows % h == 0)
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(blocks.grid_x, blocks.grid_y),
            in0_block_w=blocks.in0_block_w,
            out_subblock_h=blocks.subblock_h,
            out_subblock_w=blocks.subblock_w,
            out_block_h=out_block_h,
            out_block_w=blocks.out_block_w,
            per_core_M=per_core_rows,
            per_core_N=per_core_columns,
            transpose_mcast=False,
            fused_activation=None,
            fuse_batch=True,
        )

    def forward(self, x: ttnn.Tensor, blocks: MatmulBlocks | Matmul2DBlocks) -> ttnn.Tensor | list[ttnn.Tensor]:
        if self.output_chunks is not None:
            if not isinstance(blocks, MatmulBlocks):
                raise ValueError(f"output_chunks needs MatmulBlocks, got {blocks}")
            return ttnn.experimental.minimal_matmul_split(
                x,
                self.weight.data,
                chunks=self.output_chunks,
                bias_tensor=self.bias.data if self.bias is not None else None,
                config=self._minimal_matmul_config(blocks),
                memory_config=self.memory_config,
                dtype=self.output_dtype,
                compute_kernel_config=self.compute_kernel_config,
            )
        if isinstance(blocks, Matmul2DBlocks):
            y = ttnn.linear(
                x,
                self.weight.data,
                bias=self.bias.data if self.bias is not None else None,
                program_config=self._linear_program_config(x, blocks),
                memory_config=self.memory_config,
                dtype=self.output_dtype,
                compute_kernel_config=self.compute_kernel_config,
            )
        else:
            y = ttnn.experimental.minimal_matmul(
                x,
                self.weight.data,
                bias_tensor=self.bias.data if self.bias is not None else None,
                config=self._minimal_matmul_config(blocks),
                memory_config=self.memory_config,
                dtype=self.output_dtype,
                compute_kernel_config=self.compute_kernel_config,
            )
        if self.activation_fn is None:
            return y
        out = ttnn.unary_chain(y, [_ACTIVATIONS[self.activation_fn]()], memory_config=self.memory_config)
        ttnn.deallocate(y)
        return out
