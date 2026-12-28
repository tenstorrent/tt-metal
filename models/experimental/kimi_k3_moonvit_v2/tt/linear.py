# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Replicated linear layer. Bias is supported, though MoonViT has none."""

from __future__ import annotations

import torch

import ttnn

from .model_config import Matmul2DBlocks, MatmulBlocks
from .module import Module, Parameter

# `activation_fn` names -> the unary op `ttnn.linear` applies for the same name.
_ACTIVATIONS = {
    "gelu": lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 0.0),  # exact erf GELU
    "gelu_tanh": lambda: ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH),
}


def _largest_divisor(value: int, cap: int) -> int:
    """The largest divisor of `value` no larger than `cap` (1 if none divides it below `cap`)."""
    for divisor in range(min(value, cap), 0, -1):
        if value % divisor == 0:
            return divisor
    return 1


def _fit_2d_blocks(
    blocks: Matmul2DBlocks,
    device_grid_x: int,
    device_grid_y: int,
    row_tiles: int,
    out_features_tiles: int,
    in_features_tiles: int,
) -> Matmul2DBlocks:
    """`blocks` fit to a device's worker grid: the grid is capped to the device, and each per-core
    block size shrinks to the largest value that still divides it. A grid at least as large as the
    tuned one returns the tuned blocks unchanged."""
    grid_x = min(blocks.grid_x, device_grid_x)
    grid_y = min(blocks.grid_y, device_grid_y)
    per_core_rows = -(-row_tiles // grid_y)
    per_core_columns = -(-out_features_tiles // grid_x)
    out_block_h = _largest_divisor(per_core_rows, blocks.out_block_h)
    out_block_w = _largest_divisor(per_core_columns, blocks.out_block_w)
    in0_block_w = _largest_divisor(in_features_tiles, blocks.in0_block_w)
    subblock_h = _largest_divisor(out_block_h, blocks.subblock_h)
    subblock_w = _largest_divisor(out_block_w, blocks.subblock_w)
    # fp32 accumulation holds at most 4 subblock tiles in the destination register.
    while subblock_h * subblock_w > 4 and (subblock_h > 1 or subblock_w > 1):
        if subblock_w >= subblock_h and subblock_w > 1:
            subblock_w = _largest_divisor(out_block_w, subblock_w - 1)
        else:
            subblock_h = _largest_divisor(out_block_h, subblock_h - 1)
    return Matmul2DBlocks(
        grid_x=grid_x,
        grid_y=grid_y,
        in0_block_w=in0_block_w,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        out_block_h=out_block_h,
        out_block_w=out_block_w,
    )


# `model_config` swept the `MatmulBlocks` on a 12x10 worker grid.
_TUNED_CORES = 12 * 10


def _fit_l1_output_blocks(blocks: MatmulBlocks, device_cores: int) -> MatmulBlocks:
    """`blocks` for an L1 output on a device with `device_cores` workers. Fewer cores than the tuned grid
    leave a larger share of the output on each core and less L1 for the matmul's circular buffers, so the
    row block shrinks with the core count, in whole subblocks. The tuned grid keeps the tuned blocks."""
    m = blocks.m * min(device_cores, _TUNED_CORES) // _TUNED_CORES
    return blocks._replace(m=max(m // blocks.subblock_h, 1) * blocks.subblock_h)


class Linear(Module):
    """`y = x @ W.T`, weight stored transposed as [in, out]; loads a torch `nn.Linear` state.

    The weight is DRAM interleaved; the input may be in DRAM or L1, and `memory_config` is the output's.
    `blocks` picks the op: `model_config.MatmulBlocks`
    runs `ttnn.experimental.minimal_matmul` with those block sizes on the device's whole worker grid;
    `model_config.Matmul2DBlocks` runs `ttnn.linear` with a 2D multicast program config; without it,
    `minimal_matmul` picks its defaults.

    `output_chunks` splits the output's columns into that many equal tensors, each in `memory_config`: the layer
    then runs `ttnn.experimental.minimal_matmul_split` with `blocks` (`MatmulBlocks`, swept for that op) and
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
        blocks: MatmulBlocks | Matmul2DBlocks | None = None,
        output_chunks: int | None = None,
    ) -> None:
        super().__init__()
        if activation_fn is not None and activation_fn not in _ACTIVATIONS:
            raise ValueError(f"activation_fn {activation_fn!r} is not one of {sorted(_ACTIVATIONS)}")
        if output_chunks is not None and (not isinstance(blocks, MatmulBlocks) or activation_fn is not None):
            raise ValueError("output_chunks needs MatmulBlocks blocks and no activation_fn")
        self.in_features = in_features
        self.out_features = out_features
        self.mesh_device = mesh_device
        self.compute_kernel_config = compute_kernel_config
        self.activation_fn = activation_fn
        self.output_dtype = output_dtype
        self.blocks = blocks
        self.output_chunks = output_chunks
        self.memory_config = memory_config
        self.weight = Parameter(shape=(in_features, out_features), device=mesh_device)
        self.bias = Parameter(shape=(1, out_features), device=mesh_device) if bias else None
        # Built on the first forward: it reads the device grid, and construction stays device-free
        # (test_module.py builds the tree on a stand-in device).
        self._cached_minimal_matmul_config: ttnn.MinimalMatmulConfig | None = None
        self._cached_minimal_matmul_split_config: ttnn.MinimalMatmulConfig | None = None
        # `ttnn.linear` 2D program configs by input row count, in tiles.
        self._linear_program_configs: dict[int, ttnn.MatmulMultiCoreReuseMultiCastProgramConfig] = {}

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = state["weight"].transpose(0, 1)
        if "bias" in state:
            state["bias"] = state["bias"].reshape(1, -1)

    def _blocks_config(self) -> ttnn.MinimalMatmulConfig:
        """`blocks` as a `MinimalMatmulConfig` on the device's whole worker grid."""
        grid = self.mesh_device.compute_with_storage_grid_size()
        blocks = self.blocks
        if self.memory_config.buffer_type == ttnn.BufferType.L1:
            blocks = _fit_l1_output_blocks(blocks, grid.x * grid.y)
        return ttnn.MinimalMatmulConfig(
            M_block_size=blocks.m,
            K_block_size=blocks.k,
            N_block_size=blocks.n,
            subblock_h=blocks.subblock_h,
            subblock_w=blocks.subblock_w,
            compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
        )

    def _minimal_matmul_config(self) -> ttnn.MinimalMatmulConfig | None:
        """The `minimal_matmul` config: `blocks` when they are `MatmulBlocks`, else the op's defaults (None)."""
        if isinstance(self.blocks, MatmulBlocks) and self._cached_minimal_matmul_config is None:
            self._cached_minimal_matmul_config = self._blocks_config()
        return self._cached_minimal_matmul_config

    def _minimal_matmul_split_config(self) -> ttnn.MinimalMatmulConfig:
        """The `minimal_matmul_split` config (`output_chunks` set): `blocks`, swept for that op."""
        if self._cached_minimal_matmul_split_config is None:
            self._cached_minimal_matmul_split_config = self._blocks_config()
        return self._cached_minimal_matmul_split_config

    def _linear_program_config(self, x: ttnn.Tensor) -> ttnn.MatmulMultiCoreReuseMultiCastProgramConfig:
        """The `ttnn.linear` 2D program config for `x`'s row count, with `blocks` fit to the device grid."""
        row_tiles = x.padded_shape[-2] // ttnn.TILE_SIZE
        if row_tiles not in self._linear_program_configs:
            device_grid = self.mesh_device.compute_with_storage_grid_size()
            fitted = _fit_2d_blocks(
                self.blocks,
                device_grid.x,
                device_grid.y,
                row_tiles,
                -(-self.out_features // ttnn.TILE_SIZE),
                -(-self.in_features // ttnn.TILE_SIZE),
            )
            per_core_rows = -(-row_tiles // fitted.grid_y)
            per_core_columns = -(-self.out_features // ttnn.TILE_SIZE // fitted.grid_x)
            self._linear_program_configs[row_tiles] = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(fitted.grid_x, fitted.grid_y),
                in0_block_w=fitted.in0_block_w,
                out_subblock_h=fitted.subblock_h,
                out_subblock_w=fitted.subblock_w,
                out_block_h=fitted.out_block_h,
                out_block_w=fitted.out_block_w,
                per_core_M=per_core_rows,
                per_core_N=per_core_columns,
                transpose_mcast=False,
                fused_activation=None,
                fuse_batch=True,
            )
        return self._linear_program_configs[row_tiles]

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor | list[ttnn.Tensor]:
        if self.output_chunks is not None:
            return ttnn.experimental.minimal_matmul_split(
                x,
                self.weight.data,
                chunks=self.output_chunks,
                bias_tensor=self.bias.data if self.bias is not None else None,
                config=self._minimal_matmul_split_config(),
                memory_config=self.memory_config,
                dtype=self.output_dtype,
                compute_kernel_config=self.compute_kernel_config,
            )
        if isinstance(self.blocks, Matmul2DBlocks):
            y = ttnn.linear(
                x,
                self.weight.data,
                bias=self.bias.data if self.bias is not None else None,
                program_config=self._linear_program_config(x),
                memory_config=self.memory_config,
                dtype=self.output_dtype,
                compute_kernel_config=self.compute_kernel_config,
            )
        else:
            y = ttnn.experimental.minimal_matmul(
                x,
                self.weight.data,
                bias_tensor=self.bias.data if self.bias is not None else None,
                config=self._minimal_matmul_config(),
                memory_config=self.memory_config,
                dtype=self.output_dtype,
                compute_kernel_config=self.compute_kernel_config,
            )
        if self.activation_fn is None:
            return y
        out = ttnn.unary_chain(y, [_ACTIVATIONS[self.activation_fn]()], memory_config=self.memory_config)
        ttnn.deallocate(y)
        return out
