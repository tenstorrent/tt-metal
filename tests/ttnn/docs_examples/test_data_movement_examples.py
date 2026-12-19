# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import ttnn
import torch
from loguru import logger
from tt_py_test_utils_common.utility_functions import is_quasar


def test_unsqueeze_to_4D(device):
    # Create a rank-2 tensor
    input_tensor = ttnn.rand((32, 64), dtype=ttnn.bfloat16, device=device)

    # Add dimensions of size 1 in front until the tensor has rank 4
    output_tensor = ttnn.unsqueeze_to_4D(input_tensor)
    logger.debug(f"Output Tensor Shape: {output_tensor.shape}")  # Shape([1, 1, 32, 64])


def test_view(device):
    # Create a TILE tensor of shape [2, 1, 64, 32]
    input_tensor = ttnn.rand((2, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # View it as [128, 32]: the last dimension stays 32, and 64 and 128 are multiples of 32
    output_tensor = ttnn.view(input_tensor, (128, 32))
    logger.debug(f"View Shape: {output_tensor.shape}")  # Shape([128, 32])
    logger.debug(f"Same buffer: {output_tensor.buffer_address() == input_tensor.buffer_address()}")  # True


def test_concat(device):
    # Create two tensors to concatenate
    tensor1 = ttnn.rand([1, 1, 64, 32], dtype=ttnn.bfloat16, device=device)
    tensor2 = ttnn.rand([1, 1, 64, 32], dtype=ttnn.bfloat16, device=device)

    # Concatenate along dimension 3
    concatenated_tensor = ttnn.concat([tensor1, tensor2], dim=3)
    logger.debug(f"Concatenated Tensor Shape: {concatenated_tensor.shape}")  # Shape([1, 1, 64, 64])


def test_assign(device):
    # Create a tensor in DRAM
    input_tensor = ttnn.rand((1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Copy the tensor into a new tensor in L1
    output_tensor = ttnn.assign(input_tensor, memory_config=ttnn.L1_MEMORY_CONFIG)
    logger.debug(f"Assigned Tensor Shape: {output_tensor.shape}")  # Shape([1, 1, 64, 32])


def test_nonzero(device):
    # Create a rank-4 tensor with three non-zero elements
    input_tensor = torch.zeros((1, 1, 1, 32), dtype=torch.bfloat16)
    input_tensor[0, 0, 0, [3, 10, 20]] = 1
    input_tensor_ttnn = ttnn.from_torch(input_tensor, device=device)

    # Find the non-zero elements: the first output holds the count, the second the (n, c, h, w) indices
    count_tensor, indices_tensor = ttnn.nonzero(input_tensor_ttnn)
    count = int(ttnn.to_torch(count_tensor)[0, 0, 0, 0])
    indices = ttnn.to_torch(indices_tensor)[0, 0, 0, : 4 * count].reshape(count, 4)
    logger.debug(f"Non-zero count: {count}")  # 3
    logger.debug(f"Non-zero indices: {indices.tolist()}")  # [[0, 0, 0, 3], [0, 0, 0, 10], [0, 0, 0, 20]]


def test_bcast(device):
    # Create a tensor and a single row to broadcast over its height
    input_tensor_a = ttnn.rand((1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    input_tensor_b = ttnn.rand((1, 1, 1, 32), dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    # Add the row of input_tensor_b to every row of input_tensor_a
    output_tensor = ttnn.bcast(input_tensor_a, input_tensor_b, ttnn.BcastOpMath.ADD, ttnn.BcastOpDim.H)
    logger.debug(f"Bcast Tensor Shape: {output_tensor.shape}")  # Shape([1, 1, 64, 32])


def test_pad(device):
    # Create a tensor to pad
    input_tensor = ttnn.rand((1, 1, 4, 4), dtype=ttnn.bfloat16, device=device)

    # Pad the last two dimensions with 12 zeros at the end
    padded_tensor = ttnn.pad(input_tensor, [(0, 0), (0, 0), (0, 12), (0, 12)], 0)
    logger.debug(f"Padded Tensor Shape: {padded_tensor.shape}")  # Shape([1, 1, 16, 16])


def test_chunk(device):
    # Create a tensor to split
    input_tensor = ttnn.rand((1, 1, 64, 96), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Split the last dimension into 3 chunks; the output is a list of tensors
    chunks = ttnn.chunk(input_tensor, 3, dim=-1)
    logger.debug(f"Number of chunks: {len(chunks)}")  # 3
    logger.debug(f"Chunk Shape: {chunks[0].shape}")  # Shape([1, 1, 64, 32])


def test_permute(device):
    # Create a tensor to permute
    input_tensor = ttnn.rand((1, 1, 64, 32), dtype=ttnn.bfloat16, device=device)

    # Permute the tensor dimensions
    permuted_tensor = ttnn.permute(input_tensor, (0, 1, 3, 2))
    logger.debug(f"Permuted Tensor Shape: {permuted_tensor.shape}")  # Shape([1, 1, 32, 64])


def test_copy(device):
    # Create a tensor to copy from and a tensor of the same shape and layout to copy into
    input_a = ttnn.rand((1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    input_b = ttnn.zeros((1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Copy the values of input_a into input_b
    output = ttnn.copy(input_a, input_b)
    logger.debug(f"Copied Tensor Shape: {output.shape}")  # Shape([1, 1, 64, 32])


def test_reshape(device):
    # Create a tensor to reshape
    input_tensor = torch.arange(4, dtype=torch.bfloat16)
    input_tensor_tt = ttnn.from_torch(input_tensor, device=device)

    # Reshape the tensor
    reshaped_tensor = ttnn.reshape(input_tensor_tt, (1, 1, 2, 2))
    logger.debug(f"Reshaped Tensor Shape: {reshaped_tensor.shape}")  # Shape([1, 1, 2, 2])


def test_expand(device):
    # Create a tensor whose last dimension has size 1
    input_tensor = ttnn.rand((32, 1), dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    # Expand the last dimension to 64 and add a leading dimension of size 2; -1 keeps the size of a dimension
    expanded_tensor = ttnn.expand(input_tensor, [2, -1, 64])
    logger.debug(f"Expanded Tensor Shape: {expanded_tensor.shape}")  # Shape([2, 32, 64])


def test_scatter(device):
    # A 2x4 input of zeros, and two values per row to write into it along the last dimension
    input_tensor = ttnn.from_torch(torch.zeros(2, 4, dtype=torch.bfloat16), device=device)
    index = ttnn.from_torch(torch.tensor([[3, 0], [1, 2]], dtype=torch.int32), dtype=ttnn.uint32, device=device)
    src = ttnn.from_torch(torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16), device=device)

    # Each value of src goes to its row of the output, at the column index gives
    output = ttnn.scatter(input_tensor, -1, index, src)
    logger.debug(f"Scattered tensor: {ttnn.to_torch(output).tolist()}")  # [[2.0, 0.0, 0.0, 1.0], [0.0, 3.0, 4.0, 0.0]]

    # With reduce="add", values that go to the same position are added to it
    index = ttnn.from_torch(torch.tensor([[1, 1], [0, 0]], dtype=torch.int32), dtype=ttnn.uint32, device=device)
    output = ttnn.scatter(input_tensor, -1, index, src, reduce="add")
    logger.debug(f"Scattered tensor: {ttnn.to_torch(output).tolist()}")  # [[0.0, 3.0, 0.0, 0.0], [7.0, 0.0, 0.0, 0.0]]


def test_fill_implicit_tile_padding(device):
    # Create a TILE tensor of shape [1, 1, 40, 20]. Its 32x32 tiles span [1, 1, 64, 32], and the rest is tile padding
    input_tensor = ttnn.rand((1, 1, 40, 20), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Write -inf into the tile padding; the values inside the shape are unchanged
    output = ttnn.fill_implicit_tile_padding(input_tensor, float("-inf"))
    padded = ttnn.from_device(output).to_torch_with_padded_shape()
    logger.debug(f"Padding Value: {padded[0, 0, -1, -1].item()}")  # -inf
    logger.debug(f"Padded Shape: {output.padded_shape}")  # Shape([1, 1, 64, 32])


def test_scatter_add(device):
    # Create input, index, and source tensors for scatter_add
    input_torch = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
    index_torch = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    source_torch = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32)

    input_ttnn = ttnn.from_torch(input_torch, dtype=ttnn.float32, device=device, layout=ttnn.ROW_MAJOR_LAYOUT)
    index_ttnn = ttnn.from_torch(index_torch, dtype=ttnn.int32, device=device, layout=ttnn.ROW_MAJOR_LAYOUT)
    source_ttnn = ttnn.from_torch(source_torch, dtype=ttnn.float32, device=device, layout=ttnn.ROW_MAJOR_LAYOUT)
    dim = 1

    # Perform scatter_add operation (adds source values to input at specified indices)
    output = ttnn.scatter_add(input_ttnn, dim, index_ttnn, source_ttnn)
    logger.debug(f"Scatter add operation result: {output}")


# The ttnn.tosa_gather docstring says the op is not supported on Quasar.
@pytest.mark.skipif(
    is_quasar() and "Not supported on Quasar" in ttnn.tosa_gather.__doc__,
    reason="ttnn.tosa_gather doesn't run on Quasar",
)
def test_tosa_gather(device):
    # Values in [N, K, C] = [1, 4, 2] format, and the indices of three of their rows in [N, W] = [1, 3] format
    input_tensor = ttnn.from_torch(torch.arange(8, dtype=torch.bfloat16).reshape(1, 4, 2), device=device)
    index = ttnn.from_torch(torch.tensor([[3, 0, 3]], dtype=torch.int32), dtype=ttnn.uint32, device=device)

    # Each output row is the input row its index names
    output = ttnn.tosa_gather(input_tensor, index)
    logger.debug(f"Gathered tensor: {ttnn.to_torch(output).tolist()}")  # [[[6.0, 7.0], [0.0, 1.0], [6.0, 7.0]]]


def test_roll(device):
    # Create a 2x4 tensor holding 0 to 7
    input_tensor = ttnn.from_torch(torch.arange(8, dtype=torch.bfloat16).reshape(2, 4), device=device)

    # Roll the last dimension by one place
    output = ttnn.roll(input_tensor, 1, -1)
    logger.debug(f"Rolled tensor: {ttnn.to_torch(output).tolist()}")  # [[3.0, 0.0, 1.0, 2.0], [7.0, 4.0, 5.0, 6.0]]

    # Roll two dimensions at once
    output = ttnn.roll(input_tensor, [1, -1], [0, 1])
    logger.debug(f"Rolled tensor: {ttnn.to_torch(output).tolist()}")  # [[5.0, 6.0, 7.0, 4.0], [1.0, 2.0, 3.0, 0.0]]

    # Without a dimension, roll the flattened tensor and keep the shape
    output = ttnn.roll(input_tensor, 3)
    logger.debug(f"Rolled tensor: {ttnn.to_torch(output).tolist()}")  # [[5.0, 6.0, 7.0, 0.0], [1.0, 2.0, 3.0, 4.0]]
    logger.debug(f"Rolled tensor shape: {output.shape}")  # Shape([2, 4])


def test_repeat(device):
    # Create a tensor to repeat
    input_tensor = torch.tensor([[1, 2], [3, 4]])
    input_tensor_tt = ttnn.from_torch(input_tensor, device=device)

    # Repeat the tensor along specified dimensions
    repeated_tensor = ttnn.repeat(input_tensor_tt, (1, 2))
    logger.debug(f"Repeated Tensor Shape: {repeated_tensor.shape}")  # Shape([2, 4])


def test_fold(device):
    # Create an [N, H, W, C] tensor
    input_tensor = ttnn.rand((1, 4, 6, 8), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    # Move each 2x3 block of pixels into the channel dimension
    folded_tensor = ttnn.fold(input_tensor, stride_h=2, stride_w=3)
    logger.debug(f"Folded Tensor Shape: {folded_tensor.shape}")  # Shape([1, 2, 2, 48])


def test_repeat_interleave(device):
    # Create a tensor to repeat interleave
    input_tensor = ttnn.rand((10, 10), dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    # Repeat interleave the tensor
    repeated_tensor = ttnn.repeat_interleave(input_tensor, repeats=2, dim=0)
    logger.debug(f"Repeat Interleave Tensor Shape: {repeated_tensor.shape}")  # Shape([20, 10])


def test_reshape_on_device(device):
    # Create a rank-4 tensor to reshape
    input_tensor = ttnn.rand((1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Reshape it to [W, Z, Y, X] = [1, 2, 64, 32]
    reshaped_tensor = ttnn.reshape_on_device(input_tensor, 1, 2, 64, 32)
    logger.debug(f"Reshaped Tensor Shape: {reshaped_tensor.shape}")  # Shape([1, 2, 64, 32])


def test_slice(device):
    # Create a tensor to slice
    input_tensor = ttnn.rand((1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    # Slice the tensor
    sliced_tensor = ttnn.slice(input_tensor, [0, 0, 0, 0], [1, 1, 64, 16], [1, 1, 2, 1])
    logger.debug(f"Sliced Tensor Shape: {sliced_tensor.shape}")  # Shape([1, 1, 32, 16])

    # Create a tensor to slice without step
    input_tensor = ttnn.rand((1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    output = ttnn.slice(input_tensor, [0, 0, 0, 0], [1, 1, 32, 32])
    logger.debug(f"Sliced Tensor Shape: {output.shape}")  # Shape([1, 1, 32, 32])


def test_interleaved_to_sharded(device):
    # Create an interleaved tensor
    input_tensor = ttnn.rand((1, 1, 128, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Height-shard it in L1 over 4 cores, 32 rows per core
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        [32, 64],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    sharded_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    sharded_tensor = ttnn.interleaved_to_sharded(input_tensor, sharded_memory_config)
    logger.debug(f"Shard Shape: {sharded_tensor.memory_config().shard_spec.shape}")  # [32, 64]

    # The same sharding, from a 4x1 core grid, the shard shape, the sharding scheme and the shard orientation
    sharded_tensor = ttnn.interleaved_to_sharded(
        input_tensor,
        ttnn.CoreCoord(4, 1),
        [32, 64],
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    logger.debug(f"Sharded Tensor Shape: {sharded_tensor.shape}")  # Shape([1, 1, 128, 64])


def test_tilize(device):
    # Create a tensor to tilize
    input_tensor = ttnn.rand((1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    # Tilize the tensor
    tilized_tensor = ttnn.tilize(input_tensor)
    logger.debug(f"Tilized Tensor Layout: {tilized_tensor.layout}")  # Layout.TILE


def test_interleaved_to_sharded_partial(device):
    # Create an interleaved tensor of 128 rows, and a tensor to write its slices back into
    input_tensor = ttnn.rand((1, 1, 128, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.zeros((1, 1, 128, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    for slice_index in range(2):
        # Height-shard slice slice_index of 2, 64 of the 128 rows, in L1 over a 2x1 core grid, 32 rows per core
        sharded_slice = ttnn.interleaved_to_sharded_partial(
            input_tensor,
            ttnn.CoreCoord(2, 1),
            [32, 64],
            2,
            slice_index,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        # Write the slice back into the same rows of output_tensor
        ttnn.sharded_to_interleaved_partial(sharded_slice, output_tensor, 2, slice_index)
    logger.debug(f"Sharded Slice Shape: {sharded_slice.shape}")  # Shape([1, 1, 64, 64])


def test_tilize_with_val_padding(device):
    # Create a tensor to tilize with value padding
    input_tensor = ttnn.rand((1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    # Tilize the tensor, padding its last dimension to 64 with zeros
    tilized_tensor = ttnn.tilize_with_val_padding(input_tensor, output_tensor_shape=[1, 1, 64, 64], pad_value=0.0)
    logger.debug(f"Tilized Tensor Shape: {tilized_tensor.shape}")  # Shape([1, 1, 64, 32])
    logger.debug(f"Tilized Tensor Padded Shape: {tilized_tensor.padded_shape}")  # Shape([1, 1, 64, 64])


def test_tilize_with_zero_padding(device):
    # Create a ROW_MAJOR tensor whose last two dimensions are not multiples of 32
    input_tensor = ttnn.rand((1, 1, 50, 70), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    # Tilize the tensor, padding its last two dimensions with zeros up to multiples of 32
    tilized_tensor = ttnn.tilize_with_zero_padding(input_tensor)
    logger.debug(f"Tilized Tensor Shape: {tilized_tensor.shape}")  # Shape([1, 1, 50, 70])
    logger.debug(f"Tilized Tensor Padded Shape: {tilized_tensor.padded_shape}")  # Shape([1, 1, 64, 96])


def test_fill_rm(device):
    # Define tensor dimensions
    N = 2
    C = 3
    H = 64
    W = 96

    # Define fill dimensions
    hOnes = 33
    wOnes = 31

    # Define fill values
    val_hi = 1.0
    val_lo = 0.0

    # Create input tensor
    input = torch.zeros((N, C, H, W))
    xt = ttnn.from_torch(input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT).to(device)

    # Fill the tensor
    output = ttnn.fill_rm(N, C, H, W, hOnes, wOnes, xt, val_hi, val_lo)
    logger.debug(f"Filled Tensor Shape: {output.shape}")  # Shape([2, 3, 64, 96])


def test_move(device):
    # Create a tensor in L1
    input_tensor = ttnn.rand(
        (1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )

    # Move it to DRAM; the move deallocates the input tensor
    moved_tensor = ttnn.move(input_tensor, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    logger.debug(f"Input Tensor Allocated: {input_tensor.is_allocated()}")  # False
    logger.debug(f"Moved Tensor Shape: {moved_tensor.shape}")  # Shape([1, 1, 64, 32])


def test_fill_ones_rm(device):
    # Define tensor dimensions
    N = 2
    C = 3
    H = 64
    W = 96

    # Define fill dimensions
    hOnes = 33
    wOnes = 31

    # Create input tensor
    input = torch.zeros((N, C, H, W))
    xt = ttnn.from_torch(input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT).to(device)

    # Fill the tensor
    output = ttnn.fill_ones_rm(N, C, H, W, hOnes, wOnes, xt)
    logger.debug(f"Filled Ones Tensor Shape: {output.shape}")  # Shape([2, 3, 64, 96])


def test_transpose(device):
    # Create a tensor to transpose
    input_tensor = ttnn.rand((1, 2, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    # Swap the last two dimensions
    transposed_tensor = ttnn.transpose(input_tensor, -2, -1)
    logger.debug(f"Transposed Tensor Shape: {transposed_tensor.shape}")  # Shape([1, 2, 32, 64])

    # Swap dimensions 1 and 2
    transposed_tensor = ttnn.transpose(input_tensor, 1, 2)
    logger.debug(f"Transposed Tensor Shape: {transposed_tensor.shape}")  # Shape([1, 64, 2, 32])


def test_untilize(device):
    # Create a tilized tensor
    tilized_tensor = ttnn.rand((1, 1, 64, 32), dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    # Untilize the tensor
    untilized_tensor = ttnn.untilize(tilized_tensor)
    logger.debug(f"Untilized Tensor Layout: {untilized_tensor.layout}")  # Layout.ROW_MAJOR


def test_moe_expert_token_remap(device):
    # Routing weights of 4 tokens (batch 4, seq 1) for 32 experts
    batch, seq, experts = 4, 1, 32
    weights = torch.rand((1, batch, seq, experts))
    topk = ttnn.from_torch(weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    # Place every expert on this single device
    mapping = torch.ones((1, 1, experts, 1), dtype=torch.int32)
    expert_mapping = ttnn.from_torch(mapping, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    # Each token selects 2 experts
    selected = torch.tensor([[0, 5], [1, 5], [2, 7], [3, 31]], dtype=torch.int32).reshape(1, batch, seq, 2)
    expert_metadata = ttnn.from_torch(selected, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    # Keep the weights of the selected experts, and flag the experts that each pair of tokens selects
    local_weights, flags = ttnn.moe_expert_token_remap(topk, expert_mapping, expert_metadata, reduction_size=2)
    logger.debug(f"Local Weights Shape: {local_weights.shape}")  # Shape([1, 4, 1, 32])
    logger.debug(f"Flags Shape: {flags.shape}")  # Shape([1, 1, 2, 32])


def test_untilize_with_unpadding(device):
    # Create a tilized tensor with padding
    tilized_tensor = ttnn.rand((1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    # Untilize the tensor and keep its first 32 columns; output_tensor_end holds inclusive end indices
    untilized_tensor = ttnn.untilize_with_unpadding(tilized_tensor, output_tensor_end=(0, 0, 63, 31))
    logger.debug(f"Untilized Tensor with Unpadding Shape: {untilized_tensor.shape}")  # Shape([1, 1, 64, 32])


def test_sharded_to_interleaved_partial(device):
    # Create a tensor of 128 rows to write into, read as 2 slices of 64 rows
    cache_tensor = ttnn.zeros((1, 1, 128, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Create a 64-row slice, height-sharded in L1 over 2 cores, 32 rows per core
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        [32, 64],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    sharded_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    sharded_slice = ttnn.from_torch(
        torch.rand((1, 1, 64, 64)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=sharded_memory_config,
    )

    # Write it into slice 1 of 2, rows 64 to 127 of cache_tensor; rows 0 to 63 keep their zeros
    output_tensor = ttnn.sharded_to_interleaved_partial(sharded_slice, cache_tensor, 2, 1)
    logger.debug(f"Output Tensor Shape: {output_tensor.shape}")  # Shape([1, 1, 128, 64])


def test_sharded_to_interleaved(device):
    # Create a tensor height-sharded in L1 over 4 cores, 32 rows per core
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        [32, 64],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    sharded_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    sharded_tensor = ttnn.from_torch(
        torch.rand((1, 1, 128, 64)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=sharded_memory_config,
    )

    # Copy it into an interleaved tensor in DRAM
    interleaved_tensor = ttnn.sharded_to_interleaved(sharded_tensor, ttnn.DRAM_MEMORY_CONFIG)
    logger.debug(f"Interleaved Tensor Shape: {interleaved_tensor.shape}")  # Shape([1, 1, 128, 64])


def test_indexed_fill(device):
    # Define shapes for input tensors
    input_a_shape = (32, 1, 1, 4)
    input_b_shape = (6, 1, 1, 4)

    # Create a tensors to perform indexed fill
    batch_id = torch.randint(0, (32 - 1), (1, 1, 1, 6))
    batch_id_ttnn = ttnn.Tensor(batch_id, ttnn.uint32).to(
        device, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    )
    input_tensor_a = ttnn.rand(input_a_shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    input_tensor_b = ttnn.rand(input_b_shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    # Perform indexed fill
    output_tensor = ttnn.indexed_fill(batch_id_ttnn, input_tensor_a, input_tensor_b)
    logger.debug("Indexed Fill Output Tensor Shape:", output_tensor.shape)


def test_moe_routing_remap(device):
    # Routing weights of 32 experts, 4 of them selected
    routing_weights = torch.zeros((1, 32))
    routing_weights[0, [3, 10, 17, 28]] = torch.tensor([0.5, 0.25, 0.125, 0.125])
    routing_weights_tt = ttnn.from_torch(
        routing_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    # A single device is the only device along cluster_axis, so it keeps all 4 non-zero weights
    local_weights = ttnn.moe_routing_remap(
        routing_weights_tt, non_zero_weight_size=4, expert_parallel_size=1, cluster_axis=0
    )
    logger.debug(f"Local Routing Weights Shape: {local_weights.shape}")  # Shape([1, 32])


def test_gather(device):
    # Create a tensor and an index tensor
    ttnn_input = ttnn.rand((4, 4), dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(
        torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.int32),
        dtype=ttnn.uint16,
        layout=ttnn.Layout.TILE,
        device=device,
    )

    # Gather elements along dimension 1 using the index tensor
    gathered_tensor = ttnn.gather(ttnn_input, 1, index=ttnn_index)
    logger.debug(f"Gathered Tensor Shape: {gathered_tensor.shape}")  # Shape([4, 2])


def test_stack(device):
    # Create two tensors of the same shape
    tensor1 = ttnn.rand((2, 2), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, seed=1)
    tensor2 = ttnn.rand((2, 2), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, seed=2)

    # Stack them along a new dimension 1
    stacked_tensor = ttnn.stack([tensor1, tensor2], dim=1)
    logger.debug(f"Stacked Tensor Shape: {stacked_tensor.shape}")  # Shape([2, 2, 2])


def test_split(device):
    # Create a tensor to split
    input_tensor = ttnn.rand((1, 1, 64, 96), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Split the last dimension into chunks of 32; the output is a list of tensors
    chunks = ttnn.split(input_tensor, 32, dim=-1)
    logger.debug(f"Number of chunks: {len(chunks)}")  # 3

    # Split the last dimension into chunks of 64 and 32
    chunks = ttnn.split(input_tensor, [64, 32], dim=-1)
    logger.debug(f"First Chunk Shape: {chunks[0].shape}")  # Shape([1, 1, 64, 64])
    logger.debug(f"Second Chunk Shape: {chunks[1].shape}")  # Shape([1, 1, 64, 32])


def test_sort(device):
    # Create a tensor
    input_tensor = torch.Tensor([[3, 1, 2], [3, 1, 2]])

    # Convert tensor to ttnn format
    input_tensor_ttnn = ttnn.from_torch(input_tensor, dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    # Sort the tensor in ascending order
    sorted_tensor, indices = ttnn.sort(input_tensor_ttnn)
    logger.debug(f"Sorted Tensor: {sorted_tensor}, Indices: {indices}")

    # Sort the tensor in descending order
    sorted_tensor_desc, indices_desc = ttnn.sort(input_tensor_ttnn, descending=True)
    logger.debug(f"Sorted Tensor Descending: {sorted_tensor_desc}, Indices: {indices_desc}")

    # Sort along a specific dimension
    input_tensor_2d = torch.Tensor([[3, 1, 2], [6, 5, 4]])
    input_tensor_2d_ttnn = ttnn.from_torch(input_tensor_2d, dtype=ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    sorted_tensor_dim, indices_dim = ttnn.sort(input_tensor_2d_ttnn, dim=1)
    logger.debug(f"Sorted Tensor along dim 1: {sorted_tensor_dim}, Indices: {indices_dim}")


def test_reshard(device):
    # Create a tensor height-sharded in L1 over 4 cores, 32 rows per core
    height_sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            [32, 64],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    input_tensor = ttnn.from_torch(
        torch.rand((1, 1, 128, 64)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=height_sharded,
    )

    # Reshard it into 64x32 blocks on a 2x2 core grid
    block_sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
            [64, 32],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    output_tensor = ttnn.reshard(input_tensor, block_sharded)
    logger.debug(f"Shard Shape: {output_tensor.memory_config().shard_spec.shape}")  # [64, 32]
    logger.debug(f"Resharded Tensor Shape: {output_tensor.shape}")  # Shape([1, 1, 128, 64])


def test_isin(device):
    # Create the tensor to check and the values to look for
    elements = ttnn.from_torch(torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), dtype=ttnn.int32, device=device)
    test_elements = ttnn.from_torch(torch.tensor([2, 3, 5, 7]), dtype=ttnn.int32, device=device)

    # Check which values of elements are in test_elements; use invert=True for the opposite
    output = ttnn.experimental.isin(elements, test_elements)
    mask = ttnn.to_torch(output) != 0
    logger.debug(f"Mask: {mask}")  # [[False, True, True], [False, True, False], [True, False, False]]


def test_narrow(device):
    input_tensor = ttnn.rand((32, 16, 16, 4), dtype=ttnn.bfloat16, device=device)
    narrowed_tensor = ttnn.narrow(input_tensor, 0, 0, 12)
    logger.debug("Narrowed Tensor Shape:", narrowed_tensor.shape)


def test_squeeze(device):
    # Create a tensor with two dimensions of size 1
    input_tensor = ttnn.rand((1, 1, 32, 64), dtype=ttnn.bfloat16, device=device)

    # Remove every dimension of size 1
    squeezed_tensor = ttnn.squeeze(input_tensor)
    logger.debug(f"Squeezed Tensor Shape: {squeezed_tensor.shape}")  # Shape([32, 64])

    # Remove only dimension 0
    squeezed_tensor = ttnn.squeeze(input_tensor, 0)
    logger.debug(f"Squeezed Tensor Shape: {squeezed_tensor.shape}")  # Shape([1, 32, 64])


def test_unsqueeze(device):
    # Create a tensor of shape [32, 64]
    input_tensor = ttnn.rand((32, 64), dtype=ttnn.bfloat16, device=device)

    # Insert a new dimension of size 1 at position 0
    unsqueezed_tensor = ttnn.unsqueeze(input_tensor, 0)
    logger.debug(f"Unsqueezed Tensor Shape: {unsqueezed_tensor.shape}")  # Shape([1, 32, 64])
