# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import torch_random, run_for_wormhole_b0, skip_for_blackhole
from tests.ttnn.utils_for_testing import assert_equal


def test_embedding_rm_oversized_weight_double_buffer(device):
    # Weight row over the 1 MB budget and more than one token per core, so the staging buffer is double-buffered.
    torch.manual_seed(0)
    vocabulary_size = 4
    hidden_embedding_dim = (1024 * 1024 // 2) + 64  # bfloat16 row just over 1 MB
    sentence_size = 256

    torch_input_tensor = torch.randint(0, vocabulary_size, (1, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor), device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    weights = ttnn.to_device(
        ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16), device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    output_tensor = ttnn.embedding(input_tensor, weights, layout=ttnn.ROW_MAJOR_LAYOUT)
    assert_equal(torch_output_tensor, ttnn.to_torch(output_tensor))


def test_base_case(device):
    torch.manual_seed(1234)
    indices = ttnn.to_device(ttnn.from_torch(torch.tensor([[1, 2, 4, 5], [4, 3, 2, 9]]), dtype=ttnn.uint32), device)
    embedding_matrix = ttnn.to_device(ttnn.from_torch(torch.rand(10, 2), dtype=ttnn.bfloat16), device)
    indices_torch = ttnn.to_torch(ttnn.from_device(indices))
    embedding_matrix_torch = ttnn.to_torch(ttnn.from_device(embedding_matrix))
    expected_embeddings = torch.nn.functional.embedding(indices_torch.to(torch.int64), embedding_matrix_torch)
    embeddings = ttnn.embedding(indices, embedding_matrix)
    assert tuple(expected_embeddings.shape) == tuple(embeddings.shape)
    embeddings = ttnn.to_torch(ttnn.from_device(embeddings))
    assert_equal(expected_embeddings, embeddings)


@pytest.mark.parametrize("batch_size", [1, 8, 9])
@pytest.mark.parametrize("sentence_size", [32, 256, 512])
@pytest.mark.parametrize("hidden_embedding_dim", [768, 4096])  # Bert_Num_Cols_768, Llama_Num_Cols
@pytest.mark.parametrize(
    "vocabulary_size", [512, 30522, 2048]
)  # Bert_Position_Embeddings_512, Bert_Word_Embeddings_30528, Llama_Position_Embeddings,
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_embedding(
    device,
    batch_size,
    sentence_size,
    hidden_embedding_dim,
    vocabulary_size,
    dtype,
    input_mem_config,
    output_mem_config,
    layout,
):
    torch.manual_seed(1234)

    torch_input_tensor = torch.randint(0, vocabulary_size - 1, (batch_size, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor), device, memory_config=input_mem_config)
    weights = ttnn.to_device(ttnn.from_torch(torch_weights, dtype=dtype), device, memory_config=input_mem_config)

    output_tensor = ttnn.embedding(input_tensor, weights, memory_config=output_mem_config, layout=layout)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("batch_size", [55, 100, 200])
@pytest.mark.parametrize("sentence_size", [1, 10, 100])
@pytest.mark.parametrize("hidden_embedding_dim", [1, 128])  # Bert_Num_Cols_768, Llama_Num_Cols
@pytest.mark.parametrize(
    "vocabulary_size", [768]
)  # Bert_Position_Embeddings_512, Bert_Word_Embeddings_30528, Llama_Position_Embeddings,
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_embedding_unaligned_RM_pages(
    device,
    batch_size,
    sentence_size,
    hidden_embedding_dim,
    vocabulary_size,
    dtype,
    input_mem_config,
    output_mem_config,
    layout,
):
    torch.manual_seed(1234)

    torch_input_tensor = torch.randint(0, vocabulary_size - 1, (batch_size, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor), device, memory_config=input_mem_config)
    weights = ttnn.to_device(ttnn.from_torch(torch_weights, dtype=dtype), device, memory_config=input_mem_config)

    output_tensor = ttnn.embedding(input_tensor, weights, memory_config=output_mem_config, layout=layout)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("batch_size", [8])
@pytest.mark.parametrize("sentence_size", [384])
@pytest.mark.parametrize("hidden_embedding_dim", [1024])
@pytest.mark.parametrize("vocabulary_size", [250880])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
def test_bloom_embedding(
    device,
    batch_size,
    sentence_size,
    hidden_embedding_dim,
    vocabulary_size,
    dtype,
    input_mem_config,
    output_mem_config,
):
    torch.manual_seed(1234)

    torch_input_tensor = torch.randint(0, vocabulary_size - 1, (batch_size, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor), device, memory_config=input_mem_config)
    weights = ttnn.to_device(ttnn.from_torch(torch_weights, dtype=dtype), device, memory_config=input_mem_config)

    output_tensor = ttnn.embedding(input_tensor, weights, memory_config=output_mem_config, layout=ttnn.TILE_LAYOUT)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("batch_size", [32])
@pytest.mark.parametrize("sentence_size", [32])
@pytest.mark.parametrize("hidden_embedding_dim", [4096])
@pytest.mark.parametrize("vocabulary_size", [32000])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
def test_moe_embedding(
    device,
    batch_size,
    sentence_size,
    hidden_embedding_dim,
    vocabulary_size,
    dtype,
    input_mem_config,
    output_mem_config,
):
    torch.manual_seed(1234)

    torch_input_tensor = torch_random((batch_size, sentence_size), 0.0, vocabulary_size - 1.0, dtype=torch.bfloat16)
    torch_int_input_tensor = torch_input_tensor.type(torch.int32)
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_int_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor), device, memory_config=input_mem_config)
    weights = ttnn.to_device(ttnn.from_torch(torch_weights, dtype=dtype), device, memory_config=input_mem_config)

    output_tensor = ttnn.embedding(input_tensor, weights, memory_config=output_mem_config, layout=ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("batch_size", [1, 8, 9])
@pytest.mark.parametrize("sentence_size", [32, 256, 512])
@pytest.mark.parametrize("hidden_embedding_dim", [768, 4096])  # Bert_Num_Cols_768, Llama_Num_Cols
@pytest.mark.parametrize(
    "vocabulary_size", [512, 30522, 2048]
)  # Bert_Position_Embeddings_512, Bert_Word_Embeddings_30528, Llama_Position_Embeddings,
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("indices_layout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("weight_layout", [ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("output_layout", [ttnn.ROW_MAJOR_LAYOUT])
def test_embedding_tiled_input(
    device,
    batch_size,
    sentence_size,
    hidden_embedding_dim,
    vocabulary_size,
    input_mem_config,
    output_mem_config,
    indices_layout,
    weight_layout,
    output_layout,
):
    torch.manual_seed(1234)

    torch_input_tensor = torch.randint(0, vocabulary_size - 1, (batch_size, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    # torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights)
    torch_embedding = torch.nn.Embedding.from_pretrained(torch_weights)
    torch_output_tensor = torch_embedding(torch_input_tensor)

    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=ttnn.uint32, layout=indices_layout),
        device,
        memory_config=input_mem_config,
    )
    weights = ttnn.to_device(
        ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=weight_layout),
        device,
        memory_config=input_mem_config,
    )

    output_tensor = ttnn.embedding(
        input_tensor,
        weights,
        embeddings_type=ttnn.EmbeddingsType.GENERIC,  # Default embeddings type
        dtype=ttnn.bfloat16,
        memory_config=output_mem_config,  # Default memory config
        queue_id=0,  # Default queue id
        layout=output_layout,
    )
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("batch_size", [2])
@pytest.mark.parametrize("sentence_size", [640])
@pytest.mark.parametrize("hidden_embedding_dim", [1792])
@pytest.mark.parametrize("vocabulary_size", [512])
def test_embedding_tiled_input_qwen_like_shapes(
    device, batch_size, sentence_size, hidden_embedding_dim, vocabulary_size
):
    """TILE UINT32 indices + RM weights + TILE output; shapes from Qwen-Image text encoder (TP-sharded hidden)."""
    torch.manual_seed(1234)

    torch_input_tensor = torch.randint(0, vocabulary_size, (batch_size, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT),
        device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    weights = ttnn.to_device(
        ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
        device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output_tensor = ttnn.embedding(
        input_tensor,
        weights,
        embeddings_type=ttnn.EmbeddingsType.GENERIC,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.TILE_LAYOUT,
    )
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


def reverse_embedding_output(output_tensor, weights_tensor):
    """
    Reverse the embedding operation by finding the indices of rows in the output tensor
    that match rows in the weights tensor.

    Args:
        output_tensor (torch.Tensor): The output tensor from the embedding operation.
        weights_tensor (torch.Tensor): The weights tensor used in the embedding operation.

    Returns:
        torch.Tensor: A tensor containing the indices corresponding to the rows in the output tensor.
    """
    reversed_indices = torch.empty(output_tensor.size(0), output_tensor.size(1), dtype=torch.long)

    for i in range(output_tensor.size(0)):  # Iterate over batch dimension
        for j in range(output_tensor.size(1)):  # Iterate over sentence dimension
            # Compare each row of the output tensor with the weights tensor
            matching_row = (weights_tensor == output_tensor[i, j]).all(dim=1)
            index = torch.where(matching_row)[0]
            if index.numel() > 0:
                reversed_indices[i, j] = index.item()  # Fill the matching index
            else:
                reversed_indices[i, j] = -1  # Use -1 if no matching row is found (edge case)

    return reversed_indices


def create_tile_tensor(height, width, tile_size):
    """
    Creates a 2D tensor where each element represents the tile it belongs to.

    Parameters:
        height (int): The height of the tensor (number of rows).
        width (int): The width of the tensor (number of columns).
        tile_size (int): The size of each square tile (tile_size x tile_size).

    Returns:
        torch.Tensor: A 2D tensor with tile indices.
    """
    # Calculate the number of tiles in each dimension
    tiles_per_row = (width + tile_size - 1) // tile_size
    tiles_per_col = (height + tile_size - 1) // tile_size

    # Create row and column indices
    row_indices = torch.arange(height).unsqueeze(1) // tile_size
    col_indices = torch.arange(width).unsqueeze(0) // tile_size

    # Calculate tile indices
    tile_tensor = row_indices * tiles_per_row + col_indices
    print(tile_tensor.shape)
    return tile_tensor


@pytest.mark.parametrize("batch_size", [1, 8, 9])
@pytest.mark.parametrize("sentence_size", [32, 256, 512])
@pytest.mark.parametrize("hidden_embedding_dim", [768, 4096])  # Bert_Num_Cols_768, Llama_Num_Cols
@pytest.mark.parametrize(
    "vocabulary_size", [512, 30522, 2048]
)  # Bert_Position_Embeddings_512, Bert_Word_Embeddings_30528, Llama_Position_Embeddings,
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT])
def test_tiled(
    device,
    batch_size,
    sentence_size,
    hidden_embedding_dim,
    vocabulary_size,
    input_mem_config,
    output_mem_config,
    layout,
):
    torch.manual_seed(1234)

    torch_input_tensor = torch.randint(0, vocabulary_size - 1, (batch_size, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_embedding = torch.nn.Embedding.from_pretrained(torch_weights)
    torch_output_tensor = torch_embedding(torch_input_tensor)

    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT),
        device,
        memory_config=input_mem_config,
    )
    weights = ttnn.to_device(
        ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
        device,
        memory_config=input_mem_config,
    )

    output_tensor = ttnn.embedding(
        input_tensor,
        weights,
        embeddings_type=ttnn.EmbeddingsType.GENERIC,  # Default embeddings type
        dtype=ttnn.bfloat16,
        memory_config=output_mem_config,  # Default memory config
        queue_id=0,  # Default queue id
        layout=layout,
    )
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize(
    "batch_size, sentence_size, hidden_embedding_dim, vocabulary_size, output_memory_layout, num_cores_x, num_cores_y",
    [
        (10, 96, 2048, 128256, ttnn.TensorMemoryLayout.WIDTH_SHARDED, 8, 4),
        (10, 96, 2048, 128256, ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 6, 1),
        (10, 96, 2048, 128256, ttnn.TensorMemoryLayout.BLOCK_SHARDED, 4, 6),
        # Shard too wide for a full-row staging buffer next to it: must chunk.
        (1, 256, 17408, 1024, ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 8, 1),
    ],
)
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
def test_embedding_tiled_sharded_output(
    device,
    batch_size,
    sentence_size,
    hidden_embedding_dim,
    vocabulary_size,
    output_memory_layout,
    num_cores_x,
    num_cores_y,
    input_mem_config,
):
    torch.manual_seed(1234)
    layout = ttnn.TILE_LAYOUT

    output_shape = (batch_size, 1, sentence_size, hidden_embedding_dim)
    shard_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1))]
    )
    fused_height = output_shape[0] * output_shape[1] * output_shape[2]
    width = output_shape[-1]
    if output_memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        shard_shape = (fused_height, width // (num_cores_x * num_cores_y))
    elif output_memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        shard_shape = (fused_height // (num_cores_x * num_cores_y), width)
    else:
        shard_shape = (fused_height // num_cores_y, width // num_cores_x)
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    output_mem_config = ttnn.MemoryConfig(
        output_memory_layout,
        ttnn.BufferType.L1,
        shard_spec,
    )

    torch_input_tensor = torch.randint(0, vocabulary_size - 1, (batch_size, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_embedding = torch.nn.Embedding.from_pretrained(torch_weights)
    torch_output_tensor = torch_embedding(torch_input_tensor)

    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
        device,
        memory_config=input_mem_config,
    )
    weights = ttnn.to_device(
        ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
        device,
        memory_config=input_mem_config,
    )

    output_tensor = ttnn.embedding(
        input_tensor,
        weights,
        embeddings_type=ttnn.EmbeddingsType.GENERIC,  # Default embeddings type
        dtype=ttnn.bfloat16,
        memory_config=output_mem_config,  # Default memory config
        queue_id=0,  # Default queue id
        layout=layout,
    )
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


# Exercises the Fused (RM indices -> TILE output) reader with a per-core weight column offset:
# width-/block-sharded output whose shard width is strictly smaller than the weight row, so each
# core reads only its column slice of every weight row (reader runtime arg `weight_offset` != 0).
# GENERIC reads every token from DRAM; PADDED additionally serves the pad row out of a local cache
# that must hold the same column slice; BINARY serves BOTH of its two weight rows out of that cache
# (vocabulary is exactly {0, 1}), so every output element comes from a cached column slice.
@pytest.mark.parametrize("batch_size, sentence_size, vocabulary_size", [(2, 256, 4096)])
@pytest.mark.parametrize(
    "hidden_embedding_dim, output_memory_layout, shard_width, num_cores_x, num_cores_y",
    [
        (1024, ttnn.TensorMemoryLayout.WIDTH_SHARDED, 32, 8, 4),  # one tile wide per core
        (1024, ttnn.TensorMemoryLayout.WIDTH_SHARDED, 128, 8, 1),
        (2048, ttnn.TensorMemoryLayout.WIDTH_SHARDED, 256, 8, 1),
        (1024, ttnn.TensorMemoryLayout.BLOCK_SHARDED, 256, 4, 2),
        (2048, ttnn.TensorMemoryLayout.BLOCK_SHARDED, 512, 4, 4),
    ],
)
@pytest.mark.parametrize(
    "embeddings_type", [ttnn.EmbeddingsType.GENERIC, ttnn.EmbeddingsType.PADDED, ttnn.EmbeddingsType.BINARY]
)
def test_embedding_tiled_sharded_output_weight_column_offset(
    device,
    batch_size,
    sentence_size,
    vocabulary_size,
    hidden_embedding_dim,
    output_memory_layout,
    shard_width,
    num_cores_x,
    num_cores_y,
    embeddings_type,
):
    torch.manual_seed(1234)
    compute_grid_size = device.compute_with_storage_grid_size()
    if num_cores_x > compute_grid_size.x or num_cores_y > compute_grid_size.y:
        pytest.skip(f"Need a {num_cores_x}x{num_cores_y} core grid but device has {compute_grid_size}")
    assert shard_width < hidden_embedding_dim, "test must exercise a non-zero per-core weight column offset"

    fused_height = batch_size * sentence_size
    num_cores = num_cores_x * num_cores_y
    if output_memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        assert shard_width * num_cores == hidden_embedding_dim
        shard_shape = (fused_height, shard_width)
    else:
        assert shard_width * num_cores_x == hidden_embedding_dim
        shard_shape = (fused_height // num_cores_y, shard_width)
    shard_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1))]
    )
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    output_mem_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, shard_spec)

    if embeddings_type == ttnn.EmbeddingsType.BINARY:
        vocabulary_size = 2  # the op requires a two-row weight table; both rows are served from the local cache
    torch_input_tensor = torch.randint(0, vocabulary_size - 1, (batch_size, sentence_size))
    pad_token = None
    if embeddings_type == ttnn.EmbeddingsType.PADDED:
        pad_token = vocabulary_size - 1
        torch_input_tensor[:, ::5] = pad_token  # make sure the local pad-row cache is actually used
    elif embeddings_type == ttnn.EmbeddingsType.BINARY:
        torch_input_tensor = torch.randint(0, 2, (batch_size, sentence_size))  # rows 0 and 1, both cached
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
        device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    weights = ttnn.to_device(
        ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
        device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output_tensor = ttnn.embedding(
        input_tensor,
        weights,
        padding_idx=pad_token,  # non-None selects EmbeddingsType.PADDED
        embeddings_type=embeddings_type,
        dtype=ttnn.bfloat16,
        memory_config=output_mem_config,
        layout=ttnn.TILE_LAYOUT,
    )
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@run_for_wormhole_b0()
@pytest.mark.parametrize(
    "device_params",
    [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}],
    indirect=True,
)
def test_tg_llama_sharded_embedding(
    device,
):
    torch.manual_seed(1234)
    unharvested_grid_size = (7, 10)
    compute_grid_size = device.compute_with_storage_grid_size()
    if unharvested_grid_size[0] > compute_grid_size.x or unharvested_grid_size[1] > compute_grid_size.y:
        pytest.skip(f"Need {unharvested_grid_size} grid size to run this test but core grid is {compute_grid_size}")
    batch_size = 8
    vocabulary_size = 4096
    hidden_embedding_dim = 128
    token_padding = 31
    sentence_size = 1 + token_padding
    torch_input_tensor = torch.randint(0, vocabulary_size - 1, (batch_size, sentence_size))
    torch_weights = torch.randn(vocabulary_size, hidden_embedding_dim)
    torch_weights_bfloat16 = torch_weights.to(torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights_bfloat16)

    start_core = ttnn.CoreCoord(1, 0)
    core_grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 9)),
            ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 9)),
        ]
    )
    num_cores = batch_size
    shard_grid = ttnn.num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores, core_grid, row_wise=True)
    shard_spec = ttnn.ShardSpec(
        shard_grid,
        (batch_size * sentence_size // num_cores, hidden_embedding_dim),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        shard_spec,
    )

    input_tensor = ttnn.as_tensor(
        torch_input_tensor, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    weights = ttnn.as_tensor(
        torch_weights_bfloat16,
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_tensor = ttnn.embedding(input_tensor, weights, layout=ttnn.TILE_LAYOUT, memory_config=output_mem_config)
    output_tensor = ttnn.reshape(
        output_tensor,
        ttnn.Shape((batch_size, 1, hidden_embedding_dim)),
        ttnn.Shape((batch_size, 32, hidden_embedding_dim)),
    )
    output_tensor = ttnn.to_torch(output_tensor)
    assert_equal(torch_output_tensor[:, 0, :].unsqueeze(1), output_tensor)


@run_for_wormhole_b0()
@pytest.mark.parametrize(
    "device_params",
    [{"dispatch_core_axis": ttnn.DispatchCoreAxis.COL}],
    indirect=True,
)
def test_tg_llama_sharded_rm_embedding(device):
    torch.manual_seed(1234)
    unharvested_grid_size = (7, 10)
    compute_grid_size = device.compute_with_storage_grid_size()
    if unharvested_grid_size[0] > compute_grid_size.x or unharvested_grid_size[1] > compute_grid_size.y:
        pytest.skip(f"Need {unharvested_grid_size} grid size to run this test but core grid is {compute_grid_size}")
    batch_size = 16
    num_heads = 8
    vocabulary_size = 4096
    hidden_embedding_dim = 128
    torch_input_tensor = torch.randint(0, vocabulary_size - 1, (batch_size, num_heads))
    torch_weights = torch.randn(vocabulary_size, hidden_embedding_dim)
    torch_weights_bfloat16 = torch_weights.to(torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights_bfloat16)

    start_core = ttnn.CoreCoord(1, 0)
    core_grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 9)),
            ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 9)),
        ]
    )
    num_cores = batch_size
    shard_grid = ttnn.num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores, core_grid, row_wise=True)
    shard_spec = ttnn.ShardSpec(
        shard_grid,
        ((batch_size * num_heads) // num_cores, hidden_embedding_dim),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        shard_spec,
    )

    input_tensor = ttnn.as_tensor(
        torch_input_tensor, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    weights = ttnn.as_tensor(
        torch_weights_bfloat16,
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for i in range(2):
        output_tensor = ttnn.embedding(
            input_tensor, weights, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=output_mem_config
        )
    output_tensor = ttnn.to_torch(output_tensor)
    assert_equal(torch_output_tensor, output_tensor)
    assert device.num_program_cache_entries() == 1


@pytest.mark.parametrize("hidden_embedding_dim", [16384])
@pytest.mark.parametrize("vocabulary_size", [32768])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
def test_embedding_oom(
    device,
    hidden_embedding_dim,
    vocabulary_size,
    dtype,
    input_mem_config,
    output_mem_config,
):
    torch.manual_seed(1234)

    torch_input_tensor = torch_random((1, 2048), 0.0, vocabulary_size - 1.0, dtype=torch.bfloat16)
    torch_int_input_tensor = torch_input_tensor.type(torch.int32)
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_int_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor), device, memory_config=input_mem_config)
    weights = ttnn.to_device(ttnn.from_torch(torch_weights, dtype=dtype), device, memory_config=input_mem_config)

    output_tensor = ttnn.embedding(input_tensor, weights, memory_config=output_mem_config, layout=ttnn.TILE_LAYOUT)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize(
    "embeddings_type", [ttnn.EmbeddingsType.GENERIC, ttnn.EmbeddingsType.PADDED, ttnn.EmbeddingsType.BINARY]
)
@pytest.mark.parametrize("index_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("hidden_embedding_dim", [8, 16, 24, 40, 48, 80])
@pytest.mark.parametrize("sentence_size", [64, 4160])
def test_embedding_rows_not_dram_aligned(device, embeddings_type, index_layout, hidden_embedding_dim, sentence_size):
    torch.manual_seed(0)
    indices, vocabulary_size, pad_token = _embedding_indices((1, sentence_size), 64, embeddings_type)
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)

    input_tensor = _indices_to_device(indices, ttnn.uint32, index_layout, device)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output_tensor = ttnn.embedding(
        input_tensor,
        weights,
        padding_idx=pad_token,
        embeddings_type=embeddings_type,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )

    expected = torch.nn.functional.embedding(indices, torch_weights)
    assert_equal(expected, ttnn.to_torch(output_tensor).reshape(expected.shape))


def test_embedding_chunked_two_blocks_partial_last_chunk(device):
    # 8224 columns leaves a 1-tile last chunk. 4096 tokens is two blocks on one core.
    torch.manual_seed(0)
    vocabulary_size = 4
    hidden_embedding_dim = 8224
    sentence_size = 4096

    torch_input_tensor = torch.randint(0, vocabulary_size, (1, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor, dtype=ttnn.uint32), device)
    weights = ttnn.to_device(ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), device)
    output_tensor = ttnn.embedding(input_tensor, weights, layout=ttnn.TILE_LAYOUT)
    assert_equal(torch_output_tensor, ttnn.to_torch(output_tensor))


def test_embedding_bf16_indices_with_pad_token(device):
    torch.manual_seed(0)
    vocabulary_size = 32
    pad_token = 1
    torch_input_tensor = torch.randint(0, vocabulary_size, (1, 32))
    torch_input_tensor[0, ::4] = pad_token
    torch_input_tensor[0, 1] = 5
    torch_weights = torch_random((vocabulary_size, 64), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(
        ttnn.from_torch(torch_input_tensor.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
        device,
    )
    weights = ttnn.to_device(ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), device)
    output_tensor = ttnn.embedding(input_tensor, weights, padding_idx=pad_token, layout=ttnn.TILE_LAYOUT)
    assert_equal(torch_output_tensor, ttnn.to_torch(output_tensor))


# Regression for the chunked-tilize embedding path with non-multiple-of-cap
# tile counts (i.e. partial trailing chunk). The chunked reader/compute path
# previously assumed each chunk had the same tile count and read
# `weight_block_size / num_chunks` bytes (integer division) per row, which
# left the last chunk's CB slot partially uninitialised when
# `num_tiles_per_block` did not evenly divide. Each entry below is a
# previously failing (D, tile_count) pair drawn from the wider sweep,
# including a prime tile count to exercise the worst-case partial chunk.
@pytest.mark.parametrize(
    "hidden_embedding_dim",
    [
        8224,  # tile_count = 257 — prime, tiny last chunk
        8320,  # tile_count = 260 — smallest known failing chunked config
        10752,  # tile_count = 336 — Gemma-4 per-layer embedding
        15488,  # tile_count = 484
    ],
)
@pytest.mark.parametrize("batch_size", [1])
@pytest.mark.parametrize("sentence_size", [64])
@pytest.mark.parametrize("vocabulary_size", [256])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("output_mem_config", [ttnn.DRAM_MEMORY_CONFIG])
def test_embedding_chunked_partial_last_chunk(
    device,
    hidden_embedding_dim,
    batch_size,
    sentence_size,
    vocabulary_size,
    dtype,
    input_mem_config,
    output_mem_config,
):
    torch.manual_seed(0)

    torch_input_tensor = torch.randint(0, vocabulary_size, (batch_size, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    torch_output_tensor = torch.nn.functional.embedding(torch_input_tensor, torch_weights)

    input_tensor = ttnn.to_device(ttnn.from_torch(torch_input_tensor), device, memory_config=input_mem_config)
    weights = ttnn.to_device(ttnn.from_torch(torch_weights, dtype=dtype), device, memory_config=input_mem_config)

    output_tensor = ttnn.embedding(input_tensor, weights, memory_config=output_mem_config, layout=ttnn.TILE_LAYOUT)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


def _embedding_indices(shape, vocabulary_size, embeddings_type):
    """Random indices valid for the embeddings type; PADDED gets every fifth index set to its pad token."""
    if embeddings_type == ttnn.EmbeddingsType.BINARY:
        vocabulary_size = 2
    indices = torch.randint(0, vocabulary_size, shape)
    pad_token = None
    if embeddings_type == ttnn.EmbeddingsType.PADDED:
        pad_token = vocabulary_size - 1
        indices[..., ::5] = pad_token
    return indices, vocabulary_size, pad_token


def _indices_to_device(indices, index_dtype, layout, device):
    torch_indices = indices.to(torch.bfloat16) if index_dtype == ttnn.bfloat16 else indices
    return ttnn.from_torch(torch_indices, dtype=index_dtype, layout=layout, device=device)


# Row-major indices and output (RM program factory) for every embeddings type and index dtype. Long
# sentences make each core re-read several blocks of indices into its index scratchpad.
@pytest.mark.parametrize("index_dtype", [ttnn.uint32, ttnn.bfloat16])
@pytest.mark.parametrize(
    "embeddings_type", [ttnn.EmbeddingsType.GENERIC, ttnn.EmbeddingsType.PADDED, ttnn.EmbeddingsType.BINARY]
)
@pytest.mark.parametrize("batch_size, sentence_size, hidden_embedding_dim", [(3, 257, 128), (9, 512, 768)])
def test_embedding_rm_index_dtypes_and_types(
    device, index_dtype, embeddings_type, batch_size, sentence_size, hidden_embedding_dim
):
    torch.manual_seed(0)
    indices, vocabulary_size, pad_token = _embedding_indices((batch_size, sentence_size), 250, embeddings_type)
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)

    input_tensor = _indices_to_device(indices, index_dtype, ttnn.ROW_MAJOR_LAYOUT, device)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output_tensor = ttnn.embedding(
        input_tensor,
        weights,
        padding_idx=pad_token,
        embeddings_type=embeddings_type,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )

    expected = torch.nn.functional.embedding(indices, torch_weights)
    assert_equal(expected, ttnn.to_torch(output_tensor).reshape(expected.shape))


# Row-major indices with a height-sharded row-major output: the reader writes its rows straight into
# its own output shard (no writer kernel).
@pytest.mark.parametrize("index_dtype", [ttnn.uint32, ttnn.bfloat16])
@pytest.mark.parametrize(
    "embeddings_type", [ttnn.EmbeddingsType.GENERIC, ttnn.EmbeddingsType.PADDED, ttnn.EmbeddingsType.BINARY]
)
@pytest.mark.requires_grid_size((4, 1))
def test_embedding_rm_height_sharded_output(device, index_dtype, embeddings_type):
    torch.manual_seed(0)
    batch_size, sentence_size, hidden_embedding_dim, num_cores = 2, 128, 64, 4
    indices, vocabulary_size, pad_token = _embedding_indices((batch_size, sentence_size), 200, embeddings_type)
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    shard_spec = ttnn.ShardSpec(
        shard_grid, (batch_size * sentence_size // num_cores, hidden_embedding_dim), ttnn.ShardOrientation.ROW_MAJOR
    )
    output_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    input_tensor = _indices_to_device(indices, index_dtype, ttnn.ROW_MAJOR_LAYOUT, device)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output_tensor = ttnn.embedding(
        input_tensor,
        weights,
        padding_idx=pad_token,
        embeddings_type=embeddings_type,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=output_mem_config,
    )

    expected = torch.nn.functional.embedding(indices, torch_weights)
    assert_equal(expected, ttnn.to_torch(output_tensor).reshape(expected.shape))


# A sharded row-major output must be in L1: the reader writes rows straight into its own shard.
def test_embedding_rm_dram_sharded_output_rejected(device, expect_error):
    batch_size, sentence_size, hidden_embedding_dim, vocabulary_size = 2, 128, 64, 200
    indices = torch.randint(0, vocabulary_size, (batch_size, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    shard_spec = ttnn.ShardSpec(
        shard_grid, (batch_size * sentence_size, hidden_embedding_dim), ttnn.ShardOrientation.ROW_MAJOR
    )
    output_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, shard_spec)

    input_tensor = _indices_to_device(indices, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "Embedding sharded Row Major output must be in L1"):
        ttnn.embedding(input_tensor, weights, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=output_mem_config)


# Tile-layout indices (tilized-indices program factory) for every embeddings type and index dtype.
# The larger case makes each core re-read its index scratchpad: work is split in 16-row units, so
# the sentence is scaled with the grid to give every core more than one index tile.
@pytest.mark.parametrize("index_dtype", [ttnn.uint32, ttnn.bfloat16])
@pytest.mark.parametrize(
    "embeddings_type", [ttnn.EmbeddingsType.GENERIC, ttnn.EmbeddingsType.PADDED, ttnn.EmbeddingsType.BINARY]
)
@pytest.mark.parametrize("batch_size, sentence_size, hidden_embedding_dim", [(1, 32, 64), (2, 640, 128)])
def test_embedding_tiled_input_index_dtypes_and_types(
    device, index_dtype, embeddings_type, batch_size, sentence_size, hidden_embedding_dim
):
    torch.manual_seed(0)
    if sentence_size > 32:
        grid = device.compute_with_storage_grid_size()
        sentence_size = max(sentence_size, 32 * grid.x * grid.y)
    indices, vocabulary_size, pad_token = _embedding_indices((batch_size, sentence_size), 250, embeddings_type)
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)

    input_tensor = _indices_to_device(indices, index_dtype, ttnn.TILE_LAYOUT, device)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output_tensor = ttnn.embedding(
        input_tensor,
        weights,
        padding_idx=pad_token,
        embeddings_type=embeddings_type,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )

    expected = torch.nn.functional.embedding(indices, torch_weights)
    assert_equal(expected, ttnn.to_torch(output_tensor).reshape(expected.shape))


def test_embedding_sharded_output_rejects_zero_shard(device, expect_error):
    # Validation takes the output shard height and width modulo the tile size and divides by them.
    idx = ttnn.from_torch(torch.randint(0, 64, (1, 1, 1, 32)), dtype=ttnn.uint32, device=device)
    weights = ttnn.from_torch(torch.randn(1, 1, 64, 64).bfloat16(), device=device)
    out = ttnn.from_torch(torch.zeros(1, 1, 32, 64).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (0, 32), ttnn.ShardOrientation.ROW_MAJOR),
    )
    with expect_error(RuntimeError, "Shard shape must be non-zero"):
        ttnn.embedding(idx, weights, layout=ttnn.TILE_LAYOUT, memory_config=memory_config, output_tensor=out)


def _h3_embedding_lengths():
    # Per-chip packed rows served by the MiniMax-H3 DiT on 4x8 (74..470 tile rows), 148 as the warm point.
    return [148 * 32, 74 * 32, 287 * 32, 427 * 32, 470 * 32]


def _run_fused_gather(
    device,
    indices,
    torch_weights,
    embeddings_type=ttnn.EmbeddingsType.GENERIC,
    pad_token=None,
    weights_layout=ttnn.ROW_MAJOR_LAYOUT,
    runtime_rows=True,
):
    input_tensor = ttnn.from_torch(indices, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=weights_layout, device=device)
    output = ttnn.embedding(
        input_tensor,
        weights,
        padding_idx=pad_token,
        embeddings_type=embeddings_type,
        layout=ttnn.TILE_LAYOUT,
        runtime_rows=runtime_rows,  # the H3 call form; a TILE table is then untilized row-free as well
    )
    expected = torch.nn.functional.embedding(indices, torch_weights)
    assert_equal(expected, ttnn.to_torch(output).reshape(expected.shape))


@pytest.mark.parametrize("batch_size", [1, 2, 12])
@pytest.mark.parametrize("embeddings_type", [ttnn.EmbeddingsType.GENERIC, ttnn.EmbeddingsType.PADDED])
def test_embedding_fused_dynamic_index_length_flat_cache(device, batch_size, embeddings_type):
    """Fused tilized gather: the index length is a runtime word, so every served length hits one program."""
    torch.manual_seed(0)
    vocabulary_size, hidden_embedding_dim = 4096, 1344
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    def run(sentence_size):
        indices, _, pad_token = _embedding_indices((batch_size, sentence_size), vocabulary_size, embeddings_type)
        _run_fused_gather(device, indices, torch_weights, embeddings_type, pad_token)

    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    assert_program_cache_flat(device, run, _h3_embedding_lengths())
    assert device.num_program_cache_entries() == 1


@pytest.mark.parametrize("hidden_embedding_dim", [96, 32])
@pytest.mark.parametrize("weights_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm_table", "tile_table"])
def test_embedding_fused_dynamic_table_rows_flat_cache(device, hidden_embedding_dim, weights_layout):
    """The H3 output select: a capacity-sized index over a table whose row count follows the request.
    A TILE table adds the wrapper's untilize, which must stay flat too (two programs in all)."""
    torch.manual_seed(0)
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    capacity = 4096

    def run(table_rows):
        torch_weights = torch_random((table_rows, hidden_embedding_dim), -1.0, 1.0, dtype=torch.bfloat16)
        indices = torch.randint(0, table_rows, (1, capacity))
        _run_fused_gather(device, indices, torch_weights, weights_layout=weights_layout)

    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    assert_program_cache_flat(device, run, [rows * 8 for rows in _h3_embedding_lengths()])
    assert device.num_program_cache_entries() == (2 if weights_layout == ttnn.TILE_LAYOUT else 1)


def test_embedding_fused_width_or_dtype_change_misses(device):
    """Only the lengths are runtime: a new table width, index dtype or batch needs its own program."""
    torch.manual_seed(0)
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    def run(variant):
        batch, sentence_size, width, index_dtype = variant
        torch_weights = torch_random((512, width), -0.1, 0.1, dtype=torch.bfloat16)
        indices = torch.randint(0, 250, (batch, sentence_size))  # every index exact in a bfloat16 index tensor
        input_tensor = _indices_to_device(indices, index_dtype, ttnn.ROW_MAJOR_LAYOUT, device)
        weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        output = ttnn.embedding(input_tensor, weights, layout=ttnn.TILE_LAYOUT, runtime_rows=True)
        expected = torch.nn.functional.embedding(indices, torch_weights)
        assert_equal(expected, ttnn.to_torch(output).reshape(expected.shape))

    variants = [
        (1, 256, 128, ttnn.uint32),
        (1, 1024, 128, ttnn.uint32),
        (1, 256, 64, ttnn.uint32),  # table width: new program
        (1, 256, 128, ttnn.bfloat16),  # index dtype: new program
        (2, 256, 128, ttnn.uint32),  # batch: new program
    ]
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    assert_program_cache_flat(device, run, variants, miss_indices=(2, 3, 4))


@pytest.mark.parametrize("weights_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm_table", "tile_table"])
def test_embedding_fused_default_rows_miss_bit_exact(device, weights_layout):
    """Without the flag the index length and the table rows stay in the hash (main's program and split):
    every new length or table misses, down to a decode-sized [1, 32] index, and the output is bit-exact."""
    torch.manual_seed(0)
    from tests.ttnn.utils_for_testing import assert_program_cache_flat

    def run(variant):
        sentence_size, table_rows = variant
        torch_weights = torch_random((table_rows, 128), -0.1, 0.1, dtype=torch.bfloat16)
        indices = torch.randint(0, table_rows, (1, sentence_size))
        _run_fused_gather(device, indices, torch_weights, weights_layout=weights_layout, runtime_rows=False)

    variants = [(256, 512), (1024, 512), (32, 512), (256, 4096)]
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    assert_program_cache_flat(device, run, variants, miss_indices=(1, 2, 3))


@pytest.mark.parametrize(
    "batch_size, sentence_sizes, hidden_embedding_dim",
    [(1, [32], 768), (32, [32], 4096), (1, [32], 16384), (1, [148 * 32, 13 * 32], 32)],
    ids=["one_block", "decode_batch", "chunked_divisible", "long_then_short"],
)
def test_embedding_fused_idle_cores(device, batch_size, sentence_sizes, hidden_embedding_dim):
    """Fused tilized gather with fewer blocks than cores, on the first call and on a cache hit after a longer
    one: the idle cores return before tilize. The guard is only observable with TT_METAL_WATCHER=1 (the
    kernel_lib tilize asserts num_blocks > 0); without it the idle cores run an empty loop and pass anyway."""
    torch.manual_seed(0)
    vocabulary_size = 512
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)

    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    for sentence_size in sentence_sizes:
        indices = torch.randint(0, vocabulary_size, (batch_size, sentence_size))
        _run_fused_gather(device, indices, torch_weights)
    assert device.num_program_cache_entries() == 1


def test_embedding_fused_binary_table_rows_rechecked_on_hit(device, expect_error):
    """BINARY serves rows 0 and 1 of the table out of a local copy. The table's row count is not in the
    runtime-rows hash, so a one-row table hitting the two-row program must be refused on the hit."""
    torch.manual_seed(0)
    hidden_embedding_dim = 128
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    indices = torch.randint(0, 2, (1, 256))
    torch_weights = torch_random((2, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    _run_fused_gather(device, indices, torch_weights, ttnn.EmbeddingsType.BINARY)
    assert device.num_program_cache_entries() == 1

    input_tensor = ttnn.from_torch(torch.zeros((1, 256), dtype=torch.int64), dtype=ttnn.uint32, device=device)
    one_row_table = ttnn.from_torch(torch_weights[:1], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "must have 2 embeddings for BINARY"):
        ttnn.embedding(
            input_tensor,
            one_row_table,
            embeddings_type=ttnn.EmbeddingsType.BINARY,
            layout=ttnn.TILE_LAYOUT,
            runtime_rows=True,
        )


@pytest.mark.parametrize("runtime_rows", [True, False])
def test_embedding_fused_sharded_preallocated_output(device, runtime_rows):
    """A sharded preallocated output with no memory_config: the runtime-rows flag leaves it on the fused
    factory, which reads the shard spec off the output tensor."""
    torch.manual_seed(0)
    batch_size, sentence_size, hidden_embedding_dim, vocabulary_size = 2, 256, 1024, 4096
    num_cores_x, num_cores_y = 8, 1
    compute_grid_size = device.compute_with_storage_grid_size()
    if num_cores_x > compute_grid_size.x or num_cores_y > compute_grid_size.y:
        pytest.skip(f"Need a {num_cores_x}x{num_cores_y} core grid but device has {compute_grid_size}")
    shard_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1))]
    )
    shard_shape = (batch_size * sentence_size, hidden_embedding_dim // (num_cores_x * num_cores_y))
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    output_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec)

    indices = torch.randint(0, vocabulary_size, (batch_size, sentence_size))
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(indices, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    preallocated = ttnn.allocate_tensor_on_device(
        ttnn.Shape([batch_size, 1, sentence_size, hidden_embedding_dim]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        output_mem_config,
    )
    output = ttnn.embedding(
        input_tensor, weights, layout=ttnn.TILE_LAYOUT, output_tensor=preallocated, runtime_rows=runtime_rows
    )
    expected = torch.nn.functional.embedding(indices, torch_weights)
    assert_equal(expected, ttnn.to_torch(output).reshape(expected.shape))


def test_embedding_fused_rank2_preallocated_output_cache_hit(device):
    """1-D indices with a preallocated [S, H] output: the wrapper passes the output through at rank 2, so the
    hit-time check compares the folded tile grid, not a batch dim the output does not have."""
    torch.manual_seed(0)
    vocabulary_size, hidden_embedding_dim = 512, 128
    torch_weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    for sentence_size in (256, 256, 128):
        indices = torch.randint(0, vocabulary_size, (sentence_size,))
        input_tensor = ttnn.from_torch(indices, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        preallocated = ttnn.allocate_tensor_on_device(
            ttnn.Shape([sentence_size, hidden_embedding_dim]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        output = ttnn.embedding(
            input_tensor, weights, layout=ttnn.TILE_LAYOUT, output_tensor=preallocated, runtime_rows=True
        )
        expected = torch.nn.functional.embedding(indices, torch_weights)
        assert_equal(expected, ttnn.to_torch(output).reshape(expected.shape))
    assert device.num_program_cache_entries() == 1


def _repeated_token_indices(pattern, batch_size, sentence_size, vocabulary_size):
    positions = torch.arange(batch_size * sentence_size)
    if pattern == "all_zeros":
        indices = torch.zeros_like(positions)
    elif pattern == "runs_across_blocks":
        # Runs of 48 equal tokens cross the 32-index block boundaries of the reader.
        indices = (positions // 48) % vocabulary_size
    elif pattern == "alternating":
        indices = (positions % 2) * 7
    else:
        raise AssertionError(pattern)
    return indices.reshape(batch_size, sentence_size)


def _run_repeated_token_embedding(
    device, pattern, batch_size, sentence_size, hidden, vocabulary_size, layout, memory_config
):
    torch.manual_seed(0)
    torch_indices = _repeated_token_indices(pattern, batch_size, sentence_size, vocabulary_size)
    torch_weights = torch_random((vocabulary_size, hidden), -0.1, 0.1, dtype=torch.bfloat16)
    expected = torch.nn.functional.embedding(torch_indices, torch_weights)

    indices = ttnn.from_torch(torch_indices, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output = ttnn.embedding(
        indices,
        weights,
        embeddings_type=ttnn.EmbeddingsType.GENERIC,
        dtype=ttnn.bfloat16,
        layout=layout,
        memory_config=memory_config,
    )
    assert_equal(expected, ttnn.to_torch(output).reshape(expected.shape))


# Consecutive equal tokens reuse the row staged for the previous token instead of re-reading DRAM (row-major and
# tilize readers). Random indices from a large vocabulary almost never repeat, so these patterns force that path.
# With TILE output, hidden 17408 needs more than one chunk per row, which must keep reading from DRAM; the
# row-major reader only chunks rows above 1 MiB, so for ROW_MAJOR both hidden sizes run as a single chunk.
@pytest.mark.parametrize("pattern", ["all_zeros", "runs_across_blocks", "alternating"])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("hidden", [768, 17408])
def test_embedding_repeated_tokens(device, pattern, layout, hidden):
    _run_repeated_token_embedding(device, pattern, 2, 256, hidden, 1024, layout, ttnn.DRAM_MEMORY_CONFIG)


# Width-sharded TILE output: each core reads only its column slice of a weight row (weight_offset != 0).
@pytest.mark.requires_grid_size((8, 4))
@pytest.mark.parametrize("pattern", ["all_zeros", "runs_across_blocks", "alternating"])
def test_embedding_repeated_tokens_width_sharded_tile_output(device, pattern):
    batch_size, sentence_size, hidden = 10, 96, 2048
    num_cores_x, num_cores_y = 8, 4
    shard_grid = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1))]
    )
    shard_spec = ttnn.ShardSpec(
        shard_grid, (batch_size * sentence_size, hidden // (num_cores_x * num_cores_y)), ttnn.ShardOrientation.ROW_MAJOR
    )
    memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec)
    _run_repeated_token_embedding(
        device, pattern, batch_size, sentence_size, hidden, 1024, ttnn.TILE_LAYOUT, memory_config
    )


def _embedding_rm_case(device, sentence_size):
    torch.manual_seed(0)
    torch_indices = torch.randint(0, 64, (1, sentence_size))
    torch_weights = torch.rand(64, 128)
    indices = ttnn.from_torch(torch_indices, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    weights = ttnn.from_torch(
        torch_weights.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    expected = torch.nn.functional.embedding(torch_indices, torch_weights.to(torch.bfloat16))
    return indices, weights, expected


# A row-major output (explicit, or implied by the row-major weight) cannot be typecast.
@pytest.mark.parametrize("sentence_size", [32, 10], ids=["aligned", "unaligned"])
@pytest.mark.parametrize("requested_dtype", [ttnn.float32, ttnn.bfloat8_b])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, None], ids=["explicit_rm", "default_layout"])
def test_embedding_row_major_output_rejects_dtype(device, sentence_size, requested_dtype, layout, expect_error):
    indices, weights, _ = _embedding_rm_case(device, sentence_size)
    with expect_error(RuntimeError, "Can only typecast output embeddings when producing TILE_LAYOUT output"):
        ttnn.embedding(indices, weights, layout=layout, dtype=requested_dtype)


# Requesting the dtype the row-major output already has must still succeed.
@pytest.mark.parametrize("sentence_size", [32, 10], ids=["aligned", "unaligned"])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, None], ids=["explicit_rm", "default_layout"])
def test_embedding_row_major_output_allows_same_dtype(device, sentence_size, layout):
    indices, weights, expected = _embedding_rm_case(device, sentence_size)
    output = ttnn.embedding(indices, weights, layout=layout, dtype=ttnn.bfloat16)
    assert output.dtype == ttnn.bfloat16
    assert_equal(expected, ttnn.to_torch(output).reshape(expected.shape))


# A BFLOAT8_B TILE weight is untilized to BFLOAT16 before the lookup, so a row-major output is BFLOAT16.
@pytest.mark.parametrize("sentence_size", [32, 10], ids=["aligned", "unaligned"])
def test_embedding_row_major_output_from_bf8_tile_weight(device, sentence_size):
    torch.manual_seed(0)
    torch_indices = torch.randint(0, 64, (1, sentence_size))
    torch_weights = torch.rand(64, 128)
    indices = ttnn.from_torch(torch_indices, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)

    # The untilized (bf16 rounded) table is what the lookup reads, so it is the reference.
    torch_untilized_weights = ttnn.to_torch(weights)
    expected = torch.nn.functional.embedding(torch_indices, torch_untilized_weights)
    output = ttnn.embedding(indices, weights, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
    assert output.dtype == ttnn.bfloat16
    assert_equal(expected, ttnn.to_torch(output).reshape(expected.shape))


def test_embedding_bf8_tile_weight_rejects_bf8_row_major_output(device, expect_error):
    indices, _, _ = _embedding_rm_case(device, 32)
    torch_weights = torch.rand(64, 128)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "Can only typecast output embeddings when producing TILE_LAYOUT output"):
        ttnn.embedding(indices, weights, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat8_b)


# An index at or past the table's row count has no row: it gets zeros, not whatever follows the
# table in DRAM. Another tensor is allocated right after the table so a read past the end returns
# its data. Covers each of the four reader kernels.
@pytest.mark.parametrize(
    "index_dtype, index_layout, output_layout, runtime_rows, padding_idx",
    [
        (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, False, None),
        (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, False, None),
        (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, True, None),
        (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, False, 2),
        (ttnn.uint32, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, False, None),
        (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, False, None),
    ],
    ids=["rm", "tile", "runtime_rows", "padded", "tile_indices", "bf16_indices"],
)
def test_embedding_out_of_range_index_reads_zeros(
    device, index_dtype, index_layout, output_layout, runtime_rows, padding_idx
):
    torch.manual_seed(0)
    vocabulary_size, hidden_embedding_dim = 64, 64
    torch_weights = torch.randn(vocabulary_size, hidden_embedding_dim).to(torch.bfloat16)
    torch_other = (torch.arange(256 * hidden_embedding_dim) % 251 + 1000).reshape(256, -1).to(torch.bfloat16)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    other = ttnn.from_torch(torch_other, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    indices = torch.tensor([[1, 63, 64, 65, 100, 1000] + [2] * 26])

    input_tensor = _indices_to_device(indices, index_dtype, index_layout, device)
    output_tensor = ttnn.embedding(
        input_tensor, weights, padding_idx=padding_idx, layout=output_layout, runtime_rows=runtime_rows
    )

    in_range = indices < vocabulary_size
    expected = torch.nn.functional.embedding(indices * in_range, torch_weights) * in_range.unsqueeze(-1)
    result = ttnn.to_torch(output_tensor).reshape(expected.shape)
    ttnn.deallocate(other)
    assert_equal(expected, result)


# BINARY reads its two rows from a local cache; an index of 2 or more has no row and gets zeros.
def test_embedding_binary_out_of_range_index_reads_zeros(device):
    torch.manual_seed(0)
    torch_weights = torch.randn(2, 64).to(torch.bfloat16)
    weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    indices = torch.tensor([[0, 1, 2, 3, 1000] + [1] * 27])

    input_tensor = ttnn.from_torch(indices, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    output_tensor = ttnn.embedding(
        input_tensor, weights, embeddings_type=ttnn.EmbeddingsType.BINARY, layout=ttnn.ROW_MAJOR_LAYOUT
    )

    in_range = indices < 2
    expected = torch.nn.functional.embedding(indices * in_range, torch_weights) * in_range.unsqueeze(-1)
    assert_equal(expected, ttnn.to_torch(output_tensor).reshape(expected.shape))


# The runtime-rows program serves every table size, so the row bound is reset on each cache hit:
# index 100 reads zeros from a 64-row table and its row again from a 128-row table.
def test_embedding_runtime_rows_bound_follows_table_on_cache_hit(device):
    torch.manual_seed(0)
    indices = torch.tensor([[1, 63, 64, 100] + [2] * 28])
    input_tensor = ttnn.from_torch(indices, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    for table_rows in (128, 64, 128):
        torch_weights = torch.randn(table_rows, 64).to(torch.bfloat16)
        weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        other = ttnn.from_torch(
            torch.full((256, 64), 1000.0, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        )
        output_tensor = ttnn.embedding(input_tensor, weights, layout=ttnn.TILE_LAYOUT, runtime_rows=True)
        result = ttnn.to_torch(output_tensor).reshape(1, 32, 64)
        ttnn.deallocate(other)
        ttnn.deallocate(weights)

        in_range = indices < table_rows
        expected = torch.nn.functional.embedding(indices * in_range, torch_weights) * in_range.unsqueeze(-1)
        assert_equal(expected, result)
    assert device.num_program_cache_entries() == 1


# A row-major table can carry row padding (host pad keeps the logical shape). The bound is the
# logical row count: index 64 of a 64-row table padded to 96 rows reads zeros, not a padding row.
@pytest.mark.parametrize(
    "index_layout, output_layout, runtime_rows",
    [
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, False),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, False),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, True),
        (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, False),
    ],
    ids=["rm", "tile", "runtime_rows", "tile_indices"],
)
def test_embedding_padded_table_bound_is_logical_rows(device, index_layout, output_layout, runtime_rows):
    torch.manual_seed(0)
    vocabulary_size, padded_rows, hidden_embedding_dim = 64, 96, 64
    torch_weights = torch.randn(vocabulary_size, hidden_embedding_dim).to(torch.bfloat16)
    host_weights = ttnn.from_torch(torch_weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    host_weights = host_weights.pad([padded_rows, hidden_embedding_dim], [0, 0], 7.0)
    assert list(host_weights.shape) == [vocabulary_size, hidden_embedding_dim]
    assert list(host_weights.padded_shape) == [padded_rows, hidden_embedding_dim]
    weights = host_weights.to(device)
    indices = torch.tensor([[1, 63, 64, 65, 95, 100] + [2] * 26])

    input_tensor = _indices_to_device(indices, ttnn.uint32, index_layout, device)
    output_tensor = ttnn.embedding(input_tensor, weights, layout=output_layout, runtime_rows=runtime_rows)

    in_range = indices < vocabulary_size
    expected = torch.nn.functional.embedding(indices * in_range, torch_weights) * in_range.unsqueeze(-1)
    assert_equal(expected, ttnn.to_torch(output_tensor).reshape(expected.shape))
