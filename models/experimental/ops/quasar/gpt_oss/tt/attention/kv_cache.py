# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.common.utility_functions import is_quasar, nearest_y
from models.experimental.ops.quasar.gpt_oss.config import MeshConfig
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_cache_file_name, get_compute_grid_size
from models.experimental.ops.quasar.gpt_oss.utils.quasar_dtype import resolve_quasar_activation_dtype

from .config import AttentionConfig


def init_kv_cache(
    mesh_device,
    config: AttentionConfig,
    mesh_config: MeshConfig,
    paged_attention_config=None,
    cache_dtype=ttnn.bfloat8_b,
    tensor_cache_path=None,
):
    """
    Initialize KV cache for both paged and non-paged attention.

    Args:
        mesh_device: TTNN mesh device
        config: Attention configuration
        mesh_config: Mesh parallelization config
        paged_attention_config: Optional paged attention configuration
        cache_dtype: Data type for cache tensors (default: bfloat8_b)
        tensor_cache_path: Optional path for cache file

    Returns:
        List [k_cache, v_cache]
    """
    # Determine cache shape based on paged vs non-paged attention
    kv_cache_repeats = mesh_device.shape[0] if config.users_row_sharded else 1
    if paged_attention_config:
        # Paged attention cache shape: [max_num_blocks, num_kv_heads, block_size, head_dim]
        cache_shape = [
            paged_attention_config.max_num_blocks * kv_cache_repeats,
            config.num_kv_heads // mesh_device.shape[1],
            paged_attention_config.block_size,
            config.head_dim,
        ]
    else:
        # Standard cache shape: [batch_size, num_kv_heads, max_seq_len, head_dim]
        cache_shape = [
            config.max_local_batch_size * kv_cache_repeats,
            config.num_kv_heads // mesh_device.shape[1],
            config.max_seq_len,
            config.head_dim,
        ]

    # On Quasar, SDPA does not accept MXFP8 KV caches; keep block-float KV requests in bfloat16
    # even when BF8_AS_MXFP8P / BF8_AS_MXFP8R is enabled for weights.
    if is_quasar():
        cache_dtype = resolve_quasar_activation_dtype(cache_dtype)

    # Create K cache
    mesh_mapper = (
        ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(0, None))
        if config.users_row_sharded
        else ttnn.ReplicateTensorToMesh(mesh_device)
    )
    k_cache = ttnn.as_tensor(
        torch.zeros(cache_shape),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=cache_dtype,
        mesh_mapper=mesh_mapper,
        cache_file_name=get_cache_file_name(tensor_cache_path, f"k_cache_{cache_shape}"),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Create V cache
    v_cache = ttnn.as_tensor(
        torch.zeros(cache_shape),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=cache_dtype,
        mesh_mapper=mesh_mapper,
        cache_file_name=get_cache_file_name(tensor_cache_path, f"v_cache_{cache_shape}"),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    return [k_cache, v_cache]


def _kv_tile_bytes(dtype=None, bytes_per_elem: int | None = None, tile_bytes: int | None = None) -> int:
    """Return packed 32x32 tile byte size including block-float / MX scale metadata."""
    if tile_bytes is not None:
        if tile_bytes <= 0:
            raise ValueError(f"tile_bytes must be positive, got {tile_bytes}")
        return tile_bytes
    if dtype is not None:
        mxfp8_p = getattr(ttnn, "mxfp8_e4m3", None)
        mxfp8_r = getattr(ttnn, "mxfp8_e5m2", None)
        mxfp4 = getattr(ttnn, "mxfp4", None)
        if dtype == ttnn.bfloat16:
            return 2048
        if dtype == ttnn.bfloat8_b:
            return 1088
        if dtype == ttnn.bfloat4_b:
            return 576
        if dtype in (mxfp8_p, mxfp8_r) and dtype is not None:
            return 1056
        if dtype == mxfp4 and dtype is not None:
            return 544
        raise ValueError(f"Unsupported KV cache dtype for tile-byte estimation: {dtype}")
    if bytes_per_elem is None:
        return 1056  # Default to Quasar 8-bit MXFP8 packed tile size (1024 elem + 32 B scales).
    if bytes_per_elem <= 0:
        raise ValueError(f"bytes_per_elem must be positive, got {bytes_per_elem}")
    return 32 * 32 * bytes_per_elem


def paged_kv_cache_geometry(
    *,
    max_seq_len: int,
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    num_layers: int,
    tp: int = 1,
    dtype=None,
    tile_bytes: int | None = None,
    bytes_per_elem: int | None = None,
    sliding_window_layers: int = 0,
    sliding_window_size: int = 128,
) -> dict[str, int]:
    """Compute per-device paged KV cache block geometry and tile-packed memory footprint.

    Args:
        max_seq_len: Maximum context length per user (e.g. 131072 for 128K).
        batch_size: Local batch size per device (e.g. 1 for 1-Mod, 4 for 8-Mod TP=8).
        num_kv_heads: Global number of KV heads (8 for GPT-OSS 20B/120B).
        head_dim: Head dimension (64 for GPT-OSS).
        block_size: Tokens per paged KV block (multiple of 32, e.g. 64).
        num_layers: Total number of decoder layers (24 for 20B, 36 for 120B).
        tp: Tensor-parallel shard factor on KV heads (must divide num_kv_heads).
        dtype: Optional TTNN KV cache dtype (maps MXFP8 -> 1056 B/tile, BF8 -> 1088 B/tile,
            BF16 -> 2048 B/tile, including per-tile scale/exponent metadata).
        tile_bytes: Optional explicit packed 32x32 tile size in bytes (overrides ``dtype``).
        bytes_per_elem: Optional raw unpacked element byte width (used only if ``dtype`` and
            ``tile_bytes`` are omitted); defaults to Quasar MXFP8 (1056 B/tile) when all three are None.
        sliding_window_layers: Number of SWA layers using ``sliding_window_size`` KV instead of
            ``max_seq_len`` (e.g. 18 of 36 layers in GPT-OSS-120B). Defaults to 0 (uniform).
        sliding_window_size: Token capacity per user for SWA layers (128 in GPT-OSS).
    """
    if block_size <= 0 or block_size % 32 != 0:
        raise ValueError(f"block_size must be a positive multiple of 32, got {block_size}")
    if num_kv_heads % tp != 0:
        raise ValueError(f"num_kv_heads ({num_kv_heads}) must be divisible by tp ({tp})")
    if sliding_window_layers < 0 or sliding_window_layers > num_layers:
        raise ValueError(f"sliding_window_layers ({sliding_window_layers}) must be in [0, {num_layers}]")
    local_kv_heads = num_kv_heads // tp
    full_attn_layers = num_layers - sliding_window_layers
    blocks_per_user = -(-max_seq_len // block_size)
    total_blocks = batch_size * blocks_per_user
    swa_blocks_per_user = -(-sliding_window_size // block_size)
    swa_total_blocks = batch_size * swa_blocks_per_user
    # K and V caches each have shape [total_blocks, local_kv_heads, block_size, head_dim] in TILE layout.
    effective_tile_bytes = _kv_tile_bytes(dtype=dtype, bytes_per_elem=bytes_per_elem, tile_bytes=tile_bytes)
    tiles_per_block_kv = 2 * local_kv_heads * (-(-block_size // 32)) * (-(-head_dim // 32))
    bytes_per_block_kv = tiles_per_block_kv * effective_tile_bytes
    bytes_per_layer = total_blocks * bytes_per_block_kv
    swa_bytes_per_layer = swa_total_blocks * bytes_per_block_kv
    return {
        "local_kv_heads": local_kv_heads,
        "blocks_per_user": blocks_per_user,
        "total_blocks": total_blocks,
        "tile_bytes": effective_tile_bytes,
        "bytes_per_layer": bytes_per_layer,
        "full_attn_bytes": bytes_per_layer * full_attn_layers,
        "swa_bytes": swa_bytes_per_layer * sliding_window_layers,
        "total_bytes": bytes_per_layer * full_attn_layers + swa_bytes_per_layer * sliding_window_layers,
    }


def get_kv_memory_config(mesh_device, max_local_batch_size: int, num_local_kv_heads: int, head_dim: int):
    """
    Get sharded memory config for KV tensors in decode mode.

    Args:
        mesh_device: TTNN mesh device
        max_local_batch_size: Maximum local batch size per device
        num_local_kv_heads: Number of KV heads per device
        head_dim: Head dimension

    Returns:
        Sharded memory config for KV tensors
    """
    grid_size = get_compute_grid_size(mesh_device)
    grid_cores = grid_size.x * grid_size.y

    # KV tensors are [1, batch, num_local_kv_heads, head_dim] for decode (1 core per user up to
    # grid_cores; when batch > grid_cores, attention/decode.py micro-batches in chunks <= grid_cores).
    kv_num_cores = min(max_local_batch_size, grid_cores)
    kv_shard_height = nearest_y(num_local_kv_heads, ttnn.TILE_SIZE)
    kv_shard_width = head_dim

    kv_core_grid = ttnn.num_cores_to_corerangeset(kv_num_cores, grid_size, row_wise=True)

    return ttnn.create_sharded_memory_config(
        shape=(kv_shard_height, kv_shard_width),
        core_grid=kv_core_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
