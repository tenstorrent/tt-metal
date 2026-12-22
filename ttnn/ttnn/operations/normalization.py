# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


from typing import Optional

from loguru import logger

import ttnn
from ttnn.operations.golden_common import golden_to_output_dtype

from ttnn._ttnn.operations.normalization import (
    create_group_norm_input_mask,
    create_group_norm_input_negative_mask,
    determine_expected_group_norm_sharded_config_and_grid_size,
    _compute_num_virtual_cols,
    _find_expected_dram_grid,
)


def find_closest_largest_divisor(num: int, start_divisor: int):
    """Return the largest divisor of num that is <= start_divisor.

    Used to choose a core count that divides a work quota. Assumes
    1 <= start_divisor <= num. Decrements until a divisor is found.
    """
    divisor = start_divisor
    while num % divisor != 0:
        divisor = divisor - 1
    return divisor


def _golden_function(input_tensor: ttnn.Tensor, dim: Optional[int] = None, **_):
    import torch

    dim = -1 if dim is None else dim

    return torch.nn.Softmax(dim)(input_tensor)


ttnn.attach_golden_function(
    ttnn.softmax,
    golden_function=_golden_function,
)

ttnn.attach_golden_function(
    ttnn.softmax_in_place,
    golden_function=_golden_function,
)


def _golden_function(input_tensor: ttnn.Tensor, scale=None, mask=None, *_, **__):
    import torch

    # The public API names these scale and mask and makes both optional.
    input_tensor = input_tensor.float()
    if scale is not None:
        input_tensor = input_tensor * scale
    if mask is not None:
        input_tensor = input_tensor + mask
    return torch.softmax(input_tensor, dim=-1)


ttnn.attach_golden_function(
    ttnn.scale_mask_softmax_in_place,
    golden_function=_golden_function,
)

ttnn.attach_golden_function(
    ttnn.scale_mask_softmax,
    golden_function=_golden_function,
)

ttnn.attach_golden_function(
    ttnn.scale_causal_mask_hw_dims_softmax_in_place,
    golden_function=_golden_function,
)


SoftmaxProgramConfig = ttnn._ttnn.operations.normalization.SoftmaxProgramConfig
SoftmaxDefaultProgramConfig = ttnn._ttnn.operations.normalization.SoftmaxDefaultProgramConfig
SoftmaxShardedMultiCoreProgramConfig = ttnn._ttnn.operations.normalization.SoftmaxShardedMultiCoreProgramConfig


def _golden_function(
    input_tensor: ttnn.Tensor,
    *,
    epsilon=1e-12,
    residual_input_tensor=None,
    weight=None,
    bias=None,
    **_,
):
    import torch

    if residual_input_tensor is not None:
        input_tensor += residual_input_tensor

    if weight is not None:
        if len(weight.shape) >= 2:
            weight = weight.squeeze()
        weight = weight.to(input_tensor.dtype)

    if bias is not None:
        if len(bias.shape) >= 2:
            bias = bias.squeeze()
        bias = bias.to(input_tensor.dtype)

    return torch.nn.functional.layer_norm(input_tensor, (input_tensor.shape[-1],), weight, bias, eps=epsilon)


ttnn.attach_golden_function(ttnn.layer_norm, golden_function=_golden_function)


def _golden_function(
    input_tensor: ttnn.Tensor,
    weight=None,
    *,
    epsilon=1e-12,
    bias=None,
    residual_input_tensor=None,
    **_,
):
    import torch

    if residual_input_tensor is not None:
        input_tensor = input_tensor + residual_input_tensor

    variance = input_tensor.to(torch.float32).pow(2).mean(-1, keepdim=True)
    input_tensor = input_tensor * torch.rsqrt(variance + epsilon)

    if weight is not None and weight.dtype in [torch.float16, torch.bfloat16]:
        input_tensor = input_tensor.to(weight.dtype)

    return _apply_affine(input_tensor, weight, bias)


ttnn.attach_golden_function(ttnn.rms_norm, golden_function=_golden_function)


def _golden_function_batch_norm(
    input,
    *,
    running_mean=None,
    running_var=None,
    training=False,
    eps=1e-05,
    momentum=0.1,
    weight=None,
    bias=None,
    **_,
):
    import torch

    def to_channel_vector(parameter):
        return parameter.reshape(-1) if parameter is not None else None

    running_mean = to_channel_vector(running_mean)
    running_var = to_channel_vector(running_var)
    weight = to_channel_vector(weight)
    bias = to_channel_vector(bias)

    # TTNN stores channel parameters as [1,C,1,1], while PyTorch requires [C].
    # PyTorch also requires running statistics as a pair, so supply a neutral missing companion.
    channels = input.shape[1]
    if running_mean is None and running_var is not None:
        running_mean = torch.zeros(channels, dtype=input.dtype, device=input.device)
    elif running_var is None and running_mean is not None:
        running_var = torch.ones(channels, dtype=input.dtype, device=input.device)
    return torch.nn.functional.batch_norm(
        input,
        running_mean,
        running_var,
        weight,
        bias,
        training,
        momentum,
        eps,
    )


ttnn.attach_golden_function(ttnn.batch_norm, golden_function=_golden_function_batch_norm)


# All-gather stats tensors are laid out in tile-wide blocks: sum(x^2) rides column 0 of each
# block, and sum(x) column _TILE_WIDTH when present.
_TILE_WIDTH = 32


def _apply_affine(normalized, weight, bias):
    """Apply per-channel scale/shift, slicing padded parameters to the hidden width."""
    if weight is not None:
        weight = weight.reshape(-1)[: normalized.shape[-1]]
        normalized = normalized * weight.reshape(*([1] * (normalized.ndim - 1)), normalized.shape[-1])
    if bias is not None:
        bias = bias.reshape(-1)[: normalized.shape[-1]]
        normalized = normalized + bias.reshape(*([1] * (normalized.ndim - 1)), normalized.shape[-1])
    return normalized


def _golden_pre_all_gather_stats(input_tensor, residual_input_tensor, *, include_sum, dtype=None):
    """Pack partial statistics into tile-wide blocks; only the stat columns are well-defined."""
    import torch

    if residual_input_tensor is not None:
        input_tensor = input_tensor + residual_input_tensor
    *batch_dims, _ = input_tensor.shape
    stats_width = 2 * _TILE_WIDTH if include_sum else _TILE_WIDTH
    stats = torch.zeros((*batch_dims, stats_width), dtype=torch.float32)
    mask = torch.zeros((*batch_dims, stats_width), dtype=torch.bool)
    stats[..., 0] = (input_tensor**2).sum(dim=-1)
    mask[..., 0] = True
    if include_sum:
        stats[..., _TILE_WIDTH] = input_tensor.sum(dim=-1)
        mask[..., _TILE_WIDTH] = True
    stats = golden_to_output_dtype(stats, dtype)
    ttnn.decorators.set_golden_comparison_config(stats, method="allclose", scope="all", rtol=1e-2, atol=1e-2, mask=mask)
    return stats


def _golden_function_layer_norm_pre_all_gather(input_tensor, *, residual_input_tensor=None, dtype=ttnn.bfloat16, **_):
    # The stats tensor is two tiles wide: sum(x^2) rides the leftmost column of tile 0, sum(x) tile 1.
    return _golden_pre_all_gather_stats(input_tensor, residual_input_tensor, include_sum=True, dtype=dtype)


ttnn.attach_golden_function(ttnn.layer_norm_pre_all_gather, golden_function=_golden_function_layer_norm_pre_all_gather)


def _golden_function_layer_norm_post_all_gather(
    input_tensor, stats, *, epsilon=1e-12, weight=None, bias=None, dtype=None, **_
):
    import torch

    # Tile column 0 of each device block is sum(x^2), and column _TILE_WIDTH is sum(x).
    num_devices = stats.shape[-1] // (2 * _TILE_WIDTH)
    global_width = input_tensor.shape[-1] * num_devices
    ex2 = sum(stats[..., d * 2 * _TILE_WIDTH] for d in range(num_devices)) / global_width
    ex = sum(stats[..., d * 2 * _TILE_WIDTH + _TILE_WIDTH] for d in range(num_devices)) / global_width
    var = ex2 - ex**2
    normalized = (input_tensor - ex.unsqueeze(-1)) * torch.rsqrt(var.unsqueeze(-1) + epsilon)
    return golden_to_output_dtype(_apply_affine(normalized, weight, bias), dtype)


ttnn.attach_golden_function(
    ttnn.layer_norm_post_all_gather, golden_function=_golden_function_layer_norm_post_all_gather
)


def _golden_function_rms_norm_pre_all_gather(input_tensor, *, residual_input_tensor=None, dtype=ttnn.bfloat16, **_):
    # RMS norm only needs sum(x^2); the stats tensor is a single tile wide with sum(x^2) at column 0.
    return _golden_pre_all_gather_stats(input_tensor, residual_input_tensor, include_sum=False, dtype=dtype)


ttnn.attach_golden_function(ttnn.rms_norm_pre_all_gather, golden_function=_golden_function_rms_norm_pre_all_gather)


def _golden_function_rms_norm_post_all_gather(
    input_tensor, stats, *, epsilon=1e-12, weight=None, bias=None, dtype=None, **_
):
    import torch

    # Stats holds one per-device partial sum(x^2) in column 0 of each tile-wide block.
    num_devices = stats.shape[-1] // _TILE_WIDTH
    global_width = input_tensor.shape[-1] * num_devices
    ex2 = sum(stats[..., d * _TILE_WIDTH] for d in range(num_devices)) / global_width
    normalized = input_tensor * torch.rsqrt(ex2.unsqueeze(-1) + epsilon)
    return golden_to_output_dtype(_apply_affine(normalized, weight, bias), dtype)


ttnn.attach_golden_function(ttnn.rms_norm_post_all_gather, golden_function=_golden_function_rms_norm_post_all_gather)


def _golden_function_fused_rms_minimal(input_tensor, *_, residual_input_tensor=None, epsilon=1e-12, weight=None, **__):
    import torch

    # Fused distributed RMS norm: optional residual add, then RMS norm over the hidden dim with gamma scaling.
    if residual_input_tensor is not None:
        input_tensor = input_tensor + residual_input_tensor
    variance = input_tensor.to(torch.float32).pow(2).mean(-1, keepdim=True)
    normalized = input_tensor * torch.rsqrt(variance + epsilon)
    return _apply_affine(normalized, weight, None)


ttnn.attach_golden_function(ttnn.fused_rms_minimal, golden_function=_golden_function_fused_rms_minimal)


LayerNormProgramConfig = ttnn._ttnn.operations.normalization.LayerNormProgramConfig
LayerNormDefaultProgramConfig = ttnn._ttnn.operations.normalization.LayerNormDefaultProgramConfig
LayerNormShardedMultiCoreProgramConfig = ttnn._ttnn.operations.normalization.LayerNormShardedMultiCoreProgramConfig
LayerNormType = ttnn._ttnn.operations.normalization.LayerNormType
DistributedLayerNormStage = ttnn._ttnn.operations.normalization.DistributedLayerNormStage
LayerNormParams = ttnn._ttnn.operations.normalization.LayerNormParams
LayerNormInputs = ttnn._ttnn.operations.normalization.LayerNormInputs
LayerNormDeviceOperation = ttnn._ttnn.operations.normalization.LayerNormDeviceOperation
LayerNormMultiCoreProgramFactory = ttnn._ttnn.operations.normalization.LayerNormMultiCoreProgramFactory
LayerNormShardedProgramFactory = ttnn._ttnn.operations.normalization.LayerNormShardedProgramFactory
layernorm_default_compute_config = ttnn._ttnn.operations.normalization.layernorm_default_compute_config
rmsnorm_default_compute_config = ttnn._ttnn.operations.normalization.rmsnorm_default_compute_config
create_layernorm_program_config = ttnn._ttnn.operations.normalization.create_layernorm_program_config


def create_layer_norm_reciprocals(device: ttnn.Device, core_range_set: ttnn.CoreRangeSet, width: int):
    """
    Create reciprocals tensor for layer norm with Welford algorithm.

    Generates reciprocal values [1/1, 1/2, 1/3, ..., 1/width] where width is
    the per-core width in elements. The tensor is replicated for each core so that
    when sharded to L1 memory, each core has a complete copy.

    Required by LayerNorm backends that consume a reciprocal lookup table,
    including the streaming interleaved Welford kernel. The compact interleaved
    two-pass kernel uses compile-time reciprocals and does not require this tensor.

    Args:
        device: The device to create the tensor on.
        core_range_set: The set of cores to shard the reciprocals across.
        width: The width per core in elements (for sharded inputs, this is shard_spec.shape[1];
               for non-sharded inputs, this is the full tensor width).

    Returns:
        A HEIGHT_SHARDED tensor in L1 with shape (num_cores, width) containing
        the reciprocal lookup table values in float32 format.

    Example:
        >>> # For sharded input
        >>> shard_spec = input_tensor.memory_config().shard_spec
        >>> recip_tensor = ttnn.create_layer_norm_reciprocals(
        ...     device, shard_spec.grid, shard_spec.shape[1]
        ... )
        >>> # For non-sharded input
        >>> grid = device.compute_with_storage_grid_size()
        >>> core_range_set = ttnn.CoreRangeSet({
        ...     ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))
        ... })
        >>> recip_tensor = ttnn.create_layer_norm_reciprocals(
        ...     device, core_range_set, input_tensor.shape[-1]
        ... )
    """
    import torch

    num_cores = core_range_set.num_cores()

    # Compute reciprocals: 1/1, 1/2, 1/3, ..., 1/width
    reciprocals = [1.0 / (i + 1) for i in range(width)]

    # Replicate for all cores
    all_reciprocals = reciprocals * num_cores

    # Create torch tensor
    torch_tensor = torch.tensor(all_reciprocals, dtype=torch.float32).reshape(num_cores, width)

    # Create shard spec and memory config for HEIGHT_SHARDED L1
    recip_shard_spec = ttnn.ShardSpec(
        core_range_set,
        (1, width),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        recip_shard_spec,
    )

    # Convert to ttnn tensor on device
    recip_tensor = ttnn.from_torch(
        torch_tensor,
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=memory_config,
    )

    return recip_tensor


# group norm helper function


_GROUP_NORM_REMOVAL_ISSUE = "#69654"
_group_norm_deprecations_warned = set()


def _warn_group_norm_helper_deprecated(name, reason):
    # Helpers run per layer inside model loops, so each warns once per process.
    if name in _group_norm_deprecations_warned:
        return
    _group_norm_deprecations_warned.add(name)
    logger.warning(
        f"ttnn.{name} is deprecated: {reason}. It will be removed after the deprecation period; "
        f"see {_GROUP_NORM_REMOVAL_ISSUE}."
    )


def determine_expected_group_norm_dram_grid_size(*, device, num_channels, num_groups, input_nhw, num_batches=1):
    """Determine a valid core grid for DRAM interleaved (non-sharded) group norm.

    Delegates to the C++ implementation which finds the largest grid (x then y)
    within the device compute grid that satisfies the DRAM group-norm constraints.

    Deprecated: ttnn.group_norm ignores core_grid; removed after the deprecation period.

    Args:
        num_batches: Number of batches (N dimension). Used to ensure uniform
            multicast group sizes for correct kernel synchronization.

    Returns: CoreGrid
    """
    _warn_group_norm_helper_deprecated(
        "determine_expected_group_norm_dram_grid_size", "ttnn.group_norm ignores core_grid"
    )
    assert num_channels % num_groups == 0
    assert num_channels % ttnn.TILE_SIZE == 0
    compute_grid = device.compute_with_storage_grid_size()
    return _find_expected_dram_grid(compute_grid.x, compute_grid.y, num_channels, num_groups, input_nhw, num_batches)


def create_group_norm_weight_bias_rm(input_tensor, num_channels, num_cores_x):
    """Prepares a gamma/beta tensor in a padded [1,1,-1,32] format.

    - Splits channels into num_cores_x equal chunks
    - Pads each chunk to a multiple of 32 (tile width).
    - Returns a tensor reshaped to [1, 1, tiles_per_core_total, 32].

    Deprecated for ttnn.group_norm, which takes plain (1, 1, 1, C) weight and bias and unpacks this layout with extra
    device ops on every call. ttnn.experimental.dit_fused_distributed_groupnorm still reads this layout, so the helper
    does not warn.
    """
    import torch

    def find_ceil_divisible_by_32(n):
        return ((n + 31) // 32) * 32

    values_per_chunk = num_channels // num_cores_x
    zeros_to_insert = find_ceil_divisible_by_32(values_per_chunk) - values_per_chunk
    input_tensor = input_tensor.view(-1, values_per_chunk)
    input_tensor = torch.nn.functional.pad(input_tensor, (0, zeros_to_insert))
    input_tensor = input_tensor.flatten()
    input_tensor = input_tensor[: num_channels + zeros_to_insert * (num_channels // values_per_chunk)]
    return input_tensor.reshape(1, 1, -1, 32)


def dram_group_norm_virtual_columns(core_grid, num_channels, num_groups):
    """Choose number of virtual columns for DRAM params/mask generation.

    Delegates to the C++ implementation of compute_num_virtual_cols.

    Deprecated: only the native group_norm's DRAM masks and packed parameters used it; removed after the
    deprecation period.
    """
    _warn_group_norm_helper_deprecated(
        "operations.normalization.dram_group_norm_virtual_columns",
        "ttnn.group_norm no longer takes per-core packed parameters or masks",
    )
    result = _compute_num_virtual_cols(core_grid.x, num_groups, num_channels)
    assert result > 0, (
        f"dram_group_norm_virtual_columns: could not find a valid num_virtual_cols for "
        f"grid_x={core_grid.x}, num_channels={num_channels}, num_groups={num_groups}"
    )
    return result


def dram_group_norm_params_from_torch(
    torch_params,
    channels_per_device,
    groups_per_device,
    device,
    mesh_axis=None,
    core_grid=None,
    return_mask=True,
    dtype=ttnn.bfloat16,
):
    """
    Create group norm parameters from torch in row major layout. It currently supports sharding along 1 mesh dimension. Sharding along 2 dimensions to be added as needed.

    Deprecated: the parameters come back in the native op's per-core packed layout, which ttnn.group_norm unpacks
    with extra device ops on every call (it takes plain (1, 1, 1, C) weight and bias), and the mask is ignored.
    Removed after the deprecation period.

    Args:
        torch_params: List[torch.Tensor] or torch.Tensor. This is weight and or bias for the affine transformation.
        channels_per_device: Number of channels per device if using multi-device else number of channels
        groups_per_device: Number of groups per device if using multi-device else number of groups
        device: Device to create the group norm parameters on. Set to None if setting up on host. Must be provided if core_grid is None
        mesh_axis: Axis to shard the parameters on. Set to None if not sharding.
        core_grid: Core grid to use for the group norm parameters. Must be provided if device is None
        return_mask: Whether to return the mask.
        dtype: Data type to use for the group norm parameters.
    Returns:
        The prepared group norm parameters in the same order as torch_params. If return_mask is True, returns masks.
        Examples: [weight, bias], mask if return_mask is True, [weight, bias] if return_mask is False for inputs [torch_weight, torch_bias]
            Input: [torch_weight, torch_bias]   Output: [tt_weight, tt_bias], tt_mask if return_mask is True, [tt_weight, tt_bias] if return_mask is False
            Input: torch_weight                 Output: tt_weight, tt_mask if return_mask is True, tt_weight if return_mask is False
    """
    import torch

    _warn_group_norm_helper_deprecated(
        "dram_group_norm_params_from_torch",
        "it returns per-core packed parameters, which ttnn.group_norm unpacks on every call; pass plain "
        "(1, 1, 1, C) weight and bias",
    )
    assert core_grid or device, "Either core_grid or device must be provided to determine virtual columns"
    assert (
        channels_per_device % groups_per_device == 0
    ), f"channels_per_device {channels_per_device} must be divisible by groups_per_device {groups_per_device}"

    num_devices = 1
    mapper_dims = [None, None]
    if mesh_axis is not None:
        num_devices = tuple(device.shape)[mesh_axis]
        mapper_dims[mesh_axis] = 0  # shadding on channel dimension

    # Calculate number of virtual columns that will be used
    dev_core_grid = core_grid or device.core_grid
    num_virtual_cols = dram_group_norm_virtual_columns(dev_core_grid, channels_per_device, groups_per_device)
    tt_params = []
    torch_params_itr = [torch_params] if isinstance(torch_params, torch.Tensor) else torch_params

    # Create prepared device tensors for group norm
    for torch_param in torch_params_itr:
        computed_channels_per_device = torch_param.numel() // num_devices
        assert (
            computed_channels_per_device == channels_per_device
        ), f"Computed number of channels per device: {computed_channels_per_device} not equal to provided number of channels per device: {channels_per_device}"
        torch_sharded_lst = [
            # Non-aligned C: gamma/beta are one chunk padded to a multiple of 32, matching the padded input.
            ttnn.create_group_norm_weight_bias_rm(
                t, channels_per_device, num_virtual_cols if channels_per_device % 32 == 0 else 1
            )
            for t in torch_param.chunk(num_devices)
        ]
        tensor_to_shard = torch.cat(torch_sharded_lst, dim=0)

        tt_params.append(
            ttnn.from_torch(
                tensor_to_shard,
                dtype=dtype,
                device=device,
                mesh_mapper=ttnn.ShardTensor2dMesh(device, mesh_shape=tuple(device.shape), dims=mapper_dims),
            )
        )

    tt_params = tt_params[0] if isinstance(torch_params, torch.Tensor) else tt_params
    if return_mask:
        tt_mask = ttnn.create_group_norm_input_mask(channels_per_device, groups_per_device, num_virtual_cols, dtype)
        tt_mask = ttnn.to_device(tt_mask, device)
        return tt_params, tt_mask
    else:
        return tt_params


def find_max_tile_span(W, group_size, tile_width):
    """Finds the maximum (worst case) number of tiles a group of size group_size can span across.
    This helps in setting the mask width conservatively.
    """
    current_position = 0
    max_tile_span = 0

    while current_position < W:
        group_end = current_position + group_size
        start_tile = current_position // tile_width
        end_tile = (group_end - 1) // tile_width
        current_tile_span = end_tile - start_tile + 1
        max_tile_span = max(max_tile_span, current_tile_span)
        current_position = group_end
    return max_tile_span


def get_group_norm_cores_across_channel(memory_layout, core_grid, shard_orientation=None):
    """Compute effective cores that split the channel axis.

    For BLOCK_SHARDED, the channel axis lives in grid.y (COL_MAJOR)
    or grid.x (ROW_MAJOR).  When *shard_orientation* is not supplied
    the legacy COL_MAJOR behaviour is assumed.

    Deprecated: only the native group_norm's per-core masks and packed parameters used it; removed after the
    deprecation period.
    """
    _warn_group_norm_helper_deprecated(
        "get_group_norm_cores_across_channel", "ttnn.group_norm no longer takes per-core packed parameters or masks"
    )
    if memory_layout == ttnn.types.TensorMemoryLayout.BLOCK_SHARDED:
        if shard_orientation == ttnn.ShardOrientation.ROW_MAJOR:
            num_cores_across_channel = core_grid.x
        else:
            num_cores_across_channel = core_grid.y
    elif memory_layout == ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED:
        num_cores_across_channel = 1
    else:
        num_cores_across_channel = core_grid.x * core_grid.y

    return num_cores_across_channel


def _golden_function_group_norm(
    input_tensor,
    num_groups,
    *,
    epsilon=1e-12,
    weight=None,
    bias=None,
    memory_config=None,
    core_grid=None,
    return_mean_rstd=False,
    **_,
):
    import torch

    num_channels = input_tensor.shape[-1]

    def flat(parameter):
        if parameter is None:
            return None
        if parameter.numel() == num_channels:
            return parameter.reshape(-1).float()
        # Deprecated packed (1, 1, K, 32) layout with per-core 32-element padding.
        num_cores_across_channel = 1
        if memory_config is not None:
            shard_spec = getattr(memory_config, "shard_spec", None)
            if shard_spec is not None and shard_spec.shape[1] > 0 and num_channels % shard_spec.shape[1] == 0:
                num_cores_across_channel = num_channels // shard_spec.shape[1]
            elif core_grid is not None:
                layout = memory_config.memory_layout
                if layout == ttnn.types.TensorMemoryLayout.BLOCK_SHARDED:
                    orientation = getattr(shard_spec, "orientation", None) if shard_spec else None
                    num_cores_across_channel = (
                        core_grid.x if orientation == ttnn.ShardOrientation.ROW_MAJOR else core_grid.y
                    )
                elif layout != ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED:
                    num_cores_across_channel = core_grid.x * core_grid.y
        unpacked = parameter.reshape(num_cores_across_channel, -1)
        return unpacked[:, : num_channels // num_cores_across_channel].reshape(-1).float()

    input_tensor = input_tensor.permute(0, 3, 1, 2)
    output = torch.nn.functional.group_norm(input_tensor.float(), num_groups, flat(weight), flat(bias), eps=epsilon)
    output = output.permute(0, 2, 3, 1)
    if not return_mean_rstd:
        return output
    # Mirrors the op's [output, mean, rstd] return; mean and rstd are [1, 1, N, num_groups].
    grouped = input_tensor.float().reshape(input_tensor.shape[0], num_groups, -1)
    stats_shape = (1, 1, input_tensor.shape[0], num_groups)
    mean = grouped.mean(-1).reshape(stats_shape)
    rstd = torch.rsqrt(grouped.var(-1, unbiased=False) + epsilon).reshape(stats_shape)
    return [output, mean, rstd]


ttnn.attach_golden_function(
    ttnn.group_norm,
    golden_function=_golden_function_group_norm,
)


__all__ = []
