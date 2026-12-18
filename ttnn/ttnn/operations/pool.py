# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from typing import Tuple
from ttnn.operations.golden_common import golden_to_output_dtype


def prepare_torch_pool_input(input_tensor, batch_size, input_h, input_w, channels, padding, pad_fill_value):
    """
    Shared input preparation for pool2d golden functions.

    Reshapes (1, 1, N*H*W, C) -> (N, C, H, W) and converts padding:
    - 4D padding [pad_t, pad_b, pad_l, pad_r]: applies torch.nn.functional.pad manually, returns torch_padding=0
    - 2D padding (pad_h, pad_w): passes through as-is

    Returns:
        (input_nchw, torch_padding)
    """
    import torch

    input_nchw = input_tensor.reshape(batch_size, input_h, input_w, channels).permute(0, 3, 1, 2)

    if isinstance(padding, (list, tuple)) and len(padding) == 4:
        pad_t, pad_b, pad_l, pad_r = padding
        input_nchw = torch.nn.functional.pad(
            input_nchw, (pad_l, pad_r, pad_t, pad_b), mode="constant", value=pad_fill_value
        )
        torch_padding = 0
    elif isinstance(padding, (list, tuple)) and len(padding) == 2:
        torch_padding = padding
    else:
        torch_padding = padding

    return input_nchw, torch_padding


def pool_output_to_flat_nhwc(output_tensor):
    """Convert pool output from (N, C, H, W) -> (1, 1, N*H*W, C)."""
    N, C, H, W = output_tensor.shape
    return output_tensor.permute(0, 2, 3, 1).reshape(1, 1, N * H * W, C)


def prepare_grid_batching_expected_output(
    torch_output_nhwc, batch_size, grid_h, grid_w, channels, grid_batching_factor, batch_output_channels
):
    """
    Prepare expected PyTorch output for grid batching scenarios.

    Args:
        torch_output_nhwc: Original PyTorch output in NHWC format
        batch_size: Batch size
        grid_h: Grid height
        grid_w: Grid width (will be divided by grid_batching_factor)
        channels: Number of channels
        grid_batching_factor: Factor by which grid is batched
        batch_output_channels: Whether to batch channels or width dimension

    Returns:
        tuple: (expected_shape, torch_expected_nhwc)
    """
    new_grid_w = grid_w // grid_batching_factor

    if batch_output_channels:
        # batch_output_channels=True: output shape (N, H, W, C*K) - channels batched
        expected_shape = (batch_size, grid_h, new_grid_w, channels * grid_batching_factor)
        torch_expected_nhwc = (
            torch_output_nhwc.view(batch_size, grid_h, new_grid_w, grid_batching_factor, channels)
            .contiguous()
            .view(batch_size, grid_h, new_grid_w, channels * grid_batching_factor)
        )
    else:
        # batch_output_channels=False: output shape (N, H, W*K, C) - W dimension extended
        expected_shape = (batch_size, grid_h, new_grid_w * grid_batching_factor, channels)
        torch_expected_nhwc = torch_output_nhwc.view(batch_size, grid_h, new_grid_w * grid_batching_factor, channels)

    return expected_shape, torch_expected_nhwc


def golden_maxpool2d(
    input_tensor: ttnn.Tensor,
    batch_size: int,
    input_h: int,
    input_w: int,
    channels: int,
    kernel_size: Tuple[int, int],
    stride: Tuple[int, int],
    padding,  # Can be Tuple[int, int] or List[int, int, int, int]
    dilation: Tuple[int, int],
    ceil_mode: bool = False,
    return_indices: bool = False,
    dtype=None,
    **_,
):
    import torch

    explicit_padding = isinstance(padding, (list, tuple)) and len(padding) == 4
    if explicit_padding:
        pad_t, pad_b, pad_l, pad_r = padding
        if (pad_t, pad_l) == (pad_b, pad_r) and all(p <= k // 2 for p, k in zip((pad_t, pad_l), kernel_size)):
            padding = (pad_t, pad_l)
            explicit_padding = False

    input_nchw, torch_padding = prepare_torch_pool_input(
        input_tensor, batch_size, input_h, input_w, channels, padding, pad_fill_value=float("-inf")
    )

    output_tensor, indices = torch.nn.functional.max_pool2d(
        input_nchw,
        kernel_size=kernel_size,
        stride=stride,
        padding=torch_padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
        return_indices=True,
    )

    output_tensor = golden_to_output_dtype(pool_output_to_flat_nhwc(output_tensor), dtype)
    if return_indices:
        if explicit_padding:
            padded_w = input_w + pad_l + pad_r
            row = indices // padded_w - pad_t
            col = indices % padded_w - pad_l
            valid = (row >= 0) & (row < input_h) & (col >= 0) & (col < input_w)
            # A padded cell can win a tie with real -inf. Choose the first sampled input cell in
            # that window, accounting for dilation so the fallback is an actual candidate.
            out_h, out_w = indices.shape[-2:]
            row_start = torch.arange(out_h, device=indices.device)[:, None] * stride[0] - pad_t
            col_start = torch.arange(out_w, device=indices.device) * stride[1] - pad_l
            row_step = ((-row_start + dilation[0] - 1) // dilation[0]).clamp_min(0)
            col_step = ((-col_start + dilation[1] - 1) // dilation[1]).clamp_min(0)
            first_row = row_start + row_step * dilation[0]
            first_col = col_start + col_step * dilation[1]
            has_sample = (row_step < kernel_size[0]) & (col_step < kernel_size[1])
            has_sample = has_sample & (first_row < input_h) & (first_col < input_w)
            indices = torch.where(~valid & has_sample, first_row * input_w + first_col, row * input_w + col)
        return output_tensor, pool_output_to_flat_nhwc(indices)
    return output_tensor


ttnn.attach_golden_function(ttnn.max_pool2d, golden_maxpool2d)


def global_avg_pool2d(input_tensor, *, memory_config=None, dtype=None):
    """Global average pooling. Wrapper around avg_pool2d.

    Mirrors PyTorch where global pooling has no dedicated op — it always routes through
    pool2d/adaptive_avg_pool2d. avg_pool2d's pool2d() entry point detects the global-pool
    case (kernel == input spatial, no padding/dilation) and runs a single pool_sum reduction.

    The caller does not need to flatten to (1, 1, N*H*W, C); the fast path inside pool2d()
    handles rank-4 NHWC directly. Interleaved pad-to-tile padding (W padded on every H row)
    is stripped before that fold so the reduce does not sum pad rows.

    Args:
        input_tensor: Input tensor in NHWC format. Rank 2 [H,W], 3 [H,W,C], or 4 [N,H,W,C] accepted.

    Keyword Args:
        memory_config: Optional output memory config.
        dtype: Optional output data type.

    Returns:
        ttnn.Tensor of shape (N, 1, 1, C) in TILE layout.
    """
    shape = list(input_tensor.shape)
    rank = len(shape)
    if rank == 4:
        N, H, W, C = shape
    elif rank == 3:
        H, W, C = shape
        N = 1
    elif rank == 2:
        H, W = shape
        N, C = 1, 1
    else:
        raise ValueError(f"global_avg_pool2d expects rank 2, 3, or 4 input, got rank {rank}")

    # The avg_pool2d reduction fast path opts out for sharded inputs (it would force a
    # sharded→interleaved round-trip that erases the win for direct MobileNetV2-style
    # callers). For the global_avg_pool2d wrapper specifically, falling through to the
    # sliding-window path is wrong: it goes through halo, which needs L1_SMALL, and the
    # legacy C++ global_avg_pool2d device op called pool_sum directly with no halo —
    # so callers don't reserve L1_SMALL. Convert sharded inputs to interleaved here to
    # match legacy behavior. Buffer type is preserved.
    if input_tensor.memory_config().is_sharded():
        input_tensor = ttnn.to_memory_config(
            input_tensor,
            ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, input_tensor.memory_config().buffer_type),
        )

    out_dtype = dtype if dtype is not None else ttnn.bfloat16
    result = ttnn.avg_pool2d(
        input_tensor=input_tensor,
        batch_size=N,
        input_h=H,
        input_w=W,
        channels=C,
        kernel_size=(H, W),
        stride=(1, 1),
        padding=(0, 0),
        memory_config=memory_config,
        dtype=out_dtype,
        output_layout=ttnn.TILE_LAYOUT,  # match the legacy global_avg_pool2d's TILE output
    )
    # avg_pool2d returns flat (1, 1, N, C); restore (N, 1, 1, C) for backward compatibility.
    return ttnn.reshape(result, (N, 1, 1, C))


ttnn.global_avg_pool2d = global_avg_pool2d


def golden_global_avg_pool2d(input_tensor):
    import torch

    # ttnn operates on NHWC. torch.nn.functional.adaptive_avg_pool2d expects NCHW.
    # PyTorch has no dedicated global_avg_pool2d — it always routes through adaptive or pool2d.
    rank = input_tensor.dim()
    if rank == 2:
        # [H, W] -> [1, 1, H, W] (NCHW with N=C=1)
        input_nchw = input_tensor.unsqueeze(0).unsqueeze(0)
        output_nchw = torch.nn.functional.adaptive_avg_pool2d(input_nchw, output_size=(1, 1))
        return output_nchw.squeeze(0).squeeze(0)
    if rank == 3:
        # [H, W, C] (NHWC with N=1) -> [1, C, H, W] (NCHW)
        input_nchw = input_tensor.permute(2, 0, 1).unsqueeze(0)
        output_nchw = torch.nn.functional.adaptive_avg_pool2d(input_nchw, output_size=(1, 1))
        return output_nchw.squeeze(0).permute(1, 2, 0)
    # rank 4: [N, H, W, C] -> [N, C, H, W]
    input_nchw = input_tensor.permute(0, 3, 1, 2)
    output_nchw = torch.nn.functional.adaptive_avg_pool2d(input_nchw, output_size=(1, 1))
    return output_nchw.permute(0, 2, 3, 1)


ttnn.attach_golden_function(ttnn.global_avg_pool2d, golden_global_avg_pool2d)


def golden_rotate(
    input_tensor: ttnn.Tensor,
    angle: float,
    center=None,
    fill: float = 0.0,
    expand: bool = False,
    interpolation_mode: str = "nearest",
    **_,
):
    """
    Golden function for rotate operation using torchvision.transforms.functional.rotate.

    Args:
        input_tensor: Input tensor in NHWC format
        angle: Rotation angle in degrees (positive = counter-clockwise)
        center: Optional rotation center as (x, y) in pixel coordinates, where x is
                the horizontal/width coordinate and y is the vertical/height coordinate.
                If None, uses image center.
        fill: Fill value for areas outside the rotated tensor
        expand: Must be False (only same-size rotation supported)
        interpolation_mode: "nearest" or "bilinear"

    Returns:
        Rotated tensor in NHWC format
    """
    import torch
    import torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode

    # Convert NHWC to NCHW for torchvision
    torch_input_nchw = input_tensor.permute(0, 3, 1, 2).to(torch.float32)

    # Map interpolation mode
    if interpolation_mode == "nearest":
        torch_interp = InterpolationMode.NEAREST
    elif interpolation_mode == "bilinear":
        torch_interp = InterpolationMode.BILINEAR
    else:
        raise ValueError(f"Unsupported interpolation mode: {interpolation_mode}")

    # Apply rotation
    torch_output_nchw = TF.rotate(
        torch_input_nchw,
        angle=float(angle),
        interpolation=torch_interp,
        center=center,
        fill=fill,
    )

    # Convert back to NHWC and original dtype
    torch_output_nhwc = torch_output_nchw.permute(0, 2, 3, 1).to(input_tensor.dtype)

    return torch_output_nhwc


ttnn.attach_golden_function(ttnn.rotate, golden_rotate)


def _golden_avg_pool2d_asymmetric_padding(
    input_nchw, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override
):
    """
    avg_pool2d for 4-element padding [pad_t, pad_b, pad_l, pad_r] with pad_t != pad_b or pad_l != pad_r, which
    torch.nn.functional.avg_pool2d cannot express. Follows the same rules as the device (see
    SlidingWindowConfig::get_ceil_pad_hw): the output size is floor or ceil((in + pad_total - kernel) / stride) + 1, and
    with ceil_mode the last window is dropped when it would start at or past in + pad_top (pad_left). The divisor is the
    window clipped to the padded input when count_include_pad is set, or to the unpadded input otherwise; windows
    hanging past the padded input (ceil_mode) never count. divisor_override replaces the divisor.
    """
    import math
    import torch

    pad_t, pad_b, pad_l, pad_r = padding
    # Sums and the division run in float32 and the result is cast once at the end, like the device: the pool compute
    # kernel accumulates the window in DEST and scales by the per-window 1/divisor scalar before a single pack to the
    # output dtype, so bf16 inputs are not rounded between the sum and the division.
    output_dtype = input_nchw.dtype
    input_nchw = input_nchw.to(torch.float32)
    in_h, in_w = input_nchw.shape[-2:]
    kernel_h, kernel_w = kernel_size
    stride_h, stride_w = stride

    def out_size(in_size, kernel, stride_, pad_before, pad_total):
        span = in_size + pad_total - kernel
        if not ceil_mode:
            return span // stride_ + 1
        out = math.ceil(span / stride_) + 1
        if (out - 1) * stride_ >= in_size + pad_before:
            out -= 1
        return out

    out_h = out_size(in_h, kernel_h, stride_h, pad_t, pad_t + pad_b)
    out_w = out_size(in_w, kernel_w, stride_w, pad_l, pad_l + pad_r)

    # Zero-pad far enough on the bottom and right that every window of the output lies inside the buffer.
    extra_b = max(0, (out_h - 1) * stride_h + kernel_h - (in_h + pad_t + pad_b))
    extra_r = max(0, (out_w - 1) * stride_w + kernel_w - (in_w + pad_l + pad_r))
    pad = (pad_l, pad_r + extra_r, pad_t, pad_b + extra_b)

    def window_sums(x):
        # Window sums over the padded buffer; the kernel never overruns it, so no torch padding is involved.
        return torch.nn.functional.avg_pool2d(torch.nn.functional.pad(x, pad), kernel_size, stride, divisor_override=1)[
            ..., :out_h, :out_w
        ]

    sums = window_sums(input_nchw)
    if divisor_override is not None:
        return (sums / divisor_override).to(output_dtype)

    ones = torch.ones((1, 1, in_h, in_w), dtype=input_nchw.dtype)
    valid_count = window_sums(ones)
    if count_include_pad:
        # Padded input = unpadded input plus the explicit padding, without the ceil_mode overhang.
        ones_padded = torch.ones((1, 1, in_h + pad_t + pad_b, in_w + pad_l + pad_r), dtype=input_nchw.dtype)
        divisor = torch.nn.functional.avg_pool2d(
            torch.nn.functional.pad(ones_padded, (0, pad[1] - pad_r, 0, pad[3] - pad_b)),
            kernel_size,
            stride,
            divisor_override=1,
        )[..., :out_h, :out_w]
    else:
        divisor = valid_count
    return (sums / divisor).to(output_dtype)


def golden_avg_pool2d(
    input_tensor: ttnn.Tensor,
    batch_size: int,
    input_h: int,
    input_w: int,
    channels: int,
    kernel_size: Tuple[int, int],
    stride: Tuple[int, int],
    padding,  # Can be Tuple[int, int] or List[int, int, int, int]
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int = None,
    dtype=None,
    **_,
):
    """
    Golden function for avg_pool2d operation using torch.nn.functional.avg_pool2d.

    Args:
        input_tensor: Input tensor in (1, 1, N*H*W, C) format
        batch_size: Number of batches
        input_h: Input height
        input_w: Input width
        channels: Number of channels
        kernel_size: Pooling kernel size (kernel_h, kernel_w)
        stride: Pooling stride (stride_h, stride_w)
        padding: Can be 2D (pad_h, pad_w) or 4D [pad_t, pad_b, pad_l, pad_r]
        ceil_mode: Use ceiling for output shape calculation
        count_include_pad: Include padding in average calculation
        divisor_override: Override the divisor used in averaging

    Returns:
        Output tensor in (1, 1, N*out_H*out_W, C) format
    """
    import torch

    if isinstance(padding, (list, tuple)) and len(padding) == 4:
        pad_t, pad_b, pad_l, pad_r = padding
        if (pad_t, pad_l) != (pad_b, pad_r):
            input_nchw = input_tensor.reshape(batch_size, input_h, input_w, channels).permute(0, 3, 1, 2)
            output_tensor = _golden_avg_pool2d_asymmetric_padding(
                input_nchw, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override
            )
            return golden_to_output_dtype(pool_output_to_flat_nhwc(output_tensor), dtype)
        # Symmetric 4-element padding is the same as torch's 2-element padding (pad_t, pad_l).
        padding = (pad_t, pad_l)

    input_nchw, torch_padding = prepare_torch_pool_input(
        input_tensor, batch_size, input_h, input_w, channels, padding, pad_fill_value=0
    )

    output_tensor = torch.nn.functional.avg_pool2d(
        input_nchw,
        kernel_size=kernel_size,
        stride=stride,
        padding=torch_padding,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=divisor_override,
    )

    return golden_to_output_dtype(pool_output_to_flat_nhwc(output_tensor), dtype)


ttnn.attach_golden_function(ttnn.avg_pool2d, golden_avg_pool2d)


def golden_adaptive_avg_pool2d(
    input_tensor,
    batch_size: int,
    input_h: int,
    input_w: int,
    channels: int,
    output_size: Tuple[int, int],
    **_,
):
    """
    Golden function for adaptive_avg_pool2d operation using torch.nn.functional.adaptive_avg_pool2d.

    Args:
        input_tensor: Input tensor in (1, 1, N*H*W, C) format
        batch_size: Number of batches
        input_h: Input height
        input_w: Input width
        channels: Number of channels
        output_size: Target output size (out_h, out_w)

    Returns:
        Output tensor in (1, 1, N*out_H*out_W, C) format
    """
    import torch

    input_nchw = input_tensor.reshape(batch_size, input_h, input_w, channels).permute(0, 3, 1, 2)
    output_tensor = torch.nn.functional.adaptive_avg_pool2d(input_nchw, output_size=output_size)
    return pool_output_to_flat_nhwc(output_tensor)


if hasattr(ttnn, "adaptive_avg_pool2d"):
    ttnn.attach_golden_function(ttnn.adaptive_avg_pool2d, golden_adaptive_avg_pool2d)


def golden_adaptive_max_pool2d(
    input_tensor,
    batch_size: int,
    input_h: int,
    input_w: int,
    channels: int,
    output_size: Tuple[int, int],
    **_,
):
    """
    Golden function for adaptive_max_pool2d operation using torch.nn.functional.adaptive_max_pool2d.

    Args:
        input_tensor: Input tensor in (1, 1, N*H*W, C) format
        batch_size: Number of batches
        input_h: Input height
        input_w: Input width
        channels: Number of channels
        output_size: Target output size (out_h, out_w)

    Returns:
        Output tensor in (1, 1, N*out_H*out_W, C) format
    """
    import torch

    input_nchw = input_tensor.reshape(batch_size, input_h, input_w, channels).permute(0, 3, 1, 2)
    output_tensor, _ = torch.nn.functional.adaptive_max_pool2d(input_nchw, output_size=output_size, return_indices=True)
    return pool_output_to_flat_nhwc(output_tensor)


if hasattr(ttnn, "adaptive_max_pool2d"):
    ttnn.attach_golden_function(ttnn.adaptive_max_pool2d, golden_adaptive_max_pool2d)


def golden_upsample(
    input_tensor: ttnn.Tensor,
    scale_factor,
    mode: str = "nearest",
    **_,
):
    """
    Golden function for upsample operation using torch.nn.functional.interpolate.

    Args:
        input_tensor: Input tensor in (N, H, W, C) format
        scale_factor: Upsampling scale factor - int, float, [int, int], or [float, float]
        mode: Interpolation mode ("nearest" or "bilinear")

    Returns:
        Output tensor in (N, H, W, C) format
    """
    import torch

    # Normalize scale_factor to a tuple
    if isinstance(scale_factor, (int, float)):
        scale_factor = (scale_factor, scale_factor)

    input_nchw = input_tensor.permute(0, 3, 1, 2)
    output_nchw = torch.nn.functional.interpolate(input_nchw, scale_factor=scale_factor, mode=mode)
    return output_nchw.permute(0, 2, 3, 1)


ttnn.attach_golden_function(ttnn.upsample, golden_upsample)


def _grid_sample_precomputed_reference(input_tensor, grid, mode, N, H_grid, total_W, C):
    """Sample a packed precomputed grid with zero padding."""
    import torch

    if grid.dtype != torch.bfloat16:
        raise ValueError(
            f"A precomputed grid must be BFLOAT16 (its corner indices are int16 bit patterns), got {grid.dtype}."
        )

    H_in, W_in = input_tensor.shape[1], input_tensor.shape[2]
    elements_per_point = 2 if mode == "nearest" else 6

    # Unpack batched points from the last dimension into the width dimension.
    packed = grid.reshape(N, H_grid, total_W, elements_per_point)

    # Elements 0 and 1 are h0/w0 stored as int16 bit patterns bit_cast into bfloat16.
    corner_indices = packed.view(torch.int16).to(torch.int64)
    h0, w0 = corner_indices[..., 0], corner_indices[..., 1]

    flat_input = input_tensor.reshape(N, H_in * W_in, C).float()

    def gather(h, w):
        """input[n, h, w, :], or zero where the point falls outside the image."""
        valid = (h >= 0) & (h < H_in) & (w >= 0) & (w < W_in)
        idx = (h.clamp(0, H_in - 1) * W_in + w.clamp(0, W_in - 1)).reshape(N, -1, 1).expand(-1, -1, C)
        gathered = torch.gather(flat_input, 1, idx).reshape(N, H_grid, total_W, C)
        return torch.where(valid.unsqueeze(-1), gathered, 0)

    if mode == "nearest":
        output_nhwc = gather(h0, w0)
    else:
        # Elements 2..5 are the four bilinear weights as real bfloat16, in nw/ne/sw/se order.
        weights = packed[..., 2:6].float()
        output_nhwc = (
            weights[..., 0:1] * gather(h0, w0)
            + weights[..., 1:2] * gather(h0, w0 + 1)
            + weights[..., 2:3] * gather(h0 + 1, w0)
            + weights[..., 3:4] * gather(h0 + 1, w0 + 1)
        )

    return output_nhwc.to(input_tensor.dtype)


def golden_grid_sample(
    input_tensor: ttnn.Tensor,
    grid: ttnn.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
    use_precomputed_grid: bool = False,
    batch_output_channels: bool = False,
    grid_batching_factor: int = None,
    **_,
):
    """
    Golden function for grid_sample with normalized or precomputed grids.

    Args:
        input_tensor: Input tensor in (N, H_in, W_in, C) format
        grid: Grid tensor in (N, H_out, W_out, 2*K) format where K is the grid batching factor.
              When K=1, this is the standard (N, H_out, W_out, 2) grid.
              When K>1, K coordinate sets are packed into the last dimension.
        mode: Interpolation mode ("bilinear" or "nearest")
        padding_mode: Padding mode ("zeros", "border", or "reflection")
        align_corners: Whether to align corners
        use_precomputed_grid: Whether `grid` holds precomputed corner indices and interpolation
            weights (as produced by ttnn.prepare_grid_sample_grid) instead of normalized
            coordinates. Such a grid has 6*K elements per point for "bilinear" and 2*K for
            "nearest", must be BFLOAT16, and already has align_corners and padding_mode baked in,
            so those two arguments are ignored in this mode.
        batch_output_channels: Controls how grid batching factor K affects output dimensions.
            When False (default): extend W dimension - output shape (N, H_out, total_W // K, C).
            When True: batch output channels - output shape (N, H_out, total_W // K, C*K).
        grid_batching_factor: Explicit grid batching factor K. When provided, overrides the K
            derived from the grid's last dimension. This is needed when the grid is passed in
            un-batched form (last_dim=2, K=1) but the TTNN op uses a higher batching factor.

    Returns:
        Output tensor in (N, H_out, total_W // K, C) if batch_output_channels=False,
        or (N, H_out, total_W // K, C*K) if batch_output_channels=True,
        where total_W = W_out * K_grid (total sample points per row).
    """
    import torch

    N, H_grid, W_grid, last_dim = grid.shape

    C = input_tensor.shape[3]

    if use_precomputed_grid:
        K_grid = last_dim // (2 if mode == "nearest" else 6)
        total_W = W_grid * K_grid
        output_nhwc = _grid_sample_precomputed_reference(input_tensor, grid, mode, N, H_grid, total_W, C)
    else:
        K_grid = last_dim // 2

        input_nchw = input_tensor.permute(0, 3, 1, 2)

        # Unpack K_grid coordinate sets from last dim into the W dimension:
        # (N, H_grid, W_grid, 2*K_grid) -> (N, H_grid, W_grid*K_grid, 2)
        total_W = W_grid * K_grid
        grid_unpacked = grid.reshape(N, H_grid, total_W, 2)

        output_nchw = torch.nn.functional.grid_sample(
            input_nchw.float(),
            grid_unpacked.float(),
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )

        # Convert to NHWC: (N, C, H_grid, total_W) -> (N, H_grid, total_W, C)
        output_nhwc = output_nchw.permute(0, 2, 3, 1).to(input_tensor.dtype)

    # Use explicit grid_batching_factor if provided, otherwise use K_grid from grid shape
    effective_K = grid_batching_factor if grid_batching_factor is not None else K_grid

    expected_shape, output_nhwc = prepare_grid_batching_expected_output(
        output_nhwc, N, H_grid, total_W, C, effective_K, batch_output_channels
    )

    return output_nhwc.reshape(expected_shape)


ttnn.attach_golden_function(ttnn.grid_sample, golden_grid_sample)


def prepare_grid_sample_grid(*args, **kwargs):
    """
    Precomputes grid sample data for optimized kernel execution.

    This function takes a normalized grid tensor and precomputes the pixel coordinates
    and bilinear interpolation weights needed for grid sampling.

    Args:
        grid (ttnn.Tensor): Grid tensor of shape (N, H_out, W_out, 2) with normalized coordinates in [-1, 1]
        input_shape (List[int]): Input tensor dimensions [N, H_in, W_in, C] in NHWC format

    Keyword Args:
        padding_mode (str): How to handle out-of-bounds coordinates. Currently only "zeros" is supported.
        output_dtype (ttnn.DataType, optional): Data type for the output tensor. Default: bfloat16

    Returns:
        ttnn.Tensor: Precomputed grid tensor of shape (N, H_out, W_out, 6) where:
                    - [:, :, :, 0]: North-west height coordinate (as integer stored in bfloat16)
                    - [:, :, :, 1]: North-west width coordinate (as integer stored in bfloat16)
                    - [:, :, :, 2]: Weight for north-west pixel
                    - [:, :, :, 3]: Weight for north-east pixel
                    - [:, :, :, 4]: Weight for south-west pixel
                    - [:, :, :, 5]: Weight for south-east pixel

    Example:
        >>> # Create a normalized grid
        >>> grid = ttnn.from_torch(torch.randn(1, 8, 8, 2), dtype=ttnn.float32)
        >>> input_shape = [1, 32, 32, 64]  # N, H, W, C
        >>> precomputed_grid = ttnn.prepare_grid_sample_grid(grid, input_shape)
        >>> print(precomputed_grid.shape)  # [1, 8, 8, 6]
    """
    return ttnn._ttnn.operations.pool.prepare_grid_sample_grid(*args, **kwargs)
