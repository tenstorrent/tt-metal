# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared compute configs, tiling/masking helpers, and linear wrappers for Mol-1 ops."""

from __future__ import annotations

import math
from typing import Optional

import torch

import ttnn

TILE_SIZE = 32


def round_up_tile(n: int, align: int = TILE_SIZE) -> int:
    """Round ``n`` up to the next multiple of ``align``."""
    return ((n + align - 1) // align) * align


def get_compute_kernel_config(
    device,
    dtype: ttnn.DataType,
    *,
    high_precision: bool = False,
    packer_l1_acc: bool = True,
):
    """Return standard Mol-1 compute kernel config for ``dtype``.

    Lossless spec rules:
    - BF16: HiFi2 + fp32_dest_acc_en=True + math_approx_mode=False
    - FP32 (or high_precision=True): HiFi4 + fp32_dest_acc_en=True + math_approx_mode=False
    """
    fidelity = (
        ttnn.MathFidelity.HiFi4
        if (dtype == ttnn.float32 or high_precision)
        else ttnn.MathFidelity.HiFi2
    )
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=packer_l1_acc,
    )


def get_layernorm_compute_config(device):
    """Return HiFi4 + fp32_dest_acc_en config for LayerNorm."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def get_softmax_compute_config(device):
    """Return HiFi4 + fp32_dest_acc_en config required for FP32 and accurate BF16 softmax."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def make_valid_token_mask_1d(
    n_valid: int,
    n_padded: int,
    device,
    dtype: ttnn.DataType = ttnn.bfloat16,
    *,
    shape: Optional[tuple[int, ...]] = None,
) -> ttnn.Tensor:
    """Create a 1.0/0.0 token validity mask of length ``n_padded`` (1 for [0..n_valid), 0 for padded).

    Default shape is ``(1, n_padded, 1)``.
    """
    assert n_padded >= n_valid > 0
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    mask = torch.zeros(n_padded, dtype=torch_dtype)
    mask[:n_valid] = 1.0
    if shape is None:
        shape = (1, n_padded, 1)
    mask = mask.reshape(shape)
    return ttnn.from_torch(mask, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def make_valid_pair_mask_2d(
    n_valid: int,
    n_padded: int,
    device,
    dtype: ttnn.DataType = ttnn.bfloat16,
    *,
    pair_mask: Optional[torch.Tensor] = None,
    trailing_singleton: bool = True,
) -> ttnn.Tensor:
    """Create a 2D pair validity mask ``[n_padded, n_padded, 1]`` (or ``[n_padded, n_padded]``).

    Entries inside ``[:n_valid, :n_valid]`` are 1.0 (or multiplied by ``pair_mask`` if given);
    all padded positions ``>= n_valid`` along either row or column axis are strictly 0.0.
    """
    assert n_padded >= n_valid > 0
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    mask = torch.zeros((n_padded, n_padded), dtype=torch_dtype)
    if pair_mask is not None:
        mask[:n_valid, :n_valid] = pair_mask[:n_valid, :n_valid].to(dtype=torch_dtype)
    else:
        mask[:n_valid, :n_valid] = 1.0
    if trailing_singleton:
        mask = mask.unsqueeze(-1)
    return ttnn.from_torch(mask, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def make_key_padding_bias_mask(
    n_valid: int,
    n_padded: int,
    device,
    dtype: ttnn.DataType = ttnn.bfloat16,
    *,
    neg_inf: float = float("-inf"),
    shape: Optional[tuple[int, ...]] = None,
) -> ttnn.Tensor:
    """Create a key-axis additive attention mask with 0.0 for valid keys and ``neg_inf`` for padded keys.

    Masking ONLY padded key columns ``[n_valid:n_padded]`` guarantees:
      1. Valid queries ``[0:n_valid]`` assign strictly 0 softmax weight to padded keys.
      2. Padded query rows ``[n_valid:n_padded]`` still see finite scores on valid keys ``[0:n_valid]``,
         avoiding NaN rows from ``softmax([-inf, ..., -inf])``.

    Default shape is ``(1, 1, 1, n_padded)`` (broadcastable to ``[B, H, Q, K]``).
    """
    assert n_padded >= n_valid > 0
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    mask = torch.zeros(n_padded, dtype=torch_dtype)
    if n_padded > n_valid:
        mask[n_valid:] = neg_inf
    if shape is None:
        shape = (1, 1, 1, n_padded)
    mask = mask.reshape(shape)
    return ttnn.from_torch(mask, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def minimal_matmul_linear(
    x: ttnn.Tensor,
    weight: ttnn.Tensor,
    bias: Optional[ttnn.Tensor] = None,
    *,
    device=None,
    compute_kernel_config=None,
    fused_activation=None,
    dtype: Optional[ttnn.DataType] = None,
) -> ttnn.Tensor:
    """Run ``x @ weight [+ bias]`` with ``ttnn.experimental.minimal_matmul``.

    ``weight`` is in TTNN layout ``[K, N]`` (i.e. PyTorch ``Linear.weight.T``),
    and ``bias`` (if present) has shape ``[1, N]``.
    """
    if device is None:
        device = x.device()
    if compute_kernel_config is None:
        compute_kernel_config = get_compute_kernel_config(device, x.dtype)
    return ttnn.experimental.minimal_matmul(
        x,
        weight,
        bias_tensor=bias,
        fused_activation=fused_activation,
        compute_kernel_config=compute_kernel_config,
        dtype=dtype,
    )
