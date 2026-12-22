# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared compute configs, tiling/masking helpers, and linear wrappers for Mol-1 ops."""

from __future__ import annotations

import math
import os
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


def get_layernorm_program_config(dtype: ttnn.DataType):
    """Return Welford program config for FP32 LayerNorm (avoids TF32 intake truncation on Blackhole)."""
    if dtype == ttnn.float32:
        return ttnn.LayerNormDefaultProgramConfig(use_welford=True)
    return None


def safe_deallocate(tensor: ttnn.Tensor, *keep_tensors: Optional[ttnn.Tensor]) -> None:
    """Deallocate ``tensor`` only if its device buffer is not aliased by any tensor in ``keep_tensors``.

    Needed because ``ttnn.pad`` on TILE_LAYOUT tensors returns an in-place view sharing the
    input buffer whenever the requested padded shape fits within ``tensor.padded_shape``.
    """
    try:
        addr = tensor.buffer_address()
    except Exception:
        return
    for keep in keep_tensors:
        if keep is None:
            continue
        if keep is tensor:
            return
        try:
            if keep.buffer_address() == addr:
                return
        except Exception:
            continue
    ttnn.deallocate(tensor)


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


def _split_fp32_to_bf16_pair(x: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """Decompose an FP32 TILE tensor ``x`` into ``(hi, lo)`` BF16 tensors with ``x ≈ hi + lo``.

    Because each BF16 operand has 7 mantissa bits (<= Blackhole FPU's 10-bit TF32 SrcA/SrcB
    mantissa), both ``hi`` and ``lo`` unpack into the FPU with ZERO one-sided TF32 truncation
    bias, giving ~15 bits of mantissa precision and ``std_ratio ≈ 1.0000``.
    """
    hi = ttnn.typecast(x, ttnn.bfloat16)
    hi_f32 = ttnn.typecast(hi, ttnn.float32)
    rem = ttnn.subtract(x, hi_f32)
    ttnn.deallocate(hi_f32)
    lo = ttnn.typecast(rem, ttnn.bfloat16)
    ttnn.deallocate(rem)
    return hi, lo


def _apply_fp32_fused_activation(out: ttnn.Tensor, fused_activation) -> ttnn.Tensor:
    if fused_activation is None:
        return out
    if fused_activation == ttnn.UnaryOpType.SIGMOID or (
        isinstance(fused_activation, ttnn.UnaryWithParam)
        and fused_activation.op_type == ttnn.UnaryOpType.SIGMOID
    ):
        act = ttnn.sigmoid(out)
        ttnn.deallocate(out)
        return act
    if fused_activation == ttnn.UnaryOpType.RELU or (
        isinstance(fused_activation, ttnn.UnaryWithParam)
        and fused_activation.op_type == ttnn.UnaryOpType.RELU
    ):
        act = ttnn.relu(out)
        ttnn.deallocate(out)
        return act
    if fused_activation == ttnn.UnaryOpType.SILU or (
        isinstance(fused_activation, ttnn.UnaryWithParam)
        and fused_activation.op_type == ttnn.UnaryOpType.SILU
    ):
        act = ttnn.silu(out)
        ttnn.deallocate(out)
        return act
    raise ValueError(f"Unsupported fused_activation in fp32_matmul_accurate: {fused_activation}")


def fp32_matmul_accurate(
    a: ttnn.Tensor,
    b: ttnn.Tensor,
    bias: Optional[ttnn.Tensor] = None,
    *,
    device=None,
    fused_activation=None,
    b_split: Optional[tuple[ttnn.Tensor, ttnn.Tensor]] = None,
) -> ttnn.Tensor:
    """High-accuracy FP32 matmul on Blackhole.

    Controlled by environment variables (read at call time for interleaved A/B):
      - ``MOL1_FP32_SPLIT``:
          * ``"0"`` (default): Native FP32 ``ttnn.matmul`` with ``HiFi4`` + ``fp32_dest_acc_en=True``
            (~4.6x faster than 3-term split, PCC=0.9999998, RMSE/std=0.12%).
          * ``"minimal"``: Native FP32 ``ttnn.experimental.minimal_matmul`` (safe 4x4x4 L1 config)
            for 2D weights (fusing ``bias`` and ``fused_activation``), falling back to ``ttnn.matmul``
            for batched 3D/4D operands.
          * ``"1"``: 3-term BF16 split ``a_hi @ b_hi + a_hi @ b_lo + a_lo @ b_hi`` (HiFi4 + FP32
            accumulation, ~0.03% RMSE/std, ``std_ratio ≈ 1.0000``). Uses pre-split ``b_split`` when
            provided and ``MOL1_FP32_FAST_SPLIT != "0"``.
      - ``MOL1_FP32_L1_ACC``: ``"1"`` enables ``packer_l1_acc=True`` in native FP32 mode (default ``"0"``).
    """
    if device is None:
        device = a.device()
    split_mode = os.environ.get("MOL1_FP32_SPLIT", "0").strip().lower()

    if split_mode != "1":
        l1_acc = os.environ.get("MOL1_FP32_L1_ACC", "0").strip() == "1"
        ck = get_compute_kernel_config(device, ttnn.float32, high_precision=True, packer_l1_acc=l1_acc)
        if split_mode == "minimal" and len(b.shape) == 2:
            cfg = ttnn.MinimalMatmulConfig(
                M_block_size=4,
                K_block_size=4,
                N_block_size=4,
                subblock_h=2,
                subblock_w=2,
                compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
            )
            return ttnn.experimental.minimal_matmul(
                a,
                b,
                bias_tensor=bias,
                fused_activation=fused_activation,
                config=cfg,
                compute_kernel_config=ck,
                dtype=ttnn.float32,
            )
        out = ttnn.matmul(a, b, compute_kernel_config=ck, dtype=ttnn.float32)
        if bias is not None:
            out_b = ttnn.add(out, bias)
            ttnn.deallocate(out)
            out = out_b
        return _apply_fp32_fused_activation(out, fused_activation)

    fast_split = os.environ.get("MOL1_FP32_FAST_SPLIT", "1").strip() != "0"
    # BF16 operands have 7 mantissa bits so HiFi2 + fp32_dest_acc_en is bit-exact for BF16xBF16
    # at 2x FPU throughput vs HiFi4; keep HiFi4 when MOL1_FP32_FAST_SPLIT=0 for exact Stage 3 A/B baseline.
    ck = get_compute_kernel_config(
        device,
        ttnn.bfloat16 if fast_split else ttnn.float32,
        high_precision=not fast_split,
        packer_l1_acc=False,
    )
    a_hi, a_lo = _split_fp32_to_bf16_pair(a)
    use_presplit = b_split is not None and fast_split
    if use_presplit:
        b_hi, b_lo = b_split
        owns_b_split = False
    else:
        b_hi, b_lo = _split_fp32_to_bf16_pair(b)
        owns_b_split = True

    p0 = ttnn.matmul(a_hi, b_hi, compute_kernel_config=ck, dtype=ttnn.float32)
    p1 = ttnn.matmul(a_hi, b_lo, compute_kernel_config=ck, dtype=ttnn.float32)
    ttnn.deallocate(a_hi)
    if owns_b_split:
        ttnn.deallocate(b_lo)
    s01 = ttnn.add(p0, p1)
    ttnn.deallocate(p0)
    ttnn.deallocate(p1)

    p2 = ttnn.matmul(a_lo, b_hi, compute_kernel_config=ck, dtype=ttnn.float32)
    ttnn.deallocate(a_lo)
    if owns_b_split:
        ttnn.deallocate(b_hi)
    out = ttnn.add(s01, p2)
    ttnn.deallocate(s01)
    ttnn.deallocate(p2)

    if bias is not None:
        out_b = ttnn.add(out, bias)
        ttnn.deallocate(out)
        out = out_b

    return _apply_fp32_fused_activation(out, fused_activation)


def minimal_matmul_linear(
    x: ttnn.Tensor,
    weight: ttnn.Tensor,
    bias: Optional[ttnn.Tensor] = None,
    *,
    device=None,
    compute_kernel_config=None,
    fused_activation=None,
    dtype: Optional[ttnn.DataType] = None,
    config=None,
    use_fp32_split: bool = True,
    weight_split: Optional[tuple[ttnn.Tensor, ttnn.Tensor]] = None,
) -> ttnn.Tensor:
    """Run ``x @ weight [+ bias]`` with ``ttnn.experimental.minimal_matmul`` (or FP32 accurate path).

    ``weight`` is in TTNN layout ``[K, N]`` (i.e. PyTorch ``Linear.weight.T``),
    and ``bias`` (if present) has shape ``[1, N]``.
    """
    if device is None:
        device = x.device()
    is_fp32 = x.dtype == ttnn.float32 or weight.dtype == ttnn.float32 or dtype == ttnn.float32
    if is_fp32 and use_fp32_split and config is None:
        return fp32_matmul_accurate(
            x,
            weight,
            bias=bias,
            device=device,
            fused_activation=fused_activation,
            b_split=weight_split,
        )
    if compute_kernel_config is None:
        compute_kernel_config = get_compute_kernel_config(device, x.dtype)
    if config is None and is_fp32:
        config = ttnn.MinimalMatmulConfig(
            M_block_size=4,
            K_block_size=4,
            N_block_size=4,
            subblock_h=2,
            subblock_w=2,
            compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        )
    return ttnn.experimental.minimal_matmul(
        x,
        weight,
        bias_tensor=bias,
        fused_activation=fused_activation,
        config=config,
        compute_kernel_config=compute_kernel_config,
        dtype=dtype,
    )
