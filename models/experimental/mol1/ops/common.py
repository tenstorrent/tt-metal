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


def default_bf16_math_fidelity() -> ttnn.MathFidelity:
    """Return default ``MathFidelity`` for BF16 trunk ops.

    Defaults to ``MathFidelity.HiFi3`` (exact 8x8 BF16 mantissa — passes all Stage 2b/2c unit
    test accuracy bars identically to HiFi4 while saving 9-23% on compute-bound matmuls/SwiGLU/BMM).
    Honors ``MOL1_BF16_HIFI4=1`` (forces ``HiFi4``) and ``MOL1_BF16_FIDELITY=HiFi2|HiFi3|HiFi4``.
    FP32 ops, LayerNorm, and Softmax always remain ``HiFi4``.
    """
    if os.environ.get("MOL1_BF16_HIFI4", "0").strip().lower() in ("1", "true", "yes"):
        return ttnn.MathFidelity.HiFi4
    override = os.environ.get("MOL1_BF16_FIDELITY", "").strip().lower()
    if override == "hifi4":
        return ttnn.MathFidelity.HiFi4
    if override == "hifi2":
        return ttnn.MathFidelity.HiFi2
    return ttnn.MathFidelity.HiFi3


def default_bf16_high_precision() -> bool:
    """Return whether BF16 trunk ops should force HiFi4 (gated by ``MOL1_BF16_HIFI4=1``)."""
    return default_bf16_math_fidelity() == ttnn.MathFidelity.HiFi4


def round_up_tile(n: int, align: int = TILE_SIZE) -> int:
    """Round ``n`` up to the next multiple of ``align``."""
    return ((n + align - 1) // align) * align


def get_compute_kernel_config(
    device,
    dtype: ttnn.DataType,
    *,
    high_precision: Optional[bool] = None,
    packer_l1_acc: bool = True,
):
    """Return standard Mol-1 compute kernel config for ``dtype``.

    Lossless spec rules:
    - BF16: HiFi3 + fp32_dest_acc_en=True + math_approx_mode=False (HiFi4 if ``MOL1_BF16_HIFI4=1`` or ``high_precision=True``)
    - FP32: HiFi4 + fp32_dest_acc_en=True + math_approx_mode=False
    """
    if dtype == ttnn.float32:
        fidelity = ttnn.MathFidelity.HiFi4
    elif high_precision is True:
        fidelity = ttnn.MathFidelity.HiFi4
    elif high_precision is False:
        fidelity = ttnn.MathFidelity.HiFi3
    else:
        fidelity = default_bf16_math_fidelity()
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=packer_l1_acc,
    )


_SIGMOID_UNARY_ACT = [ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)]


def multiply_sigmoid_gate(
    x: ttnn.Tensor,
    gate_raw: ttnn.Tensor,
    *,
    dtype: Optional[ttnn.DataType] = None,
) -> ttnn.Tensor:
    """Compute ``x * sigmoid(gate_raw)`` without triggering ``minimal_matmul``'s slow fused-SIGMOID path.

    In BF16, fuses ``sigmoid`` into BinaryNg ``ttnn.multiply(..., input_tensor_b_activations=[SIGMOID])``
    for zero extra DRAM traffic. In FP32, computes ``ttnn.sigmoid`` + ``ttnn.multiply`` to preserve
    full 23-bit FP32 accuracy.
    """
    eff_dtype = x.dtype if dtype is None else dtype
    if eff_dtype == ttnn.float32 or x.dtype == ttnn.float32 or gate_raw.dtype == ttnn.float32:
        g = ttnn.sigmoid(gate_raw)
        out = ttnn.multiply(x, g)
        ttnn.deallocate(g)
        return out
    return ttnn.multiply(x, gate_raw, input_tensor_b_activations=_SIGMOID_UNARY_ACT)


def get_minimal_matmul_config(
    device,
    m_rows: int,
    k_dim: int,
    n_dim: int,
    *,
    chunks: int = 1,
    fuse_swiglu: bool = False,
) -> Optional[ttnn.MinimalMatmulConfig]:
    """Return Sweep-C tuned BF16 ``MinimalMatmulConfig`` for hot Mol-1 trunk shapes, or ``None``."""
    if m_rows < 65536:
        return None
    kt = round_up_tile(k_dim) // TILE_SIZE
    nt_per_chunk = (round_up_tile(n_dim) // TILE_SIZE) // chunks
    grid = device.compute_with_storage_grid_size()
    if chunks == 4 and nt_per_chunk >= 4:
        # TriMul 4-way split [a_p, b_p, a_g, b_g]: 16x10x4 (C=320, -16.1%) / 16x8x4 (C=448, -23.5%).
        k_blk = 10 if kt == 10 else (8 if kt >= 8 else kt)
        return ttnn.MinimalMatmulConfig(
            M_block_size=16,
            K_block_size=k_blk,
            N_block_size=4,
            subblock_h=2,
            subblock_w=2,
            compute_with_storage_grid_size=grid,
        )
    if fuse_swiglu and chunks == 1 and kt == 10 and nt_per_chunk >= 4:
        # Pairformer Transition SwiGLU (c_in=320 -> 2560): 8x10x4 (-14.5% on 4-chip shard).
        return ttnn.MinimalMatmulConfig(
            M_block_size=8,
            K_block_size=10,
            N_block_size=4,
            subblock_h=2,
            subblock_w=2,
            compute_with_storage_grid_size=grid,
        )
    return None


def layernorm_to_dtype(
    x: ttnn.Tensor,
    *,
    weight: Optional[ttnn.Tensor],
    bias: Optional[ttnn.Tensor],
    epsilon: float,
    target_dtype: ttnn.DataType,
    compute_kernel_config,
    program_config=None,
) -> ttnn.Tensor:
    """Run ``ttnn.layer_norm`` emitting ``target_dtype`` directly (avoids FP32->BF16 typecast pass).

    When ``x.dtype == ttnn.float32`` and ``target_dtype == ttnn.bfloat16``, enables Welford so
    FP32 statistics avoid TF32 unpack truncation while packing BF16 output in a single kernel.
    """
    if x.dtype != target_dtype:
        if x.dtype == ttnn.float32 and target_dtype == ttnn.bfloat16:
            return ttnn.layer_norm(
                x,
                weight=weight,
                bias=bias,
                epsilon=epsilon,
                program_config=ttnn.LayerNormDefaultProgramConfig(use_welford=True),
                compute_kernel_config=compute_kernel_config,
                dtype=target_dtype,
            )
        x_cast = ttnn.typecast(x, target_dtype)
        out = ttnn.layer_norm(
            x_cast,
            weight=weight,
            bias=bias,
            epsilon=epsilon,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
        )
        ttnn.deallocate(x_cast)
        return out
    return ttnn.layer_norm(
        x,
        weight=weight,
        bias=bias,
        epsilon=epsilon,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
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


def fp32_matmul_accurate(
    a: ttnn.Tensor,
    b: ttnn.Tensor,
    bias: Optional[ttnn.Tensor] = None,
    *,
    device=None,
    fused_activation=None,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> ttnn.Tensor:
    """High-accuracy FP32 matmul avoiding Blackhole's one-sided FP32->TF32 unpack truncation.

    Computes ``a_hi @ b_hi + a_hi @ b_lo + a_lo @ b_hi`` using HiFi4 + FP32 destination
    accumulation (``packer_l1_acc=False`` so ``ttnn.matmul`` uses ``UnpackToDestFp32`` across K
    blocks), achieving ~0.03% RMSE/std and ``std_ratio ≈ 1.0000`` vs 0.15% / ``0.9986`` for raw
    TF32 FP32 matmul.
    """
    if device is None:
        device = a.device()
    ck = get_compute_kernel_config(device, ttnn.float32, high_precision=True, packer_l1_acc=False)
    a_hi, a_lo = _split_fp32_to_bf16_pair(a)
    b_hi, b_lo = _split_fp32_to_bf16_pair(b)

    p0 = ttnn.matmul(
        a_hi,
        b_hi,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        compute_kernel_config=ck,
        dtype=ttnn.float32,
    )
    p1 = ttnn.matmul(
        a_hi,
        b_lo,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        compute_kernel_config=ck,
        dtype=ttnn.float32,
    )
    ttnn.deallocate(a_hi)
    ttnn.deallocate(b_lo)
    s01 = ttnn.add(p0, p1)
    ttnn.deallocate(p0)
    ttnn.deallocate(p1)

    p2 = ttnn.matmul(
        a_lo,
        b_hi,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        compute_kernel_config=ck,
        dtype=ttnn.float32,
    )
    ttnn.deallocate(a_lo)
    ttnn.deallocate(b_hi)
    out = ttnn.add(s01, p2)
    ttnn.deallocate(s01)
    ttnn.deallocate(p2)

    if bias is not None:
        out_b = ttnn.add(out, bias)
        ttnn.deallocate(out)
        out = out_b

    if fused_activation is not None:
        if fused_activation == ttnn.UnaryOpType.SIGMOID or (
            isinstance(fused_activation, ttnn.UnaryWithParam)
            and fused_activation.op_type == ttnn.UnaryOpType.SIGMOID
        ):
            act = ttnn.sigmoid(out)
            ttnn.deallocate(out)
            out = act
        elif fused_activation == ttnn.UnaryOpType.RELU or (
            isinstance(fused_activation, ttnn.UnaryWithParam)
            and fused_activation.op_type == ttnn.UnaryOpType.RELU
        ):
            act = ttnn.relu(out)
            ttnn.deallocate(out)
            out = act
        elif fused_activation == ttnn.UnaryOpType.SILU or (
            isinstance(fused_activation, ttnn.UnaryWithParam)
            and fused_activation.op_type == ttnn.UnaryOpType.SILU
        ):
            act = ttnn.silu(out)
            ttnn.deallocate(out)
            out = act
        else:
            raise ValueError(f"Unsupported fused_activation in fp32_matmul_accurate: {fused_activation}")
    return out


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
) -> ttnn.Tensor:
    """Run ``x @ weight [+ bias]`` with ``ttnn.experimental.minimal_matmul`` (or split-BF16 FP32).

    ``weight`` is in TTNN layout ``[K, N]`` (i.e. PyTorch ``Linear.weight.T``),
    and ``bias`` (if present) has shape ``[1, N]``.

    For ``ttnn.float32``:
      - When ``use_fp32_split=True`` (default), uses ``fp32_matmul_accurate`` (2-term BF16 split
        with HiFi4 + FP32 accumulation), eliminating Blackhole's one-sided FP32->TF32 unpack
        truncation bias (``-0.14%/matmul``) and avoiding FP32 ``minimal_matmul`` L1 CB overflow.
      - When ``use_fp32_split=False``, falls back to ``minimal_matmul`` with a safe 4x4x4 L1
        ``MinimalMatmulConfig``.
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
