# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared compute configs, tiling/masking helpers, and linear wrappers for Mol-1 ops."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Optional

import torch

import ttnn

TILE_SIZE = 32


@dataclass(frozen=True)
class Mol1OpPrecision:
    """Optional precision overrides for non-FP32 (BF16/BFP8) Mol-1 ops & modules.

    The default ``Mol1OpPrecision()`` preserves 100% lossless behavior (BF16 weights,
    default HiFi3 math fidelity, ``fp32_dest_acc_en=True``, ``exp_approx_mode=False``).
    """

    weight_dtype: Optional[ttnn.DataType] = None
    math_fidelity: Optional[ttnn.MathFidelity] = None
    mm_fp32_dest_acc: bool = True
    bmm_math_fidelity: Optional[ttnn.MathFidelity] = None
    bmm_fp32_dest_acc: bool = True
    bmm_act_dtype: Optional[ttnn.DataType] = None
    sdpa_math_fidelity: Optional[ttnn.MathFidelity] = None
    sdpa_fp32_dest_acc: bool = True
    sdpa_exp_approx: bool = False
    sdpa_act_dtype: Optional[ttnn.DataType] = None

    def effective_weight_dtype(
        self,
        module_dtype: ttnn.DataType,
        *,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
    ) -> ttnn.DataType:
        """Return parameter dtype for linear weights (only quantizes non-FP32 heavy matrices)."""
        if module_dtype == ttnn.float32 or self.weight_dtype is None:
            return module_dtype
        if self.weight_dtype == ttnn.bfloat8_b:
            # Keep tiny/narrow projections (e.g. H=10/14 attention biases or 3D coord layers) in BF16.
            if (in_features is not None and in_features < TILE_SIZE) or (
                out_features is not None and out_features < TILE_SIZE
            ):
                return module_dtype
        return self.weight_dtype

    def is_default(self) -> bool:
        return (
            self.weight_dtype is None
            and self.math_fidelity is None
            and self.mm_fp32_dest_acc is True
            and self.bmm_math_fidelity is None
            and self.bmm_fp32_dest_acc is True
            and self.bmm_act_dtype is None
            and self.sdpa_math_fidelity is None
            and self.sdpa_fp32_dest_acc is True
            and self.sdpa_exp_approx is False
            and self.sdpa_act_dtype is None
        )


def default_bf16_math_fidelity() -> ttnn.MathFidelity:
    """Return default ``MathFidelity`` for BF16 trunk ops.

    Defaults to ``MathFidelity.HiFi3`` (exact 8x8 BF16 mantissa — passes all Stage 2b/2c unit
    test accuracy bars identically to HiFi4 while saving 9-23% on compute-bound matmuls/SwiGLU/BMM).
    Honors ``MOL1_BF16_HIFI4=1`` (forces ``HiFi4``) and ``MOL1_BF16_FIDELITY=LoFi|HiFi2|HiFi3|HiFi4``.
    FP32 ops, LayerNorm, and Softmax always remain ``HiFi4``.
    """
    if os.environ.get("MOL1_BF16_HIFI4", "0").strip().lower() in ("1", "true", "yes"):
        return ttnn.MathFidelity.HiFi4
    override = os.environ.get("MOL1_BF16_FIDELITY", "").strip().lower()
    if override == "hifi4":
        return ttnn.MathFidelity.HiFi4
    if override == "hifi2":
        return ttnn.MathFidelity.HiFi2
    if override == "lofi":
        return ttnn.MathFidelity.LoFi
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
    math_fidelity: Optional[ttnn.MathFidelity] = None,
    fp32_dest_acc_en: bool = True,
    math_approx_mode: bool = False,
):
    """Return standard Mol-1 compute kernel config for ``dtype``.

    Lossless spec rules:
    - BF16: HiFi3 + fp32_dest_acc_en=True + math_approx_mode=False (HiFi4 if ``MOL1_BF16_HIFI4=1`` or ``high_precision=True``)
    - FP32: HiFi4 + fp32_dest_acc_en=True + math_approx_mode=False
    """
    if dtype == ttnn.float32:
        return ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=packer_l1_acc,
        )
    if math_fidelity is not None:
        fidelity = math_fidelity
    elif high_precision is True:
        fidelity = ttnn.MathFidelity.HiFi4
    elif high_precision is False:
        fidelity = ttnn.MathFidelity.HiFi3
    else:
        fidelity = default_bf16_math_fidelity()
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=bool(math_approx_mode),
        fp32_dest_acc_en=bool(fp32_dest_acc_en),
        packer_l1_acc=packer_l1_acc,
    )


def get_sdpa_compute_kernel_config(
    device,
    dtype: ttnn.DataType,
    *,
    high_precision: Optional[bool] = None,
    op_precision: Optional[Mol1OpPrecision] = None,
):
    """Return compute kernel config for TTNN FlashAttention-2 SDPA."""
    if op_precision is None or dtype == ttnn.float32:
        return get_compute_kernel_config(device, dtype, high_precision=high_precision)
    fid = op_precision.sdpa_math_fidelity if op_precision.sdpa_math_fidelity is not None else op_precision.math_fidelity
    return get_compute_kernel_config(
        device,
        dtype,
        high_precision=high_precision,
        packer_l1_acc=False if not op_precision.sdpa_fp32_dest_acc else True,
        math_fidelity=fid,
        fp32_dest_acc_en=op_precision.sdpa_fp32_dest_acc,
        math_approx_mode=op_precision.sdpa_exp_approx,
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
    transpose_a: bool = False,
    transpose_b: bool = False,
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
        if split_mode == "minimal" and len(b.shape) == 2 and not transpose_a and not transpose_b:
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
        out = ttnn.matmul(
            a,
            b,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            compute_kernel_config=ck,
            dtype=ttnn.float32,
        )
        if bias is not None:
            out_b = ttnn.add(out, bias)
            ttnn.deallocate(out)
            out = out_b
        return _apply_fp32_fused_activation(out, fused_activation)

    fast_split = os.environ.get("MOL1_FP32_FAST_SPLIT", "1").strip() != "0"
    # HiFi4 + fp32_dest_acc_en preserves full 7x7 BF16 mantissa products (HiFi2 truncates SrcB to 5 bits).
    ck = get_compute_kernel_config(device, ttnn.float32, high_precision=True, packer_l1_acc=False)
    a_hi, a_lo = _split_fp32_to_bf16_pair(a)
    use_presplit = b_split is not None and fast_split
    if use_presplit:
        b_hi, b_lo = b_split
        owns_b_split = False
    else:
        b_hi, b_lo = _split_fp32_to_bf16_pair(b)
        owns_b_split = True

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
    if owns_b_split:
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
    if dtype is None and weight.dtype == ttnn.bfloat8_b and x.dtype != ttnn.bfloat8_b:
        dtype = x.dtype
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
