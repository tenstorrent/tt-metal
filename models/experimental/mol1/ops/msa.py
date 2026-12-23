# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Memory-safe chunked MSA operations for Mol-1: OuterProductMean and MSAPairWeightedAveraging."""

from __future__ import annotations

import math
from typing import Optional

import torch

import ttnn

from .common import (
    TILE_SIZE,
    Mol1OpPrecision,
    get_compute_kernel_config,
    get_softmax_compute_config,
    make_key_padding_bias_mask,
    minimal_matmul_linear,
    multiply_sigmoid_gate,
    round_up_tile,
    safe_deallocate,
)
from .normalization import MolLayerNorm


def _linear_weight_to_ttnn(weight: torch.Tensor, device, dtype: ttnn.DataType) -> ttnn.Tensor:
    """Convert PyTorch ``Linear.weight`` ``[out_features, in_features]`` to TTNN ``[in_features, out_features]``."""
    w = weight.detach().to(device="cpu").transpose(0, 1).contiguous()
    return ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _linear_bias_to_ttnn(bias: Optional[torch.Tensor], device, dtype: ttnn.DataType) -> Optional[ttnn.Tensor]:
    """Convert PyTorch ``Linear.bias`` ``[out_features]`` to TTNN ``[1, out_features]``."""
    if bias is None:
        return None
    b = bias.detach().to(device="cpu").reshape(1, -1).contiguous()
    return ttnn.from_torch(b, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _unsqueeze_last_dim_tile(x_2d: ttnn.Tensor, rows: int, cols: int) -> ttnn.Tensor:
    """Reshape a 2D TILE tensor ``[rows, cols]`` to 3D ``[rows, cols, 1]`` in TILE layout safely."""
    rm = ttnn.to_layout(x_2d, ttnn.ROW_MAJOR_LAYOUT)
    rm_3d = ttnn.reshape(rm, (rows, cols, 1))
    out = ttnn.to_layout(rm_3d, ttnn.TILE_LAYOUT)
    ttnn.deallocate(rm)
    return out


class OuterProductMeanOp:
    """Chunked TTNN implementation of upstream Mol-1 ``OuterProductMean``.

    Matches ``mol.model.triangular.layers.OuterProductMean`` (Algorithm 10):
      1. ``ln = layer_norm(m)``
      2. ``a = linear_1(ln) * mask``, ``b = linear_2(ln) * mask``
      3. ``outer[i, j, c1, c2] = sum_s a[s, i, c1] * b[s, j, c2]``
      4. ``out = linear_out(outer.reshape(N, N, c_hidden^2)) / (sum_s mask[s, i]*mask[s, j] + eps)``

    Memory safety:
      - Never materializes the full ``[N, N, c_hidden^2]`` tensor in DRAM (which would
        be >2.7 GB in BF16 / >5.4 GB in FP32 at ``N=1160``).
      - Chunks ``layer_norm + linear_1 + linear_2`` over ``N_msa`` in blocks of
        ``msa_chunk_size`` so peak DRAM for ``ln [N_msa, N, c_m]`` is bounded.
      - Row-chunks the outer-product contraction and ``linear_out`` over ``i`` in blocks
        of ``row_chunk_size`` (and over ``N_msa`` in FP32 when ``N_msa_pad > msa_chunk_size``),
        applying ``linear_out.bias`` once to the full sum over ``N_msa`` before dividing by
        ``norm``.
      - Explicitly zero-pads non-32-aligned ``N`` and ``N_msa`` to tile boundaries so
        contractions and reshapes stay strictly tile-aligned with zero padding leakage.
    """

    def __init__(
        self,
        c_m: int,
        c_z: int,
        c_hidden: int,
        device,
        *,
        eps: float = 1e-3,
        dtype: ttnn.DataType = ttnn.bfloat16,
        row_chunk_size: int = 64,
        msa_chunk_size: int = 512,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
        layer_norm: Optional[MolLayerNorm] = None,
        w1: Optional[ttnn.Tensor] = None,
        w2: Optional[ttnn.Tensor] = None,
        w_out: Optional[ttnn.Tensor] = None,
        b_out: Optional[ttnn.Tensor] = None,
    ) -> None:
        if row_chunk_size <= 0 or row_chunk_size % TILE_SIZE != 0:
            raise ValueError(f"row_chunk_size must be a positive multiple of {TILE_SIZE}, got {row_chunk_size}")
        if msa_chunk_size <= 0 or msa_chunk_size % TILE_SIZE != 0:
            raise ValueError(f"msa_chunk_size must be a positive multiple of {TILE_SIZE}, got {msa_chunk_size}")
        self.c_m = int(c_m)
        self.c_z = int(c_z)
        self.c_hidden = int(c_hidden)
        self.eps = float(eps)
        self.device = device
        self.dtype = dtype
        self.row_chunk_size = int(row_chunk_size)
        self.msa_chunk_size = int(msa_chunk_size)

        mm_fid = op_precision.math_fidelity if op_precision is not None else None
        mm_fp32d = op_precision.mm_fp32_dest_acc if op_precision is not None else True
        self.compute_config = get_compute_kernel_config(
            device, dtype, high_precision=high_precision, math_fidelity=mm_fid, fp32_dest_acc_en=mm_fp32d
        )
        self.fp32_compute_config = get_compute_kernel_config(device, ttnn.float32)

        self.layer_norm = (
            layer_norm if layer_norm is not None else MolLayerNorm(self.c_m, device, dtype=dtype)
        )
        self.w1 = w1
        self.w2 = w2
        self.w_out = w_out
        self.b_out = b_out

    @classmethod
    def from_torch_module(
        cls,
        torch_opm: torch.nn.Module,
        device,
        dtype: ttnn.DataType = ttnn.bfloat16,
        *,
        row_chunk_size: int = 64,
        msa_chunk_size: int = 512,
    ) -> "OuterProductMeanOp":
        """Build ``OuterProductMeanOp`` from an upstream ``OuterProductMean`` module."""
        ln = MolLayerNorm.from_torch_module(torch_opm.layer_norm, device, dtype=dtype)
        w1 = _linear_weight_to_ttnn(torch_opm.linear_1.weight, device, dtype)
        w2 = _linear_weight_to_ttnn(torch_opm.linear_2.weight, device, dtype)
        w_out = _linear_weight_to_ttnn(torch_opm.linear_out.weight, device, dtype)
        b_out = _linear_bias_to_ttnn(torch_opm.linear_out.bias, device, dtype)
        return cls(
            c_m=int(torch_opm.c_m),
            c_z=int(torch_opm.c_z),
            c_hidden=int(torch_opm.c_hidden),
            device=device,
            eps=float(torch_opm.eps),
            dtype=dtype,
            row_chunk_size=row_chunk_size,
            msa_chunk_size=msa_chunk_size,
            layer_norm=ln,
            w1=w1,
            w2=w2,
            w_out=w_out,
            b_out=b_out,
        )

    def _project_ab(self, m: ttnn.Tensor, n_msa: int, n_res: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Compute ``a = linear_1(ln(m))`` and ``b = linear_2(ln(m))`` chunked over ``N_msa``."""
        if n_msa <= self.msa_chunk_size:
            ln = self.layer_norm(m)
            a = minimal_matmul_linear(ln, self.w1, device=self.device, compute_kernel_config=self.compute_config)
            b = minimal_matmul_linear(ln, self.w2, device=self.device, compute_kernel_config=self.compute_config)
            ttnn.deallocate(ln)
            return a, b

        a_chunks: list[ttnn.Tensor] = []
        b_chunks: list[ttnn.Tensor] = []
        for m_start in range(0, n_msa, self.msa_chunk_size):
            m_end = min(m_start + self.msa_chunk_size, n_msa)
            m_chunk = ttnn.slice(m, [m_start, 0, 0], [m_end, n_res, self.c_m])
            ln_chunk = self.layer_norm(m_chunk)
            ttnn.deallocate(m_chunk)
            a_chunk = minimal_matmul_linear(
                ln_chunk, self.w1, device=self.device, compute_kernel_config=self.compute_config
            )
            b_chunk = minimal_matmul_linear(
                ln_chunk, self.w2, device=self.device, compute_kernel_config=self.compute_config
            )
            ttnn.deallocate(ln_chunk)
            a_chunks.append(a_chunk)
            b_chunks.append(b_chunk)

        a = ttnn.concat(a_chunks, dim=0)
        b = ttnn.concat(b_chunks, dim=0)
        for t in a_chunks:
            ttnn.deallocate(t)
        for t in b_chunks:
            ttnn.deallocate(t)
        return a, b

    def _prepare_mask_and_inv_norm(
        self,
        mask: ttnn.Tensor,
        n_msa: int,
        n_res: int,
        n_msa_pad: int,
        n_pad: int,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Return zero-padded ``mask_3d [N_msa_pad, N_pad, 1]`` and ``inv_norm_3d [N_pad, N_pad, 1]``."""
        rank = len(mask.shape)
        if rank == 3 and mask.shape[-1] == 1:
            rm = ttnn.to_layout(mask, ttnn.ROW_MAJOR_LAYOUT)
            rm_2d = ttnn.reshape(rm, (n_msa, n_res))
            mask_2d = ttnn.to_layout(rm_2d, ttnn.TILE_LAYOUT)
            ttnn.deallocate(rm)
            owns_mask_2d = True
        elif rank == 2:
            mask_2d = mask
            owns_mask_2d = False
        else:
            raise ValueError(f"Expected mask shape [N_msa, N] or [N_msa, N, 1], got {tuple(mask.shape)}")

        pad_msa = n_msa_pad - n_msa
        pad_n = n_pad - n_res
        if pad_msa > 0 or pad_n > 0:
            mask_2d_pad = ttnn.pad(mask_2d, [(0, pad_msa), (0, pad_n)], value=0.0)
            if owns_mask_2d:
                safe_deallocate(mask_2d, mask_2d_pad)
            owns_mask_2d_pad = True
        else:
            mask_2d_pad = mask_2d
            owns_mask_2d_pad = owns_mask_2d

        # Compute norm = mask^T @ mask + eps in FP32 so large N_msa counts are exact.
        mask_2d_fp32 = (
            mask_2d_pad
            if mask_2d_pad.dtype == ttnn.float32
            else ttnn.typecast(mask_2d_pad, ttnn.float32)
        )
        norm_2d = ttnn.matmul(
            mask_2d_fp32,
            mask_2d_fp32,
            transpose_a=True,
            compute_kernel_config=self.fp32_compute_config,
            dtype=ttnn.float32,
        )
        if mask_2d_fp32 is not mask_2d_pad:
            ttnn.deallocate(mask_2d_fp32)
        norm_eps = ttnn.add(norm_2d, self.eps)
        ttnn.deallocate(norm_2d)
        inv_norm_2d_fp32 = ttnn.reciprocal(norm_eps)
        ttnn.deallocate(norm_eps)

        inv_norm_2d = (
            inv_norm_2d_fp32
            if self.dtype == ttnn.float32
            else ttnn.typecast(inv_norm_2d_fp32, self.dtype)
        )
        if inv_norm_2d is not inv_norm_2d_fp32:
            ttnn.deallocate(inv_norm_2d_fp32)
        inv_norm_3d = _unsqueeze_last_dim_tile(inv_norm_2d, n_pad, n_pad)
        ttnn.deallocate(inv_norm_2d)

        mask_2d_typed = (
            mask_2d_pad
            if mask_2d_pad.dtype == self.dtype
            else ttnn.typecast(mask_2d_pad, self.dtype)
        )
        mask_3d_pad = _unsqueeze_last_dim_tile(mask_2d_typed, n_msa_pad, n_pad)
        if mask_2d_typed is not mask_2d_pad:
            ttnn.deallocate(mask_2d_typed)
        if owns_mask_2d_pad:
            ttnn.deallocate(mask_2d_pad)

        return mask_3d_pad, inv_norm_3d

    def _forward_3d(
        self,
        m: ttnn.Tensor,
        mask: Optional[ttnn.Tensor] = None,
        *,
        ccl=None,
        n_pad_override: Optional[int] = None,
        n_msa_valid: Optional[int] = None,
        msa_valid_mask: Optional[ttnn.Tensor] = None,
        m_sharded: bool = False,
    ) -> ttnn.Tensor:
        if ccl is not None:
            return self._forward_3d_sharded(
                m,
                ccl=ccl,
                mask=mask,
                n_pad_override=n_pad_override,
                n_msa_valid=n_msa_valid,
                msa_valid_mask=msa_valid_mask,
                m_sharded=m_sharded,
            )
        n_msa, n_res, c_m = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])
        if c_m != self.c_m:
            raise ValueError(f"Expected input last dim c_m={self.c_m}, got {c_m}")
        c_h = self.c_hidden
        n_msa_pad = round_up_tile(n_msa)
        n_pad = round_up_tile(n_res)

        # 1. LayerNorm + linear_1/linear_2 projections (chunked over N_msa).
        a, b = self._project_ab(m, n_msa, n_res)

        # 2. Zero-pad [N_msa, N, c_h] -> [N_msa_pad, N_pad, c_h] so all downstream
        #    contractions and reshapes are strictly tile-aligned with zero leakage.
        pad_msa = n_msa_pad - n_msa
        pad_n = n_pad - n_res
        if pad_msa > 0 or pad_n > 0:
            a_pad = ttnn.pad(a, [(0, pad_msa), (0, pad_n), (0, 0)], value=0.0)
            b_pad = ttnn.pad(b, [(0, pad_msa), (0, pad_n), (0, 0)], value=0.0)
            safe_deallocate(a, a_pad)
            safe_deallocate(b, b_pad)
            a, b = a_pad, b_pad

        # 3. Apply explicit MSA mask (if provided) and prepare normalization factor.
        inv_norm_3d: Optional[ttnn.Tensor] = None
        inv_norm_scalar: Optional[float] = None
        if mask is not None:
            mask_3d_pad, inv_norm_3d = self._prepare_mask_and_inv_norm(
                mask, n_msa, n_res, n_msa_pad, n_pad
            )
            a_masked = ttnn.multiply(a, mask_3d_pad)
            b_masked = ttnn.multiply(b, mask_3d_pad)
            ttnn.deallocate(a)
            ttnn.deallocate(b)
            ttnn.deallocate(mask_3d_pad)
            a, b = a_masked, b_masked
        else:
            inv_norm_scalar = 1.0 / (float(n_msa) + self.eps)

        # 4. Row-chunked outer product contraction + linear_out + normalization.
        single_msa_matmul = n_msa_pad <= self.msa_chunk_size
        b_2d_full = ttnn.reshape(b, (n_msa_pad, n_pad * c_h)) if single_msa_matmul else None

        row_chunks: list[ttnn.Tensor] = []
        for row_start in range(0, n_pad, self.row_chunk_size):
            row_end = min(row_start + self.row_chunk_size, n_pad)
            row_c = row_end - row_start  # multiple of TILE_SIZE

            if single_msa_matmul:
                a_i = ttnn.slice(a, [0, row_start, 0], [n_msa_pad, row_end, c_h])
                a_i_perm = ttnn.permute(a_i, (1, 2, 0))
                ttnn.deallocate(a_i)
                a_2d = ttnn.reshape(a_i_perm, (row_c * c_h, n_msa_pad))
                outer_2d = ttnn.matmul(
                    a_2d,
                    b_2d_full,
                    compute_kernel_config=self.compute_config,
                    dtype=self.dtype,
                )
                ttnn.deallocate(a_i_perm)
                if a_2d is not a_i_perm:
                    ttnn.deallocate(a_2d)
            else:
                outer_2d_acc: Optional[ttnn.Tensor] = None
                for m_start in range(0, n_msa_pad, self.msa_chunk_size):
                    m_end = min(m_start + self.msa_chunk_size, n_msa_pad)
                    m_c = m_end - m_start
                    a_sub = ttnn.slice(a, [m_start, row_start, 0], [m_end, row_end, c_h])
                    a_sub_perm = ttnn.permute(a_sub, (1, 2, 0))
                    ttnn.deallocate(a_sub)
                    a_2d_sub = ttnn.reshape(a_sub_perm, (row_c * c_h, m_c))

                    b_sub = ttnn.slice(b, [m_start, 0, 0], [m_end, n_pad, c_h])
                    b_2d_sub = ttnn.reshape(b_sub, (m_c, n_pad * c_h))

                    # Accumulate across MSA chunks in FP32 to avoid BF16 inter-chunk drift.
                    part_fp32 = ttnn.matmul(
                        a_2d_sub,
                        b_2d_sub,
                        compute_kernel_config=self.fp32_compute_config,
                        dtype=ttnn.float32,
                    )
                    ttnn.deallocate(a_sub_perm)
                    if a_2d_sub is not a_sub_perm:
                        ttnn.deallocate(a_2d_sub)
                    ttnn.deallocate(b_sub)
                    if b_2d_sub is not b_sub:
                        ttnn.deallocate(b_2d_sub)

                    if outer_2d_acc is None:
                        outer_2d_acc = part_fp32
                    else:
                        new_acc = ttnn.add(outer_2d_acc, part_fp32)
                        ttnn.deallocate(outer_2d_acc)
                        ttnn.deallocate(part_fp32)
                        outer_2d_acc = new_acc

                assert outer_2d_acc is not None
                if self.dtype != ttnn.float32:
                    outer_2d = ttnn.typecast(outer_2d_acc, self.dtype)
                    ttnn.deallocate(outer_2d_acc)
                else:
                    outer_2d = outer_2d_acc

            outer_4d = ttnn.reshape(outer_2d, (row_c, c_h, n_pad, c_h))
            outer_4d_perm = ttnn.permute(outer_4d, (0, 2, 1, 3))
            ttnn.deallocate(outer_2d)
            if outer_4d is not outer_2d:
                ttnn.deallocate(outer_4d)
            outer_3d = ttnn.reshape(outer_4d_perm, (row_c, n_pad, c_h * c_h))

            out_chunk = minimal_matmul_linear(
                outer_3d,
                self.w_out,
                self.b_out,
                device=self.device,
                compute_kernel_config=self.compute_config,
            )
            ttnn.deallocate(outer_4d_perm)
            if outer_3d is not outer_4d_perm:
                ttnn.deallocate(outer_3d)

            if inv_norm_3d is not None:
                inv_norm_chunk = ttnn.slice(inv_norm_3d, [row_start, 0, 0], [row_end, n_pad, 1])
                normed = ttnn.multiply(out_chunk, inv_norm_chunk)
                ttnn.deallocate(inv_norm_chunk)
                ttnn.deallocate(out_chunk)
                out_chunk = normed
            else:
                assert inv_norm_scalar is not None
                normed = ttnn.multiply(out_chunk, inv_norm_scalar)
                ttnn.deallocate(out_chunk)
                out_chunk = normed

            row_chunks.append(out_chunk)

        if b_2d_full is not None and b_2d_full is not b:
            ttnn.deallocate(b_2d_full)
        ttnn.deallocate(a)
        ttnn.deallocate(b)
        if inv_norm_3d is not None:
            ttnn.deallocate(inv_norm_3d)

        if len(row_chunks) == 1:
            out = row_chunks[0]
        else:
            out = ttnn.concat(row_chunks, dim=0)
            for chunk in row_chunks:
                ttnn.deallocate(chunk)

        if n_pad != n_res:
            out_trimmed = ttnn.slice(out, [0, 0, 0], [n_res, n_res, self.c_z])
            ttnn.deallocate(out)
            out = out_trimmed
        return out

    def _forward_3d_sharded(
        self,
        m: ttnn.Tensor,
        *,
        ccl,
        mask: Optional[ttnn.Tensor] = None,
        n_pad_override: Optional[int] = None,
        n_msa_valid: Optional[int] = None,
        msa_valid_mask: Optional[ttnn.Tensor] = None,
        m_sharded: bool = False,
    ) -> ttnn.Tensor:
        """Compute OuterProductMean returning row-sharded ``[n_pad/P, n_pad, c_z]``.

        When ``m_sharded=True``, ``m`` is sharded along dim 0 (``N_msa``) across the mesh:
        each chip computes its partial outer product + ``w_out`` projection (without bias),
        then ``ccl.reduce_scatter_dim0`` sums across all chips and scatters rows ``[0..n_pad)``,
        followed by a single ``b_out`` add and ``1 / (n_msa_total + eps)`` scaling.
        """
        assert mask is None, "Explicit per-entry MSA mask is not yet supported in sharded OuterProductMeanOp"
        n_msa_local, n_res, c_m = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])
        if c_m != self.c_m:
            raise ValueError(f"Expected input last dim c_m={self.c_m}, got {c_m}")
        c_h = self.c_hidden
        n_msa_pad = round_up_tile(n_msa_local)
        n_pad = ccl.pad_len(n_res) if n_pad_override is None else int(n_pad_override)

        # 1. LayerNorm + linear_1/linear_2 projections (4x faster when m is N_msa-sharded!)
        a, b = self._project_ab(m, n_msa_local, n_res)

        # 2. Zero-pad [n_msa_local, n_res, c_h] -> [n_msa_pad, n_pad, c_h]
        pad_msa = n_msa_pad - n_msa_local
        pad_n = n_pad - n_res
        if pad_msa > 0 or pad_n > 0:
            a_pad = ttnn.pad(a, [(0, pad_msa), (0, pad_n), (0, 0)], value=0.0)
            b_pad = ttnn.pad(b, [(0, pad_msa), (0, pad_n), (0, 0)], value=0.0)
            safe_deallocate(a, a_pad)
            safe_deallocate(b, b_pad)
            a, b = a_pad, b_pad

        # Mask padded MSA rows (when total N_msa was not divisible by num_devices)
        if msa_valid_mask is not None:
            a_m = ttnn.multiply(a, msa_valid_mask)
            b_m = ttnn.multiply(b, msa_valid_mask)
            ttnn.deallocate(a)
            ttnn.deallocate(b)
            a, b = a_m, b_m

        # 3. Row-chunked outer product contraction + linear_out (WITHOUT bias when m_sharded!)
        single_msa_matmul = n_msa_pad <= self.msa_chunk_size
        b_2d_full = ttnn.reshape(b, (n_msa_pad, n_pad * c_h)) if single_msa_matmul else None

        row_chunks: list[ttnn.Tensor] = []
        for row_start in range(0, n_pad, self.row_chunk_size):
            row_end = min(row_start + self.row_chunk_size, n_pad)
            row_c = row_end - row_start

            if single_msa_matmul:
                a_i = ttnn.slice(a, [0, row_start, 0], [n_msa_pad, row_end, c_h])
                a_i_perm = ttnn.permute(a_i, (1, 2, 0))
                ttnn.deallocate(a_i)
                a_2d = ttnn.reshape(a_i_perm, (row_c * c_h, n_msa_pad))
                outer_2d = ttnn.matmul(
                    a_2d,
                    b_2d_full,
                    compute_kernel_config=self.compute_config,
                    dtype=self.dtype,
                )
                ttnn.deallocate(a_i_perm)
                if a_2d is not a_i_perm:
                    ttnn.deallocate(a_2d)
            else:
                outer_2d_acc: Optional[ttnn.Tensor] = None
                for m_start in range(0, n_msa_pad, self.msa_chunk_size):
                    m_end = min(m_start + self.msa_chunk_size, n_msa_pad)
                    m_c = m_end - m_start
                    a_sub = ttnn.slice(a, [m_start, row_start, 0], [m_end, row_end, c_h])
                    a_sub_perm = ttnn.permute(a_sub, (1, 2, 0))
                    ttnn.deallocate(a_sub)
                    a_2d_sub = ttnn.reshape(a_sub_perm, (row_c * c_h, m_c))

                    b_sub = ttnn.slice(b, [m_start, 0, 0], [m_end, n_pad, c_h])
                    b_2d_sub = ttnn.reshape(b_sub, (m_c, n_pad * c_h))

                    part_fp32 = ttnn.matmul(
                        a_2d_sub,
                        b_2d_sub,
                        compute_kernel_config=self.fp32_compute_config,
                        dtype=ttnn.float32,
                    )
                    ttnn.deallocate(a_sub_perm)
                    if a_2d_sub is not a_sub_perm:
                        ttnn.deallocate(a_2d_sub)
                    ttnn.deallocate(b_sub)
                    if b_2d_sub is not b_sub:
                        ttnn.deallocate(b_2d_sub)

                    if outer_2d_acc is None:
                        outer_2d_acc = part_fp32
                    else:
                        new_acc = ttnn.add(outer_2d_acc, part_fp32)
                        ttnn.deallocate(outer_2d_acc)
                        ttnn.deallocate(part_fp32)
                        outer_2d_acc = new_acc

                assert outer_2d_acc is not None
                if self.dtype != ttnn.float32:
                    outer_2d = ttnn.typecast(outer_2d_acc, self.dtype)
                    ttnn.deallocate(outer_2d_acc)
                else:
                    outer_2d = outer_2d_acc

            outer_4d = ttnn.reshape(outer_2d, (row_c, c_h, n_pad, c_h))
            outer_4d_perm = ttnn.permute(outer_4d, (0, 2, 1, 3))
            ttnn.deallocate(outer_2d)
            if outer_4d is not outer_2d:
                ttnn.deallocate(outer_4d)
            outer_3d = ttnn.reshape(outer_4d_perm, (row_c, n_pad, c_h * c_h))

            out_chunk = minimal_matmul_linear(
                outer_3d,
                self.w_out,
                None if m_sharded else self.b_out,
                device=self.device,
                compute_kernel_config=self.compute_config,
            )
            ttnn.deallocate(outer_4d_perm)
            if outer_3d is not outer_4d_perm:
                ttnn.deallocate(outer_3d)
            row_chunks.append(out_chunk)

        if b_2d_full is not None and b_2d_full is not b:
            ttnn.deallocate(b_2d_full)
        ttnn.deallocate(a)
        ttnn.deallocate(b)

        outer_full = row_chunks[0] if len(row_chunks) == 1 else ttnn.concat(row_chunks, dim=0)
        if len(row_chunks) > 1:
            for chunk in row_chunks:
                ttnn.deallocate(chunk)

        if m_sharded:
            # Reduce partial sums across chips and scatter dim 0 -> [shard_rows, n_pad, c_z].
            # Use non-persistent buffers because outer_full [N_pad, N_pad, 448] is 1.47 GB at N=1218
            # and OPM runs only 4x per cycle; avoiding persistent RS buffers saves ~3.7 GB DRAM.
            outer_shard, owns_shard = ccl.reduce_scatter_dim0(outer_full, use_persistent=False)
            ttnn.deallocate(outer_full)
            if self.b_out is not None:
                with_bias = ttnn.add(outer_shard, self.b_out)
                if owns_shard:
                    ttnn.deallocate(outer_shard)
                outer_shard = with_bias
                owns_shard = True
            total_msa = float(n_msa_valid) if n_msa_valid is not None else float(n_msa_local * ccl.num_devices)
            inv_norm_scalar = 1.0 / (total_msa + self.eps)
            out = ttnn.multiply(outer_shard, inv_norm_scalar)
            if owns_shard:
                ttnn.deallocate(outer_shard)
            return out

        # Replicated m fallback: scale and scatter to [shard_rows, n_pad, c_z]
        inv_norm_scalar = 1.0 / (float(n_msa_local) + self.eps)
        normed = ttnn.multiply(outer_full, inv_norm_scalar)
        ttnn.deallocate(outer_full)
        out = ccl.scatter_from_replicated(normed, n_pad)
        ttnn.deallocate(normed)
        return out

    def forward(
        self,
        m: ttnn.Tensor,
        mask: Optional[ttnn.Tensor] = None,
        *,
        ccl=None,
        n_pad_override: Optional[int] = None,
        n_msa_valid: Optional[int] = None,
        msa_valid_mask: Optional[ttnn.Tensor] = None,
        m_sharded: bool = False,
    ) -> ttnn.Tensor:
        """Compute OuterProductMean for ``m: [N_msa, N, c_m]`` or ``[B, N_msa, N, c_m]``."""
        rank = len(m.shape)
        if rank == 3:
            return self._forward_3d(
                m,
                mask=mask,
                ccl=ccl,
                n_pad_override=n_pad_override,
                n_msa_valid=n_msa_valid,
                msa_valid_mask=msa_valid_mask,
                m_sharded=m_sharded,
            )
        if rank == 4:
            batch_size = int(m.shape[0])
            n_msa, n_res, c_m = int(m.shape[1]), int(m.shape[2]), int(m.shape[3])
            outs: list[ttnn.Tensor] = []
            for b_idx in range(batch_size):
                m_b = ttnn.slice(m, [b_idx, 0, 0, 0], [b_idx + 1, n_msa, n_res, c_m])
                m_b_3d = ttnn.reshape(m_b, (n_msa, n_res, c_m))
                mask_b_2d = None
                if mask is not None:
                    mask_b = ttnn.slice(mask, [b_idx, 0, 0], [b_idx + 1, n_msa, n_res])
                    mask_b_2d = ttnn.reshape(mask_b, (n_msa, n_res))
                out_b = self._forward_3d(m_b_3d, mask=mask_b_2d)
                ttnn.deallocate(m_b)
                if m_b_3d is not m_b:
                    ttnn.deallocate(m_b_3d)
                if mask_b_2d is not None:
                    ttnn.deallocate(mask_b_2d)
                outs.append(ttnn.unsqueeze(out_b, 0))
            if len(outs) == 1:
                return outs[0]
            out = ttnn.concat(outs, dim=0)
            for t in outs:
                ttnn.deallocate(t)
            return out
        raise ValueError(f"Expected 3D or 4D input m, got shape {tuple(m.shape)}")

    def __call__(
        self,
        m: ttnn.Tensor,
        mask: Optional[ttnn.Tensor] = None,
        *,
        ccl=None,
        n_pad_override: Optional[int] = None,
        n_msa_valid: Optional[int] = None,
        msa_valid_mask: Optional[ttnn.Tensor] = None,
        m_sharded: bool = False,
    ) -> ttnn.Tensor:
        return self.forward(
            m,
            mask=mask,
            ccl=ccl,
            n_pad_override=n_pad_override,
            n_msa_valid=n_msa_valid,
            msa_valid_mask=msa_valid_mask,
            m_sharded=m_sharded,
        )


class MSAPairWeightedAveragingOp:
    """Chunked TTNN implementation of upstream Mol-1 ``MSAPairWeightedAveraging``.

    Matches ``mol.model.modules.pairformer.MSAPairWeightedAveraging`` (Algorithm 10 in AF3):
      1. ``b = linear_no_bias_z(layernorm_z(z))`` (``[N_i, N_j, H]``)
      2. ``w = softmax(b, dim=-2)`` over ``j`` (implemented as ``permute -> [H, N_i, N_j]``
         + explicit ``-inf`` key-padding mask for non-32-aligned ``N`` + ``softmax(dim=-1)``)
      3. Chunked over ``N_msa`` in blocks of ``msa_chunk_size``:
         - ``m_norm = layernorm_m(m_chunk)``
         - ``v = linear_no_bias_mv(m_norm)``
         - ``g = sigmoid(linear_no_bias_mg(m_norm))`` (fused sigmoid in ``minimal_matmul``)
         - ``wv = einsum("ijh,mjhc->mihc", w, v)`` via batched ``[H, N_pad, N_pad] @ [H, N_pad, M_c*c]``
         - ``out_chunk = linear_no_bias_out(g * wv)``

    The ``[M_c, N_pad, H, c] <-> [H, N_pad, M_c * c]`` head-reordering runs in
    ``ROW_MAJOR_LAYOUT`` (zero-copy reshapes + row-preserving permute) to avoid the
    16x tile-padding memory blowup that ``[M_c, N_pad, 8, 8]`` would incur in TILE layout.
    """

    def __init__(
        self,
        c_m: int = 192,
        c: int = 8,
        c_z: int = 448,
        n_heads: int = 8,
        device=None,
        *,
        dtype: ttnn.DataType = ttnn.bfloat16,
        msa_chunk_size: int = 128,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
        layernorm_m: Optional[MolLayerNorm] = None,
        layernorm_z: Optional[MolLayerNorm] = None,
        w_mv: Optional[ttnn.Tensor] = None,
        w_mg: Optional[ttnn.Tensor] = None,
        w_z: Optional[ttnn.Tensor] = None,
        w_out: Optional[ttnn.Tensor] = None,
    ) -> None:
        if msa_chunk_size <= 0:
            raise ValueError(f"msa_chunk_size must be positive, got {msa_chunk_size}")
        self.c_m = int(c_m)
        self.c = int(c)
        self.c_z = int(c_z)
        self.n_heads = int(n_heads)
        self.device = device
        self.dtype = dtype
        # Alignment of chunk_msa so chunk_msa * c is always a multiple of TILE_SIZE (32).
        self.msa_pad_align = max(1, TILE_SIZE // math.gcd(TILE_SIZE, self.c))
        self.msa_chunk_size = round_up_tile(int(msa_chunk_size), align=self.msa_pad_align)

        mm_fid = op_precision.math_fidelity if op_precision is not None else None
        mm_fp32d = op_precision.mm_fp32_dest_acc if op_precision is not None else True
        self.compute_config = get_compute_kernel_config(
            device, dtype, high_precision=high_precision, math_fidelity=mm_fid, fp32_dest_acc_en=mm_fp32d
        )
        self.softmax_compute_config = get_softmax_compute_config(device)
        self._sigmoid_activation = ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)

        self.layernorm_m = (
            layernorm_m if layernorm_m is not None else MolLayerNorm(self.c_m, device, dtype=dtype)
        )
        self.layernorm_z = (
            layernorm_z if layernorm_z is not None else MolLayerNorm(self.c_z, device, dtype=dtype)
        )
        self.w_mv = w_mv
        self.w_mg = w_mg
        self.w_z = w_z
        self.w_out = w_out

    @classmethod
    def from_torch_module(
        cls,
        torch_msapwa: torch.nn.Module,
        device,
        dtype: ttnn.DataType = ttnn.bfloat16,
        *,
        msa_chunk_size: int = 128,
    ) -> "MSAPairWeightedAveragingOp":
        """Build ``MSAPairWeightedAveragingOp`` from an upstream ``MSAPairWeightedAveraging`` module."""
        ln_m = MolLayerNorm.from_torch_module(torch_msapwa.layernorm_m, device, dtype=dtype)
        ln_z = MolLayerNorm.from_torch_module(torch_msapwa.layernorm_z, device, dtype=dtype)
        w_mv = _linear_weight_to_ttnn(torch_msapwa.linear_no_bias_mv.weight, device, dtype)
        w_mg = _linear_weight_to_ttnn(torch_msapwa.linear_no_bias_mg.weight, device, dtype)
        w_z = _linear_weight_to_ttnn(torch_msapwa.linear_no_bias_z.weight, device, dtype)
        w_out = _linear_weight_to_ttnn(torch_msapwa.linear_no_bias_out.weight, device, dtype)
        return cls(
            c_m=int(torch_msapwa.c_m),
            c=int(torch_msapwa.c),
            c_z=int(torch_msapwa.c_z),
            n_heads=int(torch_msapwa.n_heads),
            device=device,
            dtype=dtype,
            msa_chunk_size=msa_chunk_size,
            layernorm_m=ln_m,
            layernorm_z=ln_z,
            w_mv=w_mv,
            w_mg=w_mg,
            w_z=w_z,
            w_out=w_out,
        )

    def _compute_pair_weights(self, z: ttnn.Tensor, n_res: int, n_pad: int) -> ttnn.Tensor:
        """Compute ``w_hij [H, N_pad, N_pad]`` with ``softmax`` over ``j`` (dim -1) and ``0`` on padded ``j >= N``."""
        z_norm = self.layernorm_z(z)
        b = minimal_matmul_linear(
            z_norm,
            self.w_z,
            device=self.device,
            compute_kernel_config=self.compute_config,
        )
        ttnn.deallocate(z_norm)

        # Upstream softmax is dim=-2 (j axis) on [N_i, N_j, H].
        # Permuting to [H, N_i, N_j] places j on the fast last axis (dim=-1).
        b_hij = ttnn.permute(b, (2, 0, 1))
        ttnn.deallocate(b)

        if n_pad > n_res:
            pad_n = n_pad - n_res
            b_hij_pad = ttnn.pad(b_hij, [(0, 0), (0, pad_n), (0, pad_n)], value=0.0)
            safe_deallocate(b_hij, b_hij_pad)
            key_mask = make_key_padding_bias_mask(
                n_res,
                n_pad,
                self.device,
                dtype=self.dtype,
                shape=(1, 1, n_pad),
            )
            b_hij = ttnn.add(b_hij_pad, key_mask)
            ttnn.deallocate(b_hij_pad)
            ttnn.deallocate(key_mask)

        w_hij = ttnn.softmax(
            b_hij,
            dim=-1,
            compute_kernel_config=self.softmax_compute_config,
            numeric_stable=True,
            fast_and_approximate_mode=False,
        )
        ttnn.deallocate(b_hij)
        return w_hij

    def _compute_pair_weights_sharded(
        self,
        z_shard: ttnn.Tensor,
        n_res: int,
        n_pad: int,
        ccl,
    ) -> ttnn.Tensor:
        """Compute ``w_hij [H, n_pad, n_pad]`` from row-sharded ``z_shard [n_pad/P, n_pad, c_z]``."""
        z_norm = self.layernorm_z(z_shard)
        b_local = minimal_matmul_linear(
            z_norm,
            self.w_z,
            device=self.device,
            compute_kernel_config=self.compute_config,
        )
        ttnn.deallocate(z_norm)

        # Tiny all-gather of [n_pad/P, n_pad, H=8] -> [n_pad, n_pad, 8]
        b_full, owns_b = ccl.all_gather_dim0(b_local, col_major=False)
        ttnn.deallocate(b_local)

        b_hij = ttnn.permute(b_full, (2, 0, 1))
        if owns_b:
            ttnn.deallocate(b_full)

        if n_pad > n_res:
            key_mask = make_key_padding_bias_mask(
                n_res,
                n_pad,
                self.device,
                dtype=self.dtype,
                shape=(1, 1, n_pad),
            )
            b_hij_masked = ttnn.add(b_hij, key_mask)
            ttnn.deallocate(b_hij)
            ttnn.deallocate(key_mask)
            b_hij = b_hij_masked

        w_hij = ttnn.softmax(
            b_hij,
            dim=-1,
            compute_kernel_config=self.softmax_compute_config,
            numeric_stable=True,
            fast_and_approximate_mode=False,
        )
        ttnn.deallocate(b_hij)
        return w_hij

    def _forward_3d(self, m: ttnn.Tensor, z: ttnn.Tensor, *, ccl=None) -> ttnn.Tensor:
        n_msa, n_res, c_m = int(m.shape[0]), int(m.shape[1]), int(m.shape[2])
        if c_m != self.c_m:
            raise ValueError(f"Expected m last dim c_m={self.c_m}, got {c_m}")
        h = self.n_heads
        c = self.c
        hc = h * c

        if ccl is not None:
            shard_rows = int(z.shape[0])
            n_pad = int(z.shape[1])
            if shard_rows * ccl.num_devices != n_pad or int(z.shape[2]) != self.c_z:
                raise ValueError(
                    f"Expected row-sharded z [N_pad/{ccl.num_devices}, N_pad, {self.c_z}], got {tuple(z.shape)}"
                )
            w_hij = self._compute_pair_weights_sharded(z, n_res, n_pad, ccl)
        else:
            if int(z.shape[0]) != n_res or int(z.shape[1]) != n_res or int(z.shape[2]) != self.c_z:
                raise ValueError(f"Expected z shape ({n_res}, {n_res}, {self.c_z}), got {tuple(z.shape)}")
            n_pad = round_up_tile(n_res)
            w_hij = self._compute_pair_weights(z, n_res, n_pad)

        out_chunks: list[ttnn.Tensor] = []
        single_chunk = n_msa <= self.msa_chunk_size
        for m_start in range(0, n_msa, self.msa_chunk_size):
            m_end = min(m_start + self.msa_chunk_size, n_msa)
            m_len = m_end - m_start
            m_len_pad = round_up_tile(m_len, align=self.msa_pad_align)

            if single_chunk:
                m_chunk = m
            else:
                m_chunk = ttnn.slice(m, [m_start, 0, 0], [m_end, n_res, c_m])

            m_norm = self.layernorm_m(m_chunk)
            if not single_chunk:
                ttnn.deallocate(m_chunk)

            v_chunk = minimal_matmul_linear(
                m_norm,
                self.w_mv,
                device=self.device,
                compute_kernel_config=self.compute_config,
            )
            g_chunk_raw = minimal_matmul_linear(
                m_norm,
                self.w_mg,
                device=self.device,
                compute_kernel_config=self.compute_config,
            )
            ttnn.deallocate(m_norm)

            # Pad v_chunk -> [m_len_pad, n_pad, H*c] so m_len_pad*c and n_pad are tile-aligned.
            pad_m = m_len_pad - m_len
            pad_n = n_pad - n_res
            if pad_m > 0 or pad_n > 0:
                v_pad = ttnn.pad(v_chunk, [(0, pad_m), (0, pad_n), (0, 0)], value=0.0)
                safe_deallocate(v_chunk, v_pad)
                v_chunk = v_pad

            # Reorder [m_len_pad, n_pad, H*c] -> [H, n_pad, m_len_pad*c] via ROW_MAJOR
            # to avoid 16x TILE padding overhead on the [H=8, c=8] inner dims.
            v_rm = ttnn.to_layout(v_chunk, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(v_chunk)
            v_rm_4d = ttnn.reshape(v_rm, (m_len_pad, n_pad, h, c))
            v_rm_perm = ttnn.permute(v_rm_4d, (2, 1, 0, 3))
            ttnn.deallocate(v_rm)
            if v_rm_4d is not v_rm:
                ttnn.deallocate(v_rm_4d)
            v_rm_3d = ttnn.reshape(v_rm_perm, (h, n_pad, m_len_pad * c))
            v_hnmc = ttnn.to_layout(v_rm_3d, ttnn.TILE_LAYOUT)
            ttnn.deallocate(v_rm_perm)
            if v_rm_3d is not v_rm_perm:
                ttnn.deallocate(v_rm_3d)

            # Batched matmul: [H, n_pad, n_pad] @ [H, n_pad, m_len_pad*c] -> [H, n_pad, m_len_pad*c]
            wv_hnmc = ttnn.matmul(
                w_hij,
                v_hnmc,
                compute_kernel_config=self.compute_config,
                dtype=self.dtype,
            )
            ttnn.deallocate(v_hnmc)

            # Reorder back: [H, n_pad, m_len_pad*c] -> [m_len_pad, n_pad, H*c]
            wv_rm = ttnn.to_layout(wv_hnmc, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(wv_hnmc)
            wv_rm_4d = ttnn.reshape(wv_rm, (h, n_pad, m_len_pad, c))
            wv_rm_perm = ttnn.permute(wv_rm_4d, (2, 1, 0, 3))
            ttnn.deallocate(wv_rm)
            if wv_rm_4d is not wv_rm:
                ttnn.deallocate(wv_rm_4d)
            wv_rm_3d = ttnn.reshape(wv_rm_perm, (m_len_pad, n_pad, hc))
            wv_chunk = ttnn.to_layout(wv_rm_3d, ttnn.TILE_LAYOUT)
            ttnn.deallocate(wv_rm_perm)
            if wv_rm_3d is not wv_rm_perm:
                ttnn.deallocate(wv_rm_3d)

            if pad_m > 0 or pad_n > 0:
                wv_trimmed = ttnn.slice(wv_chunk, [0, 0, 0], [m_len, n_res, hc])
                ttnn.deallocate(wv_chunk)
                wv_chunk = wv_trimmed

            o_chunk = multiply_sigmoid_gate(wv_chunk, g_chunk_raw, dtype=self.dtype)
            ttnn.deallocate(g_chunk_raw)
            ttnn.deallocate(wv_chunk)

            out_chunk = minimal_matmul_linear(
                o_chunk,
                self.w_out,
                device=self.device,
                compute_kernel_config=self.compute_config,
            )
            ttnn.deallocate(o_chunk)
            out_chunks.append(out_chunk)

        ttnn.deallocate(w_hij)

        if len(out_chunks) == 1:
            return out_chunks[0]
        out = ttnn.concat(out_chunks, dim=0)
        for chunk in out_chunks:
            ttnn.deallocate(chunk)
        return out

    def forward(self, m: ttnn.Tensor, z: ttnn.Tensor, *, ccl=None) -> ttnn.Tensor:
        """Compute MSAPairWeightedAveraging for ``m: [N_msa, N, c_m], z: [N, N, c_z]`` (or sharded/4D)."""
        rank = len(m.shape)
        if rank == 3:
            return self._forward_3d(m, z, ccl=ccl)
        if rank == 4:
            batch_size = int(m.shape[0])
            n_msa, n_res, c_m = int(m.shape[1]), int(m.shape[2]), int(m.shape[3])
            outs: list[ttnn.Tensor] = []
            for b_idx in range(batch_size):
                m_b = ttnn.slice(m, [b_idx, 0, 0, 0], [b_idx + 1, n_msa, n_res, c_m])
                m_b_3d = ttnn.reshape(m_b, (n_msa, n_res, c_m))
                z_b = ttnn.slice(z, [b_idx, 0, 0, 0], [b_idx + 1, n_res, n_res, self.c_z])
                z_b_3d = ttnn.reshape(z_b, (n_res, n_res, self.c_z))
                out_b = self._forward_3d(m_b_3d, z_b_3d)
                ttnn.deallocate(m_b)
                if m_b_3d is not m_b:
                    ttnn.deallocate(m_b_3d)
                ttnn.deallocate(z_b)
                if z_b_3d is not z_b:
                    ttnn.deallocate(z_b_3d)
                outs.append(ttnn.unsqueeze(out_b, 0))
            if len(outs) == 1:
                return outs[0]
            out = ttnn.concat(outs, dim=0)
            for t in outs:
                ttnn.deallocate(t)
            return out
        raise ValueError(f"Expected 3D or 4D input m, got shape {tuple(m.shape)}")

    def __call__(self, m: ttnn.Tensor, z: ttnn.Tensor, *, ccl=None) -> ttnn.Tensor:
        return self.forward(m, z, ccl=ccl)
