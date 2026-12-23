# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Atom-level TTNN operators for Mol-1 (trunking, pair gather, scatter mean, local attention).

Implements TTNN equivalents of upstream ``molence/Mol-1`` atom primitives:
- ``rearrange_qk_to_dense_trunk`` (static uint32 gather index replacing ``torch.unfold``)
- ``gather_pair_embedding_in_dense_trunk`` / ``broadcast_token_to_local_atom_pair``
- ``aggregate_atom_to_token(..., reduce="mean")`` (``scatter_mean``)
- ``_local_attention`` (32x128 local windowed attention in BF16 SDPA and FP32 composite)
"""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import torch

import ttnn

from models.experimental.mol1.ops.common import (
    TILE_SIZE,
    Mol1OpPrecision,
    get_compute_kernel_config,
    get_sdpa_compute_kernel_config,
    get_softmax_compute_config,
    round_up_tile,
)

# ---------------------------------------------------------------------------
# Generic BF16 + lossless FP32 row-gather primitive via ttnn.embedding
# ---------------------------------------------------------------------------


def _embedding_bf16_2d(
    indices_ttnn: ttnn.Tensor,
    table_bf16_rm: ttnn.Tensor,
    *,
    orig_width: int,
    valid_rows: Optional[int],
    output_layout: ttnn.Layout,
) -> ttnn.Tensor:
    """Gather rows from a 2D BFLOAT16 ROW_MAJOR table ``[V, D_pad]`` using 1D/2D uint32 indices.

    Ensures the table width is a multiple of ``TILE_SIZE`` (32 BF16 = 64B, DRAM-aligned on
    Blackhole and eligible for the fused-tilized embedding fast path when ``L % 32 == 0``),
    and slices back to ``[valid_rows, orig_width]`` when needed.
    """
    padded_width = int(table_bf16_rm.shape[-1])
    needs_width_slice = padded_width != orig_width
    idx_rank = len(indices_ttnn.shape)
    total_rows = int(indices_ttnn.shape[-1])
    needs_row_slice = valid_rows is not None and valid_rows < total_rows

    if not needs_width_slice and not needs_row_slice:
        return ttnn.embedding(indices_ttnn, table_bf16_rm, layout=output_layout)

    # Gather in ROW_MAJOR so arbitrary non-32-aligned row/width slicing is exact and cheap.
    gathered_rm = ttnn.embedding(indices_ttnn, table_bf16_rm, layout=ttnn.ROW_MAJOR_LAYOUT)
    out_rows = valid_rows if needs_row_slice else total_rows
    if idx_rank == 1:
        sliced = ttnn.slice(gathered_rm, [0, 0], [out_rows, orig_width])
    else:
        batch = int(indices_ttnn.shape[0])
        sliced = ttnn.slice(gathered_rm, [0, 0, 0], [batch, out_rows, orig_width])
    gathered_rm.deallocate(True)

    if output_layout == ttnn.TILE_LAYOUT:
        out_tile = ttnn.to_layout(sliced, ttnn.TILE_LAYOUT)
        sliced.deallocate(True)
        return out_tile
    return sliced


def _prepare_bf16_rm_table(table_bf16: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
    """Convert a 2D BFLOAT16 table ``[V, D]`` to ROW_MAJOR with width padded to a multiple of 32.

    Returns ``(table_rm_aligned, owns_tensor)`` so callers can safely deallocate temporaries.
    """
    owns = False
    t = table_bf16
    if t.layout != ttnn.ROW_MAJOR_LAYOUT:
        t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
        owns = True
    width = int(t.shape[-1])
    aligned_width = round_up_tile(width, TILE_SIZE)
    if aligned_width != width:
        t_padded = ttnn.pad(t, [(0, 0), (0, aligned_width - width)], 0.0)
        if owns:
            t.deallocate(True)
        t = t_padded
        owns = True
    return t, owns


def gather_rows_ttnn(
    indices_1d: ttnn.Tensor,
    table_2d: ttnn.Tensor,
    *,
    output_layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    valid_rows: Optional[int] = None,
) -> ttnn.Tensor:
    """Gather rows ``table_2d[indices_1d]`` on device for BOTH BFLOAT16 and FLOAT32 tables.

    ``ttnn.embedding`` natively supports only ``BFLOAT16`` weights. For ``FLOAT32`` tables we
    apply an exact 3-part BF16 residual decomposition (``x = hi + mid + lo``, covering all 24
    bits of IEEE-754 float32 significand to <= 1 ULP), gather each BF16 slice with
    ``ttnn.embedding``, and sum the upcast FP32 slices. This works for arbitrarily large table
    heights ``V`` (e.g. ``N_token * N_token``) and arbitrary widths ``D`` (e.g. 2, 16, 50, 384)
    without L1 row-size limits or index broadcasting overhead.

    Args:
        indices_1d: ``[L]`` (or ``[B, L]``) ``ttnn.uint32`` ``ROW_MAJOR_LAYOUT`` index tensor.
        table_2d: ``[V, D]`` ``ttnn.bfloat16`` or ``ttnn.float32`` table tensor on device.
        output_layout: Desired layout of the returned tensor (``TILE_LAYOUT`` or ``ROW_MAJOR_LAYOUT``).
        valid_rows: Optional logical row count ``<= L`` to slice after gathering (useful when
            indices are padded to a multiple of 32 for the fused-tilized embedding kernel).

    Returns:
        Gathered tensor of shape ``[valid_rows or L, D]`` (or ``[B, valid_rows or L, D]``)
        with the same dtype as ``table_2d``.
    """
    assert len(table_2d.shape) == 2, f"table_2d must be 2D [V, D], got {table_2d.shape}"
    orig_width = int(table_2d.shape[-1])

    if table_2d.dtype == ttnn.bfloat16:
        table_rm, owns = _prepare_bf16_rm_table(table_2d)
        try:
            return _embedding_bf16_2d(
                indices_1d,
                table_rm,
                orig_width=orig_width,
                valid_rows=valid_rows,
                output_layout=output_layout,
            )
        finally:
            if owns:
                table_rm.deallocate(True)

    if table_2d.dtype != ttnn.float32:
        raise ValueError(f"gather_rows_ttnn supports bfloat16 and float32, got {table_2d.dtype}")

    # Lossless FP32 gather via 3-part BF16 residual decomposition:
    #   hi  = bf16(x)                   (top 8 significand bits)
    #   mid = bf16(x - fp32(hi))        (middle 8 significand bits)
    #   lo  = bf16(x - fp32(hi) - fp32(mid)) (bottom 8 significand bits)
    # Total reconstruction error <= 1 ULP of FP32 across the full normal range.
    owns_tile = False
    table_tile = table_2d
    if table_tile.layout != ttnn.TILE_LAYOUT:
        table_tile = ttnn.to_layout(table_tile, ttnn.TILE_LAYOUT)
        owns_tile = True

    hi_bf16 = ttnn.typecast(table_tile, ttnn.bfloat16)
    hi_fp32 = ttnn.typecast(hi_bf16, ttnn.float32)
    r1 = ttnn.sub(table_tile, hi_fp32)
    hi_fp32.deallocate(True)
    if owns_tile:
        table_tile.deallocate(True)

    mid_bf16 = ttnn.typecast(r1, ttnn.bfloat16)
    mid_fp32 = ttnn.typecast(mid_bf16, ttnn.float32)
    r2 = ttnn.sub(r1, mid_fp32)
    r1.deallocate(True)
    mid_fp32.deallocate(True)

    lo_bf16 = ttnn.typecast(r2, ttnn.bfloat16)
    r2.deallocate(True)

    # Gather all three parts at aligned width in TILE_LAYOUT so we slice/unpad at most once.
    aligned_width = round_up_tile(orig_width, TILE_SIZE)
    total_rows = int(indices_1d.shape[-1])
    needs_width_slice = aligned_width != orig_width
    needs_row_slice = valid_rows is not None and valid_rows < total_rows

    gathered_fp32_parts = []
    for part_bf16 in (hi_bf16, mid_bf16, lo_bf16):
        part_rm, owns_rm = _prepare_bf16_rm_table(part_bf16)
        part_bf16.deallocate(True)
        g_bf16 = ttnn.embedding(indices_1d, part_rm, layout=ttnn.TILE_LAYOUT)
        if owns_rm:
            part_rm.deallocate(True)
        g_fp32 = ttnn.typecast(g_bf16, ttnn.float32)
        g_bf16.deallocate(True)
        gathered_fp32_parts.append(g_fp32)

    sum_hm = ttnn.add(gathered_fp32_parts[0], gathered_fp32_parts[1])
    gathered_fp32_parts[0].deallocate(True)
    gathered_fp32_parts[1].deallocate(True)
    out_tile = ttnn.add(sum_hm, gathered_fp32_parts[2])
    sum_hm.deallocate(True)
    gathered_fp32_parts[2].deallocate(True)

    if not needs_width_slice and not needs_row_slice:
        if output_layout == ttnn.ROW_MAJOR_LAYOUT:
            out_rm = ttnn.to_layout(out_tile, ttnn.ROW_MAJOR_LAYOUT)
            out_tile.deallocate(True)
            return out_rm
        return out_tile

    # Slice in ROW_MAJOR to handle arbitrary non-32-aligned valid_rows / orig_width cleanly.
    out_rm = ttnn.to_layout(out_tile, ttnn.ROW_MAJOR_LAYOUT)
    out_tile.deallocate(True)
    out_rows = valid_rows if needs_row_slice else total_rows
    if len(indices_1d.shape) == 1:
        sliced_rm = ttnn.slice(out_rm, [0, 0], [out_rows, orig_width])
    else:
        batch = int(indices_1d.shape[0])
        sliced_rm = ttnn.slice(out_rm, [0, 0, 0], [batch, out_rows, orig_width])
    out_rm.deallocate(True)

    if output_layout == ttnn.TILE_LAYOUT:
        final_tile = ttnn.to_layout(sliced_rm, ttnn.TILE_LAYOUT)
        sliced_rm.deallocate(True)
        return final_tile
    return sliced_rm


# ---------------------------------------------------------------------------
# 1. K/V dense-trunk index precomputation & rearrange_qk_to_dense_trunk_ttnn
# ---------------------------------------------------------------------------


def build_k_trunk_indices(
    n_atom: int,
    n_queries: int = 32,
    n_keys: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Precompute static K/V trunk gather indices and local validity mask.

    Matches upstream ``mol.model.modules.primitives.rearrange_qk_to_dense_trunk`` exactly:
      - ``n_trunks = ceil(n_atom / n_queries)``
      - ``q_pad_length = n_trunks * n_queries - n_atom``
      - ``pad_left = (n_keys - n_queries) // 2``
      - ``pad_right = int((n_trunks - 0.5) * n_queries + n_keys / 2 - n_atom + 0.5)``
      - For trunk ``t`` and key offset ``j in [0, n_keys)``, source index is
        ``src = t * n_queries + j - pad_left``. Out-of-bounds entries map to sentinel index
        ``n_atom`` (a single appended zero row on K/V).

    Returns:
        ``(k_trunk_idx, mask_trunked, padding_info)`` where:
        - ``k_trunk_idx``: ``torch.int32`` tensor of shape ``[n_trunks * n_keys]`` with values
          in ``[0, n_atom]`` (ready for ``ttnn.from_torch(..., dtype=ttnn.uint32, layout=ROW_MAJOR)``).
        - ``mask_trunked``: ``torch.bool`` tensor of shape ``[n_trunks, n_queries, n_keys]``
          matching upstream ``padding_info["mask_trunked"]``.
        - ``padding_info``: metadata dictionary including ``k_valid_mask`` (``[n_trunks, n_keys]``).
    """
    assert n_atom > 0, f"n_atom must be positive, got {n_atom}"
    assert n_keys >= n_queries, f"n_keys ({n_keys}) must be >= n_queries ({n_queries})"
    assert (n_queries & 0x01) == 0, f"n_queries must be even, got {n_queries}"
    assert (n_keys & 0x01) == 0, f"n_keys must be even, got {n_keys}"

    n_trunks = int(math.ceil(n_atom / n_queries))
    q_pad_length = n_trunks * n_queries - n_atom
    pad_left = (n_keys - n_queries) // 2
    pad_right = int((n_trunks - 0.5) * n_queries + n_keys / 2 - n_atom + 0.5)

    # Source key index for each (trunk t, key offset j)
    t_offsets = torch.arange(n_trunks, dtype=torch.int64).unsqueeze(1) * n_queries  # [n_trunks, 1]
    j_offsets = torch.arange(n_keys, dtype=torch.int64).unsqueeze(0) - pad_left  # [1, n_keys]
    k_src = t_offsets + j_offsets  # [n_trunks, n_keys]
    k_valid = (k_src >= 0) & (k_src < n_atom)  # [n_trunks, n_keys]

    # Map out-of-bounds keys to sentinel row index n_atom (zero row appended to K/V)
    k_trunk_idx = torch.where(k_valid, k_src, torch.full_like(k_src, n_atom)).reshape(-1).to(torch.int32)

    # Query validity for each (trunk t, query offset i)
    q_idx = t_offsets + torch.arange(n_queries, dtype=torch.int64).unsqueeze(0)  # [n_trunks, n_queries]
    q_valid = q_idx < n_atom  # [n_trunks, n_queries]

    # Exact upstream mask_trunked: [n_trunks, n_queries, n_keys]
    mask_trunked = q_valid.unsqueeze(-1) & k_valid.unsqueeze(-2)

    padding_info: dict[str, Any] = {
        "n_atom": n_atom,
        "n_trunks": n_trunks,
        "n_queries": n_queries,
        "n_keys": n_keys,
        "q_pad": q_pad_length,
        "k_pad_left": pad_left,
        "k_pad_right": pad_right,
        "mask_trunked": mask_trunked,
        "k_valid_mask": k_valid,
    }
    return k_trunk_idx, mask_trunked, padding_info


def build_local_mask_bias(
    n_atom: int,
    n_queries: int = 32,
    n_keys: int = 128,
    *,
    device,
    dtype: ttnn.DataType = ttnn.float32,
    neg_inf: float = -1e9,
) -> ttnn.Tensor:
    """Build NaN-safe additive local attention key-mask ``[n_trunks, 1, n_queries, n_keys]``.

    Masks ONLY out-of-bounds key positions (``k_src < 0`` or ``k_src >= n_atom``) with
    ``neg_inf`` while leaving valid key positions at ``0.0`` even on padded query rows
    (``q >= n_atom``). Every trunk has at least one valid key, guaranteeing finite softmax
    denominators on all rows (zero NaNs) while matching upstream identically on all valid
    query rows ``0..n_atom-1``.
    """
    _, _, info = build_k_trunk_indices(n_atom, n_queries=n_queries, n_keys=n_keys)
    k_valid = info["k_valid_mask"]  # [n_trunks, n_keys]
    n_trunks = info["n_trunks"]
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    bias = torch.zeros((n_trunks, 1, n_queries, n_keys), dtype=torch_dtype)
    invalid_keys = (~k_valid).unsqueeze(1).unsqueeze(2).expand(n_trunks, 1, n_queries, n_keys)
    bias = bias.masked_fill(invalid_keys, neg_inf)
    return ttnn.from_torch(
        bias,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _trunk_single_k_ttnn(
    k: ttnn.Tensor,
    k_trunk_idx_ttnn: ttnn.Tensor,
    *,
    n_atom: int,
    n_trunks: int,
    n_keys: int,
    trunk_first_lead: bool = False,
) -> ttnn.Tensor:
    """Gather K (or V) into dense trunks ``[*lead_dims, n_trunks, n_keys, D]``.

    When ``trunk_first_lead=True`` (for 3D/4D attention tensors ``[*batch, H, n_atom, D]``),
    returns ``[batch * n_trunks, H, n_keys, D]`` directly without an extra transpose.
    """
    orig_shape = tuple(int(s) for s in k.shape)
    assert len(orig_shape) >= 2 and orig_shape[-2] == n_atom, (
        f"Expected k shape [..., {n_atom}, D], got {orig_shape}"
    )
    lead_dims = orig_shape[:-2]
    d = orig_shape[-1]
    lead_prod = math.prod(lead_dims) if lead_dims else 1
    orig_layout = k.layout

    if lead_prod == 1:
        # Fast path: [n_atom, D] (or [1, ..., n_atom, D])
        k_2d = ttnn.reshape(k, (n_atom, d)) if len(orig_shape) > 2 else k
        # Append 1 zero row for out-of-bounds sentinel index n_atom.
        # Pad in ROW_MAJOR so adding 1 row works for arbitrary n_atom and D.
        owns_rm = False
        k_2d_rm = k_2d
        if k_2d_rm.layout != ttnn.ROW_MAJOR_LAYOUT:
            k_2d_rm = ttnn.to_layout(k_2d_rm, ttnn.ROW_MAJOR_LAYOUT)
            owns_rm = True
        k_with_zero = ttnn.pad(k_2d_rm, [(0, 1), (0, 0)], 0.0)
        if owns_rm:
            k_2d_rm.deallocate(True)

        target_gather_layout = (
            ttnn.TILE_LAYOUT if (orig_layout == ttnn.TILE_LAYOUT and d % TILE_SIZE == 0) else ttnn.ROW_MAJOR_LAYOUT
        )
        gathered = gather_rows_ttnn(k_trunk_idx_ttnn, k_with_zero, output_layout=target_gather_layout)
        k_with_zero.deallocate(True)

        if trunk_first_lead:
            # lead_dims is (H,) or (B, H) with lead_prod == 1 -> [n_trunks, 1, n_keys, d]
            out = ttnn.reshape(gathered, (n_trunks, 1, n_keys, d))
        else:
            out = ttnn.reshape(gathered, (*lead_dims, n_trunks, n_keys, d))
        if out.layout != orig_layout:
            out_conv = ttnn.to_layout(out, orig_layout)
            out.deallocate(True)
            out = out_conv
        return out

    # Multi-batch / multi-head path: fold lead_dims onto columns -> ONE single gather!
    # [*lead_dims, n_atom, D] -> RM [lead_prod, n_atom, D] -> permute [n_atom, lead_prod, D]
    # -> [n_atom, lead_prod * D] -> pad +1 zero row -> gather -> [n_trunks, n_keys, lead_prod, D]
    k_rm = ttnn.to_layout(k, ttnn.ROW_MAJOR_LAYOUT) if k.layout != ttnn.ROW_MAJOR_LAYOUT else k
    owns_k_rm = k.layout != ttnn.ROW_MAJOR_LAYOUT
    k_3d = ttnn.reshape(k_rm, (lead_prod, n_atom, d))
    k_perm = ttnn.permute(k_3d, (1, 0, 2))
    if owns_k_rm:
        k_rm.deallocate(True)
    k_2d_rm = ttnn.reshape(k_perm, (n_atom, lead_prod * d))
    k_with_zero = ttnn.pad(k_2d_rm, [(0, 1), (0, 0)], 0.0)
    k_perm.deallocate(True)

    gathered_rm = gather_rows_ttnn(k_trunk_idx_ttnn, k_with_zero, output_layout=ttnn.ROW_MAJOR_LAYOUT)
    k_with_zero.deallocate(True)

    if trunk_first_lead:
        # lead_dims = (*batch_dims, H); we want [batch * n_trunks, H, n_keys, d]
        h = lead_dims[-1]
        b = lead_prod // h
        if b == 1:
            g4 = ttnn.reshape(gathered_rm, (n_trunks, n_keys, h, d))
            out_rm = ttnn.permute(g4, (0, 2, 1, 3))  # [n_trunks, H, n_keys, d]
            gathered_rm.deallocate(True)
        else:
            g5 = ttnn.reshape(gathered_rm, (n_trunks, n_keys, b, h, d))
            p5 = ttnn.permute(g5, (2, 0, 3, 1, 4))  # [B, n_trunks, H, n_keys, d]
            gathered_rm.deallocate(True)
            out_rm = ttnn.reshape(p5, (b * n_trunks, h, n_keys, d))
    else:
        g4 = ttnn.reshape(gathered_rm, (n_trunks, n_keys, lead_prod, d))
        p4 = ttnn.permute(g4, (2, 0, 1, 3))  # [lead_prod, n_trunks, n_keys, d]
        gathered_rm.deallocate(True)
        out_rm = ttnn.reshape(p4, (*lead_dims, n_trunks, n_keys, d))

    if orig_layout == ttnn.TILE_LAYOUT:
        out_tile = ttnn.to_layout(out_rm, ttnn.TILE_LAYOUT)
        out_rm.deallocate(True)
        return out_tile
    return out_rm


def rearrange_qk_to_dense_trunk_ttnn(
    q: ttnn.Tensor,
    k: Union[ttnn.Tensor, list[ttnn.Tensor]],
    *,
    n_atom: int,
    n_queries: int = 32,
    n_keys: int = 128,
    k_trunk_idx_ttnn: Optional[ttnn.Tensor] = None,
    device=None,
) -> tuple[ttnn.Tensor, Union[ttnn.Tensor, list[ttnn.Tensor]], dict[str, Any]]:
    """Rearrange Q and K (or ``[K, V]``) into dense local-attention trunks on TTNN.

    Replaces PyTorch ``torch.unfold`` with a precomputed static ``uint32`` gather index.
    Supports ``[N_atom, D]``, ``[B, N_atom, D]``, ``[H, N_atom, D]``, ``[B, H, N_atom, D]``
    in both ``ttnn.bfloat16`` and ``ttnn.float32``.

    Returns:
        ``(q_trunked, k_trunked, padding_info)`` where:
        - ``q_trunked`` has shape ``[*lead_dims, n_trunks, n_queries, D]``
        - ``k_trunked`` has shape ``[*lead_dims, n_trunks, n_keys, D]`` (or a list matching ``k``)
        - ``padding_info`` is the dict from :func:`build_k_trunk_indices`.
    """
    if device is None:
        device = q.device()

    k_trunk_idx_cpu, _, padding_info = build_k_trunk_indices(n_atom, n_queries=n_queries, n_keys=n_keys)
    n_trunks = padding_info["n_trunks"]
    q_pad_length = padding_info["q_pad"]

    owns_idx = False
    if k_trunk_idx_ttnn is None:
        k_trunk_idx_ttnn = ttnn.from_torch(
            k_trunk_idx_cpu,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
        owns_idx = True

    try:
        # ---- Q trunking: pad atom dim by (0, q_pad_length) with 0.0, then reshape ----
        q_shape = tuple(int(s) for s in q.shape)
        assert len(q_shape) >= 2 and q_shape[-2] == n_atom, (
            f"Expected q shape [..., {n_atom}, D], got {q_shape}"
        )
        q_lead = q_shape[:-2]
        q_d = q_shape[-1]
        q_orig_layout = q.layout

        if q_pad_length > 0:
            q_pad_spec = [(0, 0)] * (len(q_shape) - 2) + [(0, q_pad_length), (0, 0)]
            q_padded = ttnn.pad(q, q_pad_spec, 0.0)
        else:
            q_padded = q

        if q_padded.layout == ttnn.TILE_LAYOUT and (n_queries % TILE_SIZE != 0 or q_d % TILE_SIZE != 0):
            q_rm = ttnn.to_layout(q_padded, ttnn.ROW_MAJOR_LAYOUT)
            if q_pad_length > 0:
                q_padded.deallocate(True)
            q_reshaped = ttnn.reshape(q_rm, (*q_lead, n_trunks, n_queries, q_d))
            q_trunked = ttnn.to_layout(q_reshaped, q_orig_layout)
            q_rm.deallocate(True)
        else:
            q_trunked = ttnn.reshape(q_padded, (*q_lead, n_trunks, n_queries, q_d))

        # ---- K (or [K, V]) trunking via static gather ----
        if isinstance(k, list):
            k_trunked: Union[ttnn.Tensor, list[ttnn.Tensor]] = [
                _trunk_single_k_ttnn(
                    ki, k_trunk_idx_ttnn, n_atom=n_atom, n_trunks=n_trunks, n_keys=n_keys
                )
                for ki in k
            ]
        else:
            k_trunked = _trunk_single_k_ttnn(
                k, k_trunk_idx_ttnn, n_atom=n_atom, n_trunks=n_trunks, n_keys=n_keys
            )

        return q_trunked, k_trunked, padding_info
    finally:
        if owns_idx:
            k_trunk_idx_ttnn.deallocate(True)


# ---------------------------------------------------------------------------
# 2. Token-pair -> local atom-pair gather (2D flattened index)
# ---------------------------------------------------------------------------


def build_pair_gather_indices(
    atom_to_token_idx: torch.Tensor,
    n_token: int,
    n_queries: int = 32,
    n_keys: int = 128,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Precompute flat 1D gather indices ``idx_q * n_token + idx_k`` for token->atom-pair gather.

    Matches upstream ``broadcast_token_to_local_atom_pair`` (``primitives.py:964-1002``), which
    pads ``atom_to_token_idx`` with ``0`` on out-of-bounds query/key positions before computing
    ``z_token[..., idx_q, idx_k, :]``.

    Args:
        atom_to_token_idx: 1D integer tensor ``[N_atom]`` with token indices in ``[0, n_token - 1]``.
        n_token: Total number of tokens ``N_token``.
        n_queries: Local query window size (default 32).
        n_keys: Local key window size (default 128).

    Returns:
        ``(flat_pair_idx, padding_info)`` where ``flat_pair_idx`` is ``torch.int32`` of shape
        ``[n_trunks * n_queries * n_keys]`` with values in ``[0, n_token * n_token - 1]``.
    """
    idx_1d = atom_to_token_idx.detach().cpu().to(torch.int64).reshape(-1)
    n_atom = int(idx_1d.numel())
    assert n_atom > 0 and n_token > 0
    assert int(idx_1d.min().item()) >= 0 and int(idx_1d.max().item()) < n_token, (
        f"atom_to_token_idx values out of [0, {n_token})"
    )

    k_trunk_idx, _, padding_info = build_k_trunk_indices(n_atom, n_queries=n_queries, n_keys=n_keys)
    n_trunks = padding_info["n_trunks"]
    q_pad_length = padding_info["q_pad"]

    # Query token indices: pad tail with 0 (exact match to upstream pad_at_dim(..., value=0))
    if q_pad_length > 0:
        idx_q_flat = torch.cat([idx_1d, torch.zeros(q_pad_length, dtype=torch.int64)], dim=0)
    else:
        idx_q_flat = idx_1d
    idx_q = idx_q_flat.reshape(n_trunks, n_queries)  # [n_trunks, n_queries]

    # Key token indices: append sentinel 0 at index n_atom and gather with k_trunk_idx
    idx_with_zero = torch.cat([idx_1d, torch.zeros(1, dtype=torch.int64)], dim=0)
    idx_k = idx_with_zero[k_trunk_idx.to(torch.int64)].reshape(n_trunks, n_keys)  # [n_trunks, n_keys]

    # Flattened 2D pair index into z_token.reshape(n_token * n_token, d)
    flat_pair_idx = (idx_q.unsqueeze(-1) * n_token + idx_k.unsqueeze(-2)).reshape(-1).to(torch.int32)
    return flat_pair_idx, padding_info


def gather_pair_embedding_in_dense_trunk_ttnn(
    z_token: ttnn.Tensor,
    flat_pair_idx_ttnn: ttnn.Tensor,
    n_trunks: int,
    n_queries: int = 32,
    n_keys: int = 128,
) -> ttnn.Tensor:
    """Gather token pair embeddings ``z_token [..., N, N, d]`` into local atom-pair trunks.

    Flattens ``z_token`` to ``[N * N, d]`` (handling arbitrary ``d``, including ``d = 16`` not
    aligned to 32, in both ``ttnn.bfloat16`` and ``ttnn.float32``), gathers via
    :func:`gather_rows_ttnn`, and reshapes to ``[..., n_trunks, n_queries, n_keys, d]``.

    Args:
        z_token: Token pair tensor of shape ``[N, N, d]`` or ``[B, N, N, d]``.
        flat_pair_idx_ttnn: 1D ``ttnn.uint32`` ``ROW_MAJOR_LAYOUT`` index tensor of length
            ``n_trunks * n_queries * n_keys`` produced by :func:`build_pair_gather_indices`.
        n_trunks: Number of dense trunks.
        n_queries: Local query window size (default 32).
        n_keys: Local key window size (default 128).

    Returns:
        Gathered tensor of shape ``[..., n_trunks, n_queries, n_keys, d]`` matching
        ``z_token``'s dtype and layout.
    """
    z_shape = tuple(int(s) for s in z_token.shape)
    assert len(z_shape) >= 3, f"z_token must have rank >= 3 ([..., N, N, d]), got {z_shape}"
    lead_dims = z_shape[:-3]
    n_q_tok, n_k_tok, d = z_shape[-3], z_shape[-2], z_shape[-1]
    assert n_q_tok == n_k_tok, f"Expected square token pair dims, got {n_q_tok} x {n_k_tok}"
    n_pairs = n_q_tok * n_k_tok
    lead_prod = math.prod(lead_dims) if lead_dims else 1
    orig_layout = z_token.layout

    # Convert to ROW_MAJOR before flattening [N, N, d] -> [N*N, d] so non-32-aligned N and d
    # (e.g. N=245, d=16) flatten cleanly with zero tile-padding corruption.
    owns_rm = z_token.layout != ttnn.ROW_MAJOR_LAYOUT
    z_rm = ttnn.to_layout(z_token, ttnn.ROW_MAJOR_LAYOUT) if owns_rm else z_token

    if lead_prod == 1:
        z_flat = ttnn.reshape(z_rm, (n_pairs, d))
        gathered_rm = gather_rows_ttnn(
            flat_pair_idx_ttnn,
            z_flat,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        if owns_rm:
            z_rm.deallocate(True)
        out_rm = ttnn.reshape(gathered_rm, (*lead_dims, n_trunks, n_queries, n_keys, d))
    else:
        # Fold batch dims onto feature width: [B, N, N, d] -> [N*N, B*d]
        z_3d = ttnn.reshape(z_rm, (lead_prod, n_pairs, d))
        z_perm = ttnn.permute(z_3d, (1, 0, 2))
        if owns_rm:
            z_rm.deallocate(True)
        z_flat = ttnn.reshape(z_perm, (n_pairs, lead_prod * d))
        gathered_rm = gather_rows_ttnn(
            flat_pair_idx_ttnn,
            z_flat,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        z_perm.deallocate(True)
        g5 = ttnn.reshape(gathered_rm, (n_trunks, n_queries, n_keys, lead_prod, d))
        p5 = ttnn.permute(g5, (3, 0, 1, 2, 4))
        gathered_rm.deallocate(True)
        out_rm = ttnn.reshape(p5, (*lead_dims, n_trunks, n_queries, n_keys, d))

    if orig_layout == ttnn.TILE_LAYOUT:
        out_tile = ttnn.to_layout(out_rm, ttnn.TILE_LAYOUT)
        out_rm.deallocate(True)
        return out_tile
    return out_rm


# ---------------------------------------------------------------------------
# 3. Atom -> token scatter_mean aggregation
# ---------------------------------------------------------------------------


def prepare_scatter_mean_tensors(
    atom_to_token_idx: torch.Tensor,
    n_token: int,
    feat_dim: int,
    device,
    dtype: ttnn.DataType = ttnn.bfloat16,
    *,
    batch_dims: tuple[int, ...] = (),
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """Precompute device index and inverse-count tensors for :func:`aggregate_atom_to_token_ttnn`.

    Matches upstream ``mol.utils.scatter_utils.scatter_mean``:
      - ``count[t] = max(num_atoms_in_token[t], 1)``
      - ``inv_atom_count[t] = 1.0 / count[t]``

    Args:
        atom_to_token_idx: 1D ``[N_atom]`` (or ``[*batch_dims, N_atom]``) token index tensor.
        n_token: Total number of tokens.
        feat_dim: Feature dimension ``D`` of ``x_atom``.
        device: TTNN device.
        dtype: Data type for ``inv_atom_count_ttnn`` (``ttnn.bfloat16`` or ``ttnn.float32``).
        batch_dims: Optional leading batch dimensions (e.g. ``(B,)`` when ``x_atom`` is ``[B, N_atom, D]``).

    Returns:
        ``(atom_to_token_idx_ttnn, inv_atom_count_ttnn)`` where:
        - ``atom_to_token_idx_ttnn`` has shape ``[*batch_dims, N_atom, feat_dim]``, ``ttnn.uint32``,
          ``ttnn.ROW_MAJOR_LAYOUT`` (required by ``ttnn.scatter_add`` for FP32 and ``N_atom > 256``).
        - ``inv_atom_count_ttnn`` has shape ``[*batch_dims, n_token, 1]``, ``dtype``, ``ttnn.TILE_LAYOUT``.
    """
    idx_cpu = atom_to_token_idx.detach().cpu().to(torch.int64)
    if idx_cpu.dim() == 1:
        n_atom = int(idx_cpu.numel())
        counts = torch.zeros(n_token, dtype=torch.float32)
        counts.scatter_add_(0, idx_cpu, torch.ones(n_atom, dtype=torch.float32))
        counts = torch.clamp(counts, min=1.0)
        inv_counts = (1.0 / counts).reshape(*((1,) * len(batch_dims)), n_token, 1)
        if batch_dims:
            inv_counts = inv_counts.expand(*batch_dims, n_token, 1).contiguous()
        idx_exp = idx_cpu.reshape(*((1,) * len(batch_dims)), n_atom, 1).expand(
            *batch_dims, n_atom, feat_dim
        ).contiguous()
    else:
        assert tuple(idx_cpu.shape[:-1]) == batch_dims, (
            f"atom_to_token_idx batch dims {tuple(idx_cpu.shape[:-1])} != {batch_dims}"
        )
        n_atom = int(idx_cpu.shape[-1])
        counts = torch.zeros((*batch_dims, n_token), dtype=torch.float32)
        counts.scatter_add_(-1, idx_cpu, torch.ones_like(idx_cpu, dtype=torch.float32))
        counts = torch.clamp(counts, min=1.0)
        inv_counts = (1.0 / counts).unsqueeze(-1).contiguous()
        idx_exp = idx_cpu.unsqueeze(-1).expand(*batch_dims, n_atom, feat_dim).contiguous()

    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    atom_to_token_idx_ttnn = ttnn.from_torch(
        idx_exp.to(torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    inv_atom_count_ttnn = ttnn.from_torch(
        inv_counts.to(torch_dtype),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    return atom_to_token_idx_ttnn, inv_atom_count_ttnn


def aggregate_atom_to_token_ttnn(
    x_atom: ttnn.Tensor,
    atom_to_token_idx_ttnn: ttnn.Tensor,
    inv_atom_count_ttnn: ttnn.Tensor,
    n_token: int,
    *,
    device=None,
    zeros_rm: Optional[ttnn.Tensor] = None,
) -> ttnn.Tensor:
    """Aggregate per-atom embeddings to per-token embeddings via mean pooling (``scatter_mean``).

    Matches upstream ``mol.model.utils.aggregate_atom_to_token(..., reduce="mean")``.
    Supports both ``ttnn.bfloat16`` and ``ttnn.float32``, and shapes ``[N_atom, D]`` or
    ``[B, N_atom, D]`` (arbitrary leading batch dims).

    Note: ``ttnn.scatter_add`` requires ``ROW_MAJOR_LAYOUT`` for ``FLOAT32`` tensors and for
    ``uint32`` index tensors with scatter axis length > 256, so scatter accumulation always
    runs in ``ROW_MAJOR_LAYOUT`` followed by ``TILE_LAYOUT`` scaling by ``inv_atom_count_ttnn``.
    """
    if device is None:
        device = x_atom.device()

    x_shape = tuple(int(s) for s in x_atom.shape)
    assert len(x_shape) >= 2, f"x_atom must have rank >= 2 ([..., N_atom, D]), got {x_shape}"
    lead_dims = x_shape[:-2]
    n_atom, feat_dim = x_shape[-2], x_shape[-1]
    orig_layout = x_atom.layout

    # Ensure source and index are ROW_MAJOR_LAYOUT with matching shape.
    owns_x_rm = x_atom.layout != ttnn.ROW_MAJOR_LAYOUT
    x_rm = ttnn.to_layout(x_atom, ttnn.ROW_MAJOR_LAYOUT) if owns_x_rm else x_atom

    owns_idx_rm = False
    idx_rm = atom_to_token_idx_ttnn
    if idx_rm.layout != ttnn.ROW_MAJOR_LAYOUT:
        idx_rm = ttnn.to_layout(idx_rm, ttnn.ROW_MAJOR_LAYOUT)
        owns_idx_rm = True
    if tuple(int(s) for s in idx_rm.shape) != x_shape:
        # Allow passing a broadcastable [N_atom, D] or [1, N_atom, D] index tensor
        idx_cur_shape = tuple(int(s) for s in idx_rm.shape)
        if len(idx_cur_shape) < len(x_shape):
            padded_shape = (1,) * (len(x_shape) - len(idx_cur_shape)) + idx_cur_shape
            idx_reshaped = ttnn.reshape(idx_rm, padded_shape)
        else:
            idx_reshaped = idx_rm
        repeat_factors = [
            x_shape[i] // int(idx_reshaped.shape[i]) for i in range(len(x_shape))
        ]
        idx_rep = ttnn.repeat(idx_reshaped, repeat_factors)
        if owns_idx_rm:
            idx_rm.deallocate(True)
        idx_rm = idx_rep
        owns_idx_rm = True

    target_shape = (*lead_dims, n_token, feat_dim)
    if (
        zeros_rm is not None
        and tuple(int(s) for s in zeros_rm.shape) == target_shape
        and zeros_rm.dtype == x_atom.dtype
        and zeros_rm.layout == ttnn.ROW_MAJOR_LAYOUT
    ):
        # Pure device copy — zero host-to-device writes (safe inside TTNN trace capture).
        dst_rm = ttnn.clone(zeros_rm)
    else:
        dst_rm = ttnn.zeros(
            target_shape,
            dtype=x_atom.dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
    summed_rm = ttnn.scatter_add(dst_rm, -2, idx_rm, x_rm)
    dst_rm.deallocate(True)
    if owns_x_rm:
        x_rm.deallocate(True)
    if owns_idx_rm:
        idx_rm.deallocate(True)

    summed_tile = ttnn.to_layout(summed_rm, ttnn.TILE_LAYOUT)
    summed_rm.deallocate(True)

    out_tile = ttnn.mul(summed_tile, inv_atom_count_ttnn)
    summed_tile.deallocate(True)

    if orig_layout == ttnn.ROW_MAJOR_LAYOUT:
        out_rm = ttnn.to_layout(out_tile, ttnn.ROW_MAJOR_LAYOUT)
        out_tile.deallocate(True)
        return out_rm
    return out_tile


# ---------------------------------------------------------------------------
# 4. Local windowed attention (32x128) in BF16 SDPA and FP32 composite
# ---------------------------------------------------------------------------


def _format_bias_for_local_attn(
    trunked_attn_bias: Optional[ttnn.Tensor],
    local_mask_bias_ttnn: ttnn.Tensor,
    *,
    batch_prod: int,
    num_heads: int,
    n_trunks: int,
    n_queries: int,
    n_keys: int,
    bias_is_trunk_first: bool,
) -> tuple[ttnn.Tensor, bool]:
    """Format ``trunked_attn_bias + local_mask_bias_ttnn`` to ``[B*n_trunks, H_or_1, n_queries, n_keys]``.

    Returns ``(total_bias, owns_tensor)``.
    """
    mask_bias = local_mask_bias_ttnn
    owns_mask = False
    if batch_prod > 1 and int(mask_bias.shape[0]) == n_trunks:
        mask_bias = ttnn.repeat(mask_bias, [batch_prod, 1, 1, 1])
        owns_mask = True

    if trunked_attn_bias is None:
        return mask_bias, owns_mask

    b_shape = tuple(int(s) for s in trunked_attn_bias.shape)
    assert b_shape[-2:] == (n_queries, n_keys), (
        f"Expected trunked_attn_bias trailing dims ({n_queries}, {n_keys}), got {b_shape}"
    )

    owns_bias = False
    bias_4d = trunked_attn_bias
    if bias_is_trunk_first:
        # Caller supplied [..., n_trunks, H_or_1, n_queries, n_keys]
        if len(b_shape) == 3:
            bias_4d = ttnn.reshape(bias_4d, (n_trunks, 1, n_queries, n_keys))
        elif len(b_shape) > 4:
            h_b = b_shape[-3]
            bias_4d = ttnn.reshape(bias_4d, (-1, h_b, n_queries, n_keys))
    else:
        # Upstream Mol-1 layout: [..., H_or_1, n_trunks, n_queries, n_keys] or [n_trunks, n_queries, n_keys]
        if len(b_shape) == 3:
            assert b_shape[0] == n_trunks
            bias_4d = ttnn.reshape(bias_4d, (n_trunks, 1, n_queries, n_keys))
        elif len(b_shape) == 4:
            # [H_or_1, n_trunks, n_queries, n_keys] -> [n_trunks, H_or_1, n_queries, n_keys]
            assert b_shape[1] == n_trunks, (
                f"Expected [H, n_trunks={n_trunks}, {n_queries}, {n_keys}], got {b_shape}"
            )
            bias_4d = ttnn.permute(bias_4d, (1, 0, 2, 3))
            owns_bias = True
        else:
            # [*batch_dims, H_or_1, n_trunks, n_queries, n_keys] -> [B*n_trunks, H_or_1, n_queries, n_keys]
            h_b = b_shape[-4]
            assert b_shape[-3] == n_trunks, (
                f"Expected [..., H, n_trunks={n_trunks}, {n_queries}, {n_keys}], got {b_shape}"
            )
            b_lead = math.prod(b_shape[:-4])
            b5 = ttnn.reshape(bias_4d, (b_lead, h_b, n_trunks, n_queries, n_keys))
            p5 = ttnn.permute(b5, (0, 2, 1, 3, 4))  # [B_b, n_trunks, H_b, n_queries, n_keys]
            bias_4d = ttnn.reshape(p5, (b_lead * n_trunks, h_b, n_queries, n_keys))
            owns_bias = True

    if batch_prod > 1 and int(bias_4d.shape[0]) == n_trunks:
        bias_rep = ttnn.repeat(bias_4d, [batch_prod, 1, 1, 1])
        if owns_bias:
            bias_4d.deallocate(True)
        bias_4d = bias_rep
        owns_bias = True

    total_bias = ttnn.add(bias_4d, mask_bias, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if owns_bias:
        bias_4d.deallocate(True)
    if owns_mask:
        mask_bias.deallocate(True)
    return total_bias, True


def local_windowed_attention_ttnn(
    q: ttnn.Tensor,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    trunked_attn_bias: Optional[ttnn.Tensor] = None,
    *,
    n_atom: int,
    n_queries: int = 32,
    n_keys: int = 128,
    scale: Optional[float] = None,
    dtype: ttnn.DataType = ttnn.float32,
    k_trunk_idx_ttnn: Optional[ttnn.Tensor] = None,
    local_mask_bias_ttnn: Optional[ttnn.Tensor] = None,
    bias_is_trunk_first: bool = False,
    precomputed_total_bias: Optional[ttnn.Tensor] = None,
    op_precision: Optional[Mol1OpPrecision] = None,
) -> ttnn.Tensor:
    """Local 32x128 windowed attention matching upstream ``_local_attention`` (``primitives.py:559-656``).

    Supports:
      - **BF16** (``dtype == ttnn.bfloat16``): fused ``ttnn.transformer.scaled_dot_product_attention``
        with ``is_causal=False``, ``exp_approx_mode=False``, HiFi2 + ``fp32_dest_acc_en=True``.
      - **FP32** (``dtype == ttnn.float32``): batched FP32 composite
        (``matmul(Q, K^T) * scale + bias`` -> FP32 ``softmax`` -> ``matmul(P, V)`` with HiFi4).

    Args:
        q, k, v: ``[H, n_atom, D]`` or ``[B, H, n_atom, D]`` tensors on device (e.g. ``H=4, D=32``).
        trunked_attn_bias: Optional additive pair bias in upstream Mol-1 layout
            ``[..., H, n_trunks, n_queries, n_keys]`` (or ``[..., 1, n_trunks, n_queries, n_keys]``
            or ``[n_trunks, n_queries, n_keys]``). Set ``bias_is_trunk_first=True`` if already
            ordered as ``[..., n_trunks, H, n_queries, n_keys]``.
        n_atom: Unpadded atom sequence length.
        n_queries: Query trunk size (default 32).
        n_keys: Key/value window size (default 128).
        scale: Attention logit scale; defaults to ``1.0 / sqrt(D)``. Pass ``scale=1.0`` when
            ``q`` is already pre-scaled (as in upstream ``Attention._prep_qkv(..., apply_scale=True)``).
        dtype: Compute precision (``ttnn.bfloat16`` or ``ttnn.float32``).
        k_trunk_idx_ttnn: Optional precomputed 1D ``uint32`` gather index from :func:`build_k_trunk_indices`.
        local_mask_bias_ttnn: Optional precomputed ``[n_trunks, 1, n_queries, n_keys]`` key mask
            from :func:`build_local_mask_bias`.
        bias_is_trunk_first: Whether ``trunked_attn_bias`` has ``n_trunks`` before ``H``.

    Returns:
        Attention output of shape ``[H, n_atom, D]`` or ``[B, H, n_atom, D]`` matching ``q.shape``.
    """
    device = q.device()
    q_shape = tuple(int(s) for s in q.shape)
    assert len(q_shape) >= 3 and q_shape[-2] == n_atom, (
        f"Expected q shape [..., H, {n_atom}, D], got {q_shape}"
    )
    assert tuple(int(s) for s in k.shape) == q_shape and tuple(int(s) for s in v.shape) == q_shape, (
        f"q, k, v shapes must match: {q_shape} vs {k.shape} vs {v.shape}"
    )

    batch_dims = q_shape[:-3]
    batch_prod = math.prod(batch_dims) if batch_dims else 1
    num_heads = q_shape[-3]
    head_dim = q_shape[-1]
    scale_val = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    k_trunk_idx_cpu, _, padding_info = build_k_trunk_indices(n_atom, n_queries=n_queries, n_keys=n_keys)
    n_trunks = padding_info["n_trunks"]
    q_pad_length = padding_info["q_pad"]

    owns_idx = False
    if k_trunk_idx_ttnn is None:
        k_trunk_idx_ttnn = ttnn.from_torch(
            k_trunk_idx_cpu,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
        owns_idx = True

    owns_local_mask = False
    if precomputed_total_bias is None and local_mask_bias_ttnn is None:
        local_mask_bias_ttnn = build_local_mask_bias(
            n_atom,
            n_queries=n_queries,
            n_keys=n_keys,
            device=device,
            dtype=dtype,
            neg_inf=-1e9,
        )
        owns_local_mask = True

    try:
        # ---- Trunk Q to [B * n_trunks, H, n_queries, D] ----
        q_work = q if q.dtype == dtype else ttnn.typecast(q, dtype)
        owns_q_work = q.dtype != dtype
        if q_pad_length > 0:
            q_pad_spec = [(0, 0)] * (len(q_shape) - 2) + [(0, q_pad_length), (0, 0)]
            q_padded = ttnn.pad(q_work, q_pad_spec, 0.0)
            if owns_q_work:
                q_work.deallocate(True)
        else:
            q_padded = q_work

        if batch_prod == 1:
            q_t4 = ttnn.reshape(q_padded, (num_heads, n_trunks, n_queries, head_dim))
            q_sdpa = ttnn.permute(q_t4, (1, 0, 2, 3))  # [n_trunks, H, n_queries, D]
        else:
            q_t5 = ttnn.reshape(q_padded, (batch_prod, num_heads, n_trunks, n_queries, head_dim))
            q_p5 = ttnn.permute(q_t5, (0, 2, 1, 3, 4))  # [B, n_trunks, H, n_queries, D]
            q_sdpa = ttnn.reshape(q_p5, (batch_prod * n_trunks, num_heads, n_queries, head_dim))
        if q_pad_length > 0 or owns_q_work:
            q_padded.deallocate(True)

        # ---- Trunk K and V directly into [B * n_trunks, H, n_keys, D] ----
        k_work = k if k.dtype == dtype else ttnn.typecast(k, dtype)
        v_work = v if v.dtype == dtype else ttnn.typecast(v, dtype)
        k_sdpa = _trunk_single_k_ttnn(
            k_work,
            k_trunk_idx_ttnn,
            n_atom=n_atom,
            n_trunks=n_trunks,
            n_keys=n_keys,
            trunk_first_lead=True,
        )
        v_sdpa = _trunk_single_k_ttnn(
            v_work,
            k_trunk_idx_ttnn,
            n_atom=n_atom,
            n_trunks=n_trunks,
            n_keys=n_keys,
            trunk_first_lead=True,
        )
        if k.dtype != dtype:
            k_work.deallocate(True)
        if v.dtype != dtype:
            v_work.deallocate(True)

        # Ensure DRAM TILE layout for SDPA / matmul
        if q_sdpa.layout != ttnn.TILE_LAYOUT:
            q_tmp = ttnn.to_layout(q_sdpa, ttnn.TILE_LAYOUT)
            q_sdpa.deallocate(True)
            q_sdpa = q_tmp
        if k_sdpa.layout != ttnn.TILE_LAYOUT:
            k_tmp = ttnn.to_layout(k_sdpa, ttnn.TILE_LAYOUT)
            k_sdpa.deallocate(True)
            k_sdpa = k_tmp
        if v_sdpa.layout != ttnn.TILE_LAYOUT:
            v_tmp = ttnn.to_layout(v_sdpa, ttnn.TILE_LAYOUT)
            v_sdpa.deallocate(True)
            v_sdpa = v_tmp

        if precomputed_total_bias is not None:
            if batch_prod > 1 and int(precomputed_total_bias.shape[0]) == n_trunks:
                total_bias = ttnn.repeat(precomputed_total_bias, [batch_prod, 1, 1, 1])
                owns_total_bias = True
            else:
                total_bias = precomputed_total_bias
                owns_total_bias = False
        else:
            bias_work = trunked_attn_bias
            owns_bias_work = False
            if bias_work is not None and bias_work.dtype != dtype:
                bias_work = ttnn.typecast(bias_work, dtype)
                owns_bias_work = True

            total_bias, owns_total_bias = _format_bias_for_local_attn(
                bias_work,
                local_mask_bias_ttnn,
                batch_prod=batch_prod,
                num_heads=num_heads,
                n_trunks=n_trunks,
                n_queries=n_queries,
                n_keys=n_keys,
                bias_is_trunk_first=bias_is_trunk_first,
            )
            if owns_bias_work:
                bias_work.deallocate(True)

        # ---- Attention core: BF16 SDPA vs FP32 composite ----
        if dtype == ttnn.bfloat16:
            sdpa_exp_approx = bool(op_precision.sdpa_exp_approx) if op_precision is not None else False
            program_config = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
                q_chunk_size=n_queries,
                k_chunk_size=n_keys,
                exp_approx_mode=sdpa_exp_approx,
            )
            ckc = get_sdpa_compute_kernel_config(device, ttnn.bfloat16, op_precision=op_precision)
            attn_out = ttnn.transformer.scaled_dot_product_attention(
                q_sdpa,
                k_sdpa,
                v_sdpa,
                attn_mask=total_bias,
                is_causal=False,
                scale=scale_val,
                program_config=program_config,
                compute_kernel_config=ckc,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        elif dtype == ttnn.float32:
            ckc = get_compute_kernel_config(device, ttnn.float32)
            sm_ckc = get_softmax_compute_config(device)
            scores = ttnn.matmul(
                q_sdpa,
                k_sdpa,
                transpose_b=True,
                compute_kernel_config=ckc,
            )
            if scale_val != 1.0:
                scaled_scores = ttnn.mul(scores, scale_val)
                scores.deallocate(True)
                scores = scaled_scores
            biased_scores = ttnn.add(scores, total_bias)
            scores.deallocate(True)
            probs = ttnn.softmax(
                biased_scores,
                dim=-1,
                compute_kernel_config=sm_ckc,
                numeric_stable=True,
                fast_and_approximate_mode=False,
            )
            biased_scores.deallocate(True)
            attn_out = ttnn.matmul(
                probs,
                v_sdpa,
                compute_kernel_config=ckc,
            )
            probs.deallocate(True)
        else:
            raise ValueError(f"local_windowed_attention_ttnn supports bfloat16 and float32, got {dtype}")

        q_sdpa.deallocate(True)
        k_sdpa.deallocate(True)
        v_sdpa.deallocate(True)
        if owns_total_bias:
            total_bias.deallocate(True)

        # ---- Un-trunk [B * n_trunks, H, n_queries, D] -> [*batch_dims, H, n_atom, D] ----
        if batch_prod == 1:
            out_perm = ttnn.permute(attn_out, (1, 0, 2, 3))  # [H, n_trunks, n_queries, D]
            attn_out.deallocate(True)
            out_flat = ttnn.reshape(out_perm, (*batch_dims, num_heads, n_trunks * n_queries, head_dim))
        else:
            out_5d = ttnn.reshape(attn_out, (batch_prod, n_trunks, num_heads, n_queries, head_dim))
            out_perm = ttnn.permute(out_5d, (0, 2, 1, 3, 4))  # [B, H, n_trunks, n_queries, D]
            attn_out.deallocate(True)
            out_flat = ttnn.reshape(out_perm, (*batch_dims, num_heads, n_trunks * n_queries, head_dim))

        if q_pad_length > 0:
            starts = [0] * len(q_shape)
            ends = list(q_shape)  # ends[-2] == n_atom
            out_sliced = ttnn.slice(out_flat, starts, ends)
            out_flat.deallocate(True)
            return out_sliced
        return out_flat
    finally:
        if owns_idx:
            k_trunk_idx_ttnn.deallocate(True)
        if owns_local_mask:
            local_mask_bias_ttnn.deallocate(True)
