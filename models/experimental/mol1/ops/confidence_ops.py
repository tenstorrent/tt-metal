# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ConfidenceHead TTNN operators for Mol-1.

Implements TTNN equivalents of upstream ``molence/Mol-1`` confidence primitives:
- ``fp32_cdist_ttnn``: exact FP32 pairwise Euclidean distance (``torch.cdist(x, x)``)
- ``distance_bin_one_hot_ttnn``: exact FP32 39-bin distance one-hot encoding (``mol.model.utils.one_hot``)
- ``build_slot_bucket_plan`` + ``indexed_slot_linear_ttnn``: zero-extra-FLOP slot-bucketed
  per-atom-slot linear projection (``torch.einsum("...nc,ncb->...nb", a, W[atom_to_tokatom_idx])``)
"""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import torch

import ttnn

from models.experimental.mol1.ops.atom_ops import gather_rows_ttnn
from models.experimental.mol1.ops.common import (
    TILE_SIZE,
    get_compute_kernel_config,
    minimal_matmul_linear,
    round_up_tile,
)

# ---------------------------------------------------------------------------
# 1. Exact FP32 pairwise Euclidean distance (cdist)
# ---------------------------------------------------------------------------


def _slice_xyz_axes(
    coords_rm: ttnn.Tensor,
    *,
    as_row_vec: bool,
) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
    """Slice a ROW_MAJOR ``[..., N, 3]`` tensor into three TILE_LAYOUT coordinate tensors.

    Returns ``(x, y, z)`` each of shape ``[..., N, 1]`` when ``as_row_vec=False`` or
    ``[..., 1, N]`` when ``as_row_vec=True``.
    """
    shape = tuple(int(s) for s in coords_rm.shape)
    assert len(shape) >= 2 and shape[-1] == 3, f"Expected coords shape [..., N, 3], got {shape}"
    lead_dims = shape[:-2]
    n = shape[-2]
    axes = []
    for c in range(3):
        starts = [0] * len(shape)
        ends = list(shape)
        starts[-1] = c
        ends[-1] = c + 1
        axis_rm = ttnn.slice(coords_rm, starts, ends)  # [..., N, 1]
        if as_row_vec:
            axis_rm_view = ttnn.reshape(axis_rm, (*lead_dims, 1, n))
            axis_tile = ttnn.to_layout(axis_rm_view, ttnn.TILE_LAYOUT)
        else:
            axis_tile = ttnn.to_layout(axis_rm, ttnn.TILE_LAYOUT)
        axis_rm.deallocate(True)
        axes.append(axis_tile)
    return axes[0], axes[1], axes[2]


def fp32_cdist_ttnn(
    coords_a: ttnn.Tensor,
    coords_b: Optional[ttnn.Tensor] = None,
) -> ttnn.Tensor:
    """Compute exact FP32 pairwise Euclidean distances matching ``torch.cdist(coords_a, coords_b)``.

    Uses explicit per-axis differences:
        ``dist = sqrt((ax - bx)^2 + (ay - by)^2 + (az - bz)^2)``
    Operating on the 3 scalar axes separately avoids width-3 TILE padding pollution (zero
    garbage in padded columns 3..31), avoids ``||a||^2 + ||b||^2 - 2 a.b`` cancellation error
    (diagonal is strictly ``0.0``), and reduces TILE memory/bandwidth by >10x compared to a
    materialized ``[N, M, 3]`` tiled intermediate.

    Args:
        coords_a: Coordinate tensor of shape ``[..., N, 3]`` on device.
        coords_b: Optional second coordinate tensor ``[..., M, 3]``; defaults to ``coords_a``.

    Returns:
        FP32 ``TILE_LAYOUT`` distance matrix of shape ``[..., N, M]``.
    """
    owns_a_fp32 = coords_a.dtype != ttnn.float32
    a_fp32 = ttnn.typecast(coords_a, ttnn.float32) if owns_a_fp32 else coords_a
    owns_a_rm = a_fp32.layout != ttnn.ROW_MAJOR_LAYOUT
    a_rm = ttnn.to_layout(a_fp32, ttnn.ROW_MAJOR_LAYOUT) if owns_a_rm else a_fp32
    if owns_a_fp32 and owns_a_rm:
        a_fp32.deallocate(True)

    ax, ay, az = _slice_xyz_axes(a_rm, as_row_vec=False)  # each [..., N, 1] TILE FP32

    if coords_b is None:
        bx, by, bz = _slice_xyz_axes(a_rm, as_row_vec=True)  # each [..., 1, N] TILE FP32
        if owns_a_rm or owns_a_fp32:
            a_rm.deallocate(True)
    else:
        if owns_a_rm or owns_a_fp32:
            a_rm.deallocate(True)
        owns_b_fp32 = coords_b.dtype != ttnn.float32
        b_fp32 = ttnn.typecast(coords_b, ttnn.float32) if owns_b_fp32 else coords_b
        owns_b_rm = b_fp32.layout != ttnn.ROW_MAJOR_LAYOUT
        b_rm = ttnn.to_layout(b_fp32, ttnn.ROW_MAJOR_LAYOUT) if owns_b_rm else b_fp32
        if owns_b_fp32 and owns_b_rm:
            b_fp32.deallocate(True)
        bx, by, bz = _slice_xyz_axes(b_rm, as_row_vec=True)  # each [..., 1, M] TILE FP32
        if owns_b_rm or owns_b_fp32:
            b_rm.deallocate(True)

    # Explicit squared differences per axis (ROW_B_COL_A broadcast in binary_ng -> [..., N, M])
    dx = ttnn.sub(ax, bx)
    ax.deallocate(True)
    bx.deallocate(True)
    dist_sq = ttnn.mul(dx, dx)
    dx.deallocate(True)

    dy = ttnn.sub(ay, by)
    ay.deallocate(True)
    by.deallocate(True)
    dy_sq = ttnn.mul(dy, dy)
    dy.deallocate(True)
    dist_sq_xy = ttnn.add(dist_sq, dy_sq)
    dist_sq.deallocate(True)
    dy_sq.deallocate(True)

    dz = ttnn.sub(az, bz)
    az.deallocate(True)
    bz.deallocate(True)
    dz_sq = ttnn.mul(dz, dz)
    dz.deallocate(True)
    dist_sq_xyz = ttnn.add(dist_sq_xy, dz_sq)
    dist_sq_xy.deallocate(True)
    dz_sq.deallocate(True)

    dist = ttnn.sqrt(dist_sq_xyz, fast_and_approximate_mode=False)
    dist_sq_xyz.deallocate(True)
    return dist


# ---------------------------------------------------------------------------
# 2. 39-bin FP32 distance one-hot encoding
# ---------------------------------------------------------------------------


def build_distance_bins(
    start: float = 3.25,
    end: float = 52.0,
    step: float = 1.25,
    upper_inf: float = 1e6,
    *,
    device=None,
) -> tuple[Union[torch.Tensor, ttnn.Tensor], Union[torch.Tensor, ttnn.Tensor]]:
    """Build Mol-1 ConfidenceHead distance bin boundaries (default: 39 bins from 3.25 to 52.0).

    Matches upstream ``mol.model.modules.confidence.ConfidenceHead.__init__`` lines 91-96.
    When ``device`` is provided, returns ``[1, num_bins]`` FP32 ``TILE_LAYOUT`` TTNN tensors.
    """
    lower_bins = torch.arange(start, end, step, dtype=torch.float32)
    upper_bins = torch.cat([lower_bins[1:], lower_bins.new_tensor([upper_inf])], dim=-1)
    if device is None:
        return lower_bins, upper_bins
    lower_ttnn = ttnn.from_torch(
        lower_bins.reshape(1, -1),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    upper_ttnn = ttnn.from_torch(
        upper_bins.reshape(1, -1),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    return lower_ttnn, upper_ttnn


def _ensure_bin_row_tile(bins: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
    """Ensure bin boundary tensor has rank >= 2 (``[1, num_bins]``) in FP32 TILE_LAYOUT."""
    owns = False
    t = bins
    if t.dtype != ttnn.float32:
        t = ttnn.typecast(t, ttnn.float32)
        owns = True
    if len(t.shape) == 1:
        num_bins = int(t.shape[0])
        t_rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT) if t.layout != ttnn.ROW_MAJOR_LAYOUT else t
        t_2d = ttnn.reshape(t_rm, (1, num_bins))
        t_tile = ttnn.to_layout(t_2d, ttnn.TILE_LAYOUT)
        if t.layout != ttnn.ROW_MAJOR_LAYOUT:
            t_rm.deallocate(True)
        if owns:
            t.deallocate(True)
        return t_tile, True
    if t.layout != ttnn.TILE_LAYOUT:
        t_tile = ttnn.to_layout(t, ttnn.TILE_LAYOUT)
        if owns:
            t.deallocate(True)
        return t_tile, True
    return t, owns


def distance_bin_one_hot_ttnn(
    dist: ttnn.Tensor,
    lower_bins_ttnn: ttnn.Tensor,
    upper_bins_ttnn: ttnn.Tensor,
    *,
    dist_unsqueezed: Optional[ttnn.Tensor] = None,
) -> ttnn.Tensor:
    """Compute exact FP32 distance bin one-hot encoding matching ``mol.model.utils.one_hot``.

    Computes ``(dist[..., None] > lower_bins) * (dist[..., None] < upper_bins)`` in FP32.
    """
    owns_dist_u = False
    if dist_unsqueezed is not None:
        dist_u = dist_unsqueezed
    else:
        dist_shape = tuple(int(s) for s in dist.shape)
        owns_fp32 = dist.dtype != ttnn.float32
        d_fp32 = ttnn.typecast(dist, ttnn.float32) if owns_fp32 else dist

        # Unsqueeze trailing singleton dim safely via ROW_MAJOR -> TILE so arbitrary non-32-aligned
        # N, M reshape cleanly with zero tile-padding ambiguity.
        owns_rm = d_fp32.layout != ttnn.ROW_MAJOR_LAYOUT
        d_rm = ttnn.to_layout(d_fp32, ttnn.ROW_MAJOR_LAYOUT) if owns_rm else d_fp32
        if owns_fp32 and owns_rm:
            d_fp32.deallocate(True)
        d_rm_u = ttnn.reshape(d_rm, (*dist_shape, 1))
        dist_u = ttnn.to_layout(d_rm_u, ttnn.TILE_LAYOUT)
        if owns_rm or owns_fp32:
            d_rm.deallocate(True)
        owns_dist_u = True

    lower_b, owns_lower = _ensure_bin_row_tile(lower_bins_ttnn)
    upper_b, owns_upper = _ensure_bin_row_tile(upper_bins_ttnn)

    try:
        gt_mask = ttnn.gt(dist_u, lower_b, dtype=ttnn.float32)
        lt_mask = ttnn.lt(dist_u, upper_b, dtype=ttnn.float32)
        if owns_dist_u:
            dist_u.deallocate(True)
        one_hot = ttnn.mul(gt_mask, lt_mask)
        gt_mask.deallocate(True)
        lt_mask.deallocate(True)
        return one_hot
    finally:
        if owns_lower:
            lower_b.deallocate(True)
        if owns_upper:
            upper_b.deallocate(True)


# ---------------------------------------------------------------------------
# 3. Zero-extra-FLOP slot-bucketed per-atom-slot linear projection
# ---------------------------------------------------------------------------


def build_slot_bucket_plan(
    atom_to_tokatom_idx: torch.Tensor,
    max_atoms_per_token: int = 24,
    device=None,
    *,
    atom_to_token_idx: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """Precompute static permutation plan grouping atoms by intra-token slot ``0..max_atoms_per_token-1``.

    Enables exact evaluation of ``torch.einsum("...nc,ncb->...nb", a, W[atom_to_tokatom_idx])``
    at exact reference FLOPs (``N_atom * C * out_dim``, zero 24x waste):
      1. Gather atoms into slot-contiguous order via ``perm_idx``
      2. Slice each non-empty slot bucket ``[offset:offset+count_k]`` and multiply by ``W_k``
      3. Concatenate slot outputs and unpermute via ``inv_perm_idx``

    Args:
        atom_to_tokatom_idx: 1D integer tensor ``[N_atom]`` with values in ``[0, max_atoms_per_token)``.
        max_atoms_per_token: Maximum number of atom slots per token (default 24).
        device: Optional TTNN device; if provided, pre-uploads ``perm_idx_ttnn`` and
            ``inv_perm_idx_ttnn`` (padded to a multiple of 32 for fused-tilized embedding).

    Returns:
        Plan dictionary with keys ``n_atom``, ``max_atoms_per_token``, ``perm_idx``,
        ``inv_perm_idx``, ``slot_counts``, ``slot_ranges`` (list of ``(slot_id, offset, count)``
        for non-empty slots), ``perm_idx_ttnn``, ``inv_perm_idx_ttnn``.
    """
    idx = atom_to_tokatom_idx.detach().cpu().to(torch.int64).reshape(-1)
    n_atom = int(idx.numel())
    assert n_atom > 0, f"atom_to_tokatom_idx must be non-empty, got {n_atom}"
    assert int(idx.min().item()) >= 0 and int(idx.max().item()) < max_atoms_per_token, (
        f"atom_to_tokatom_idx values must lie in [0, {max_atoms_per_token})"
    )

    order_parts: list[torch.Tensor] = []
    slot_counts: list[int] = []
    slot_ranges: list[tuple[int, int, int]] = []
    offset = 0
    for k in range(max_atoms_per_token):
        positions = torch.nonzero(idx == k, as_tuple=False).reshape(-1)
        count = int(positions.numel())
        slot_counts.append(count)
        if count > 0:
            order_parts.append(positions)
            slot_ranges.append((k, offset, count))
            offset += count

    assert offset == n_atom
    perm_idx = torch.cat(order_parts, dim=0).to(torch.int32)
    inv_perm_idx = torch.empty(n_atom, dtype=torch.int32)
    inv_perm_idx[perm_idx.to(torch.int64)] = torch.arange(n_atom, dtype=torch.int32)

    perm_idx_ttnn = None
    inv_perm_idx_ttnn = None
    token_perm_idx_ttnn = None
    token_perm_idx = None
    if atom_to_token_idx is not None:
        a2t_cpu = atom_to_token_idx.detach().cpu().to(torch.int64).reshape(-1)
        assert int(a2t_cpu.numel()) == n_atom
        token_perm_idx = a2t_cpu[perm_idx.to(torch.int64)].to(torch.int32)
    if device is not None:
        n_pad = round_up_tile(n_atom, TILE_SIZE)
        if n_pad > n_atom:
            pad_zeros = torch.zeros(n_pad - n_atom, dtype=torch.int32)
            perm_upload = torch.cat([perm_idx, pad_zeros], dim=0)
            inv_perm_upload = torch.cat([inv_perm_idx, pad_zeros], dim=0)
            tok_perm_upload = (
                torch.cat([token_perm_idx, pad_zeros], dim=0) if token_perm_idx is not None else None
            )
        else:
            perm_upload = perm_idx
            inv_perm_upload = inv_perm_idx
            tok_perm_upload = token_perm_idx
        perm_idx_ttnn = ttnn.from_torch(
            perm_upload,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
        inv_perm_idx_ttnn = ttnn.from_torch(
            inv_perm_upload,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
        if tok_perm_upload is not None:
            token_perm_idx_ttnn = ttnn.from_torch(
                tok_perm_upload,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
            )

    return {
        "n_atom": n_atom,
        "max_atoms_per_token": max_atoms_per_token,
        "perm_idx": perm_idx,
        "inv_perm_idx": inv_perm_idx,
        "token_perm_idx": token_perm_idx,
        "slot_counts": slot_counts,
        "slot_ranges": slot_ranges,
        "perm_idx_ttnn": perm_idx_ttnn,
        "inv_perm_idx_ttnn": inv_perm_idx_ttnn,
        "token_perm_idx_ttnn": token_perm_idx_ttnn,
    }


def prepare_slot_weights(
    weight_3d: torch.Tensor,
    device,
    dtype: ttnn.DataType = ttnn.float32,
) -> list[ttnn.Tensor]:
    """Upload a 3D slot weight tensor ``[max_atoms_per_token, c_in, c_out]`` as per-slot TILE matrices."""
    assert weight_3d.ndim == 3, f"Expected 3D weight [S, C_in, C_out], got {tuple(weight_3d.shape)}"
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    return [
        ttnn.from_torch(
            weight_3d[k].contiguous().to(torch_dtype),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        for k in range(weight_3d.shape[0])
    ]


def _get_slot_weight(
    slot_weights_ttnn: Union[list[ttnn.Tensor], dict[int, ttnn.Tensor], ttnn.Tensor],
    slot_k: int,
) -> tuple[ttnn.Tensor, bool]:
    """Extract 2D ``TILE_LAYOUT`` weight ``[C_in, C_out]`` for ``slot_k``. Returns ``(W_k, owns)``."""
    if isinstance(slot_weights_ttnn, (list, tuple, dict)):
        w_k = slot_weights_ttnn[slot_k]
        if w_k.layout != ttnn.TILE_LAYOUT:
            return ttnn.to_layout(w_k, ttnn.TILE_LAYOUT), True
        return w_k, False

    # Fallback: single 3D tensor [S, C_in, C_out] -> slice slot_k
    w_shape = tuple(int(s) for s in slot_weights_ttnn.shape)
    assert len(w_shape) == 3, f"Expected 3D slot weights [S, C_in, C_out], got {w_shape}"
    w_slice = ttnn.slice(slot_weights_ttnn, [slot_k, 0, 0], [slot_k + 1, w_shape[1], w_shape[2]])
    w_2d = ttnn.reshape(w_slice, (w_shape[1], w_shape[2]))
    if w_2d.layout != ttnn.TILE_LAYOUT:
        w_tile = ttnn.to_layout(w_2d, ttnn.TILE_LAYOUT)
        w_slice.deallocate(True)
        return w_tile, True
    return w_2d, True


def _indexed_slot_linear_2d(
    x_2d: ttnn.Tensor,
    slot_weights_ttnn: Union[list[ttnn.Tensor], dict[int, ttnn.Tensor], ttnn.Tensor],
    *,
    perm_idx_ttnn: ttnn.Tensor,
    inv_perm_idx_ttnn: ttnn.Tensor,
    slot_ranges: list[tuple[int, int, int]],
    n_atom: int,
    output_layout: ttnn.Layout,
    device,
    compute_kernel_config,
) -> ttnn.Tensor:
    """Execute slot-bucketed linear on a single 2D ``[N_atom, C_in]`` tensor."""
    c_in = int(x_2d.shape[-1])

    # 1. Gather atoms into contiguous slot buckets in ROW_MAJOR so non-32-aligned offsets slice cleanly.
    x_sorted_rm = gather_rows_ttnn(
        perm_idx_ttnn,
        x_2d,
        output_layout=ttnn.ROW_MAJOR_LAYOUT,
        valid_rows=n_atom,
    )

    # 2. Run exact-FLOP per-slot matmul [count_k, C_in] @ [C_in, C_out]
    y_chunks_rm: list[ttnn.Tensor] = []
    for slot_k, offset, count_k in slot_ranges:
        x_k_rm = ttnn.slice(x_sorted_rm, [offset, 0], [offset + count_k, c_in])
        x_k_tile = ttnn.to_layout(x_k_rm, ttnn.TILE_LAYOUT)
        x_k_rm.deallocate(True)

        w_k, owns_w = _get_slot_weight(slot_weights_ttnn, slot_k)
        y_k_tile = minimal_matmul_linear(
            x_k_tile,
            w_k,
            device=device,
            compute_kernel_config=compute_kernel_config,
        )
        x_k_tile.deallocate(True)
        if owns_w:
            w_k.deallocate(True)

        y_k_rm = ttnn.to_layout(y_k_tile, ttnn.ROW_MAJOR_LAYOUT)
        y_k_tile.deallocate(True)
        y_chunks_rm.append(y_k_rm)

    x_sorted_rm.deallocate(True)

    # 3. Concatenate slot chunks in ROW_MAJOR (supports arbitrary non-32-aligned count_k)
    if len(y_chunks_rm) == 1:
        y_sorted_rm = y_chunks_rm[0]
    else:
        y_sorted_rm = ttnn.concat(y_chunks_rm, dim=0)
        for chunk in y_chunks_rm:
            chunk.deallocate(True)

    # 4. Unpermute back to original atom order (handles arbitrary out_dim=2, 50 cleanly)
    y_out = gather_rows_ttnn(
        inv_perm_idx_ttnn,
        y_sorted_rm,
        output_layout=output_layout,
        valid_rows=n_atom,
    )
    y_sorted_rm.deallocate(True)
    return y_out


def indexed_slot_linear_ttnn(
    x_atom: ttnn.Tensor,
    slot_weights_ttnn: Union[list[ttnn.Tensor], dict[int, ttnn.Tensor], ttnn.Tensor],
    slot_plan: dict[str, Any],
    *,
    use_token_perm: bool = False,
) -> ttnn.Tensor:
    """Zero-extra-FLOP slot-bucketed per-atom linear projection for Mol-1 ConfidenceHead.

    Matches upstream ``ConfidenceHead`` lines 345-354:
        ``torch.einsum("...nc,ncb->...nb", x_atom, W[atom_to_tokatom_idx])``
    for both pLDDT (``[24, 384, 50]``) and resolved (``[24, 384, 2]``) heads in FP32.

    When ``use_token_perm=True`` (and ``slot_plan["token_perm_idx_ttnn"]`` is populated),
    ``x_atom`` may be a token-level tensor ``[..., N_token, C_in]``, fusing the token->atom
    broadcast directly into the slot-bucket gather.
    """
    device = x_atom.device()
    x_shape = tuple(int(s) for s in x_atom.shape)
    n_atom = int(slot_plan["n_atom"])
    if not use_token_perm:
        assert len(x_shape) >= 2 and x_shape[-2] == n_atom, (
            f"Expected x_atom shape [..., {n_atom}, C_in], got {x_shape}"
        )
    else:
        assert len(x_shape) >= 2, f"Expected x_token shape [..., N_token, C_in], got {x_shape}"

    lead_dims = x_shape[:-2]
    n_src_rows = x_shape[-2]
    c_in = x_shape[-1]
    orig_layout = x_atom.layout
    ckc = get_compute_kernel_config(device, x_atom.dtype)

    if use_token_perm:
        perm_idx_ttnn = slot_plan.get("token_perm_idx_ttnn")
        assert perm_idx_ttnn is not None, "slot_plan must be built with atom_to_token_idx when use_token_perm=True"
    else:
        perm_idx_ttnn = slot_plan.get("perm_idx_ttnn")
    inv_perm_idx_ttnn = slot_plan.get("inv_perm_idx_ttnn")
    owns_perm = False
    if perm_idx_ttnn is None or inv_perm_idx_ttnn is None:
        n_pad = round_up_tile(n_atom, TILE_SIZE)
        perm_cpu = slot_plan["perm_idx"]
        inv_cpu = slot_plan["inv_perm_idx"]
        if n_pad > n_atom:
            pad_z = torch.zeros(n_pad - n_atom, dtype=torch.int32)
            perm_cpu = torch.cat([perm_cpu, pad_z], dim=0)
            inv_cpu = torch.cat([inv_cpu, pad_z], dim=0)
        perm_idx_ttnn = ttnn.from_torch(perm_cpu, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        inv_perm_idx_ttnn = ttnn.from_torch(inv_cpu, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        owns_perm = True

    try:
        if not lead_dims:
            return _indexed_slot_linear_2d(
                x_atom,
                slot_weights_ttnn,
                perm_idx_ttnn=perm_idx_ttnn,
                inv_perm_idx_ttnn=inv_perm_idx_ttnn,
                slot_ranges=slot_plan["slot_ranges"],
                n_atom=n_atom,
                output_layout=orig_layout,
                device=device,
                compute_kernel_config=ckc,
            )

        lead_prod = math.prod(lead_dims)
        if lead_prod == 1:
            x_2d = ttnn.reshape(x_atom, (n_src_rows, c_in))
            y_2d = _indexed_slot_linear_2d(
                x_2d,
                slot_weights_ttnn,
                perm_idx_ttnn=perm_idx_ttnn,
                inv_perm_idx_ttnn=inv_perm_idx_ttnn,
                slot_ranges=slot_plan["slot_ranges"],
                n_atom=n_atom,
                output_layout=orig_layout,
                device=device,
                compute_kernel_config=ckc,
            )
            out_dim = int(y_2d.shape[-1])
            return ttnn.reshape(y_2d, (*lead_dims, n_atom, out_dim))

        # Batched [B, N_src, C_in]: run per-batch slice and stack cleanly in ROW_MAJOR
        owns_rm = x_atom.layout != ttnn.ROW_MAJOR_LAYOUT
        x_rm = ttnn.to_layout(x_atom, ttnn.ROW_MAJOR_LAYOUT) if owns_rm else x_atom
        x_3d = ttnn.reshape(x_rm, (lead_prod, n_src_rows, c_in))
        batch_outputs: list[ttnn.Tensor] = []
        for b in range(lead_prod):
            xb_3d = ttnn.slice(x_3d, [b, 0, 0], [b + 1, n_src_rows, c_in])
            xb_2d = ttnn.reshape(xb_3d, (n_src_rows, c_in))
            yb_2d = _indexed_slot_linear_2d(
                xb_2d,
                slot_weights_ttnn,
                perm_idx_ttnn=perm_idx_ttnn,
                inv_perm_idx_ttnn=inv_perm_idx_ttnn,
                slot_ranges=slot_plan["slot_ranges"],
                n_atom=n_atom,
                output_layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                compute_kernel_config=ckc,
            )
            xb_3d.deallocate(True)
            out_dim = int(yb_2d.shape[-1])
            batch_outputs.append(ttnn.reshape(yb_2d, (1, n_atom, out_dim)))
        if owns_rm:
            x_rm.deallocate(True)

        y_3d_rm = ttnn.concat(batch_outputs, dim=0)
        for bo in batch_outputs:
            bo.deallocate(True)
        out_dim = int(y_3d_rm.shape[-1])
        y_nd_rm = ttnn.reshape(y_3d_rm, (*lead_dims, n_atom, out_dim))
        if orig_layout == ttnn.TILE_LAYOUT:
            y_tile = ttnn.to_layout(y_nd_rm, ttnn.TILE_LAYOUT)
            y_3d_rm.deallocate(True)
            return y_tile
        return y_nd_rm
    finally:
        if owns_perm:
            perm_idx_ttnn.deallocate(True)
            inv_perm_idx_ttnn.deallocate(True)
