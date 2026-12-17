# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 GDN state as the KV manager moves it: Kimi-K3's KDA Snapshot contract, in the decode ring's form.

Kimi-K3 (``models/demos/deepseek_v3_d_p/tt/kda/state_adapter.py``, ``KDA_STATE_MIGRATION.md``) publishes each
linear-attention layer's state as two Snapshot configs of the KV chunk address table. The decode ring (tt-blaze
``blaze_models/qwen35_9b/cache_migration.py``) runs Qwen3.5's GDN with one q / k head per value head, so its published
state is exactly a KDA state of ``num_v_heads`` heads: Qwen3.5-9B on a (1, 4) column is
``KdaContractGeometry(num_heads=32, head_dim=128, conv_history=3, SP 1, TP 4)`` (window 12288, strides 96 / 64,
16384 B / 384 B segments), held in ``KdaStates`` slabs and described by ``populate_kv_chunk_address_table_kda``.

What is Qwen-specific is only the native convolution: chip c holds the last K-1 = 3 conv inputs ``[3, 2048]`` bf16 in
``[q 512 | k 512 | v 1024]`` order (q / k heads ``[4c, 4c + 4)``, v heads ``[8c, 8c + 8)``); the contract's
``[q | k | v]`` has 8 heads in every branch, value head ``j`` taking key head ``j // 2`` (HF's ``repeat_interleave``).
:func:`export_layer` repeats q / k per value head on device, relays the rows into the slab's 384 B pages and copies
both states into slab batch ``slot * L + layer_position``.

Fold rule: the state is a fold over the prefix. Decode must resume at exactly the prefilled length: the engine cuts a
recurrent model's prompt of ``L`` tokens at the block boundary ``cut = floor((L - 1) / 32) * 32``, prefills
``[0, cut)`` and the published state is the state after position ``cut - 1``; decode runs ``[cut, L)``.
"""

from __future__ import annotations

from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KDA_RECURRENT_DTYPE, KdaContractGeometry, KdaStates
from models.demos.deepseek_v3_d_p.tt.kda.state_contract import KDA_CONVOLUTION_PAGE_CHANNELS

#: The table's GDN configs, in config-id order, and the KDA state kind each one is.
KDA_KINDS = {"gdn_recurrent": "kda_recurrent", "gdn_convolution": "kda_convolution"}


def gdn_geometry(
    num_v_heads: int = 32, head_dim: int = 128, conv_kernel: int = 4, mesh_shape=(1, 4), sp_axis: int = 0
) -> KdaContractGeometry:
    """The published geometry: a KDA state of ``num_v_heads`` heads (q / k per value head), TP on the other axis."""
    return KdaContractGeometry(
        num_heads=int(num_v_heads),
        head_dim=int(head_dim),
        conv_history=int(conv_kernel) - 1,
        sequence_parallel_size=int(mesh_shape[sp_axis]),
        tensor_parallel_size=int(mesh_shape[1 - sp_axis]),
        sequence_parallel_axis=int(sp_axis),
    )


def _local_k_heads(native_width: int, geometry: KdaContractGeometry) -> int:
    """Key heads per chip of a native ``[q | k | v]`` row of ``native_width`` channels."""
    kh2 = native_width // geometry.head_dim - geometry.local_heads
    assert kh2 > 0 and kh2 % 2 == 0 and geometry.local_heads % (kh2 // 2) == 0, (native_width, geometry)
    return kh2 // 2


# --- device -------------------------------------------------------------------------------------------------------


def conv_rows_per_value_head(x, geometry: KdaContractGeometry):
    """``[1, K-1, C]`` bf16 row-major (native ``[q | k | v]``) -> ``[1, K-1, 3 * H_local * D]``, q and k repeated per
    value head (:func:`native_convolution_per_value_head` is the host mirror)."""
    import ttnn

    k1, d, vh = geometry.conv_history, geometry.head_dim, geometry.local_heads
    kh = _local_k_heads(int(x.shape[-1]), geometry)
    kw = kh * d

    def per_value(lo):
        b = ttnn.slice(x, [0, 0, lo], [1, k1, lo + kw])
        b = ttnn.reshape(b, [1, k1, kh, d])
        r = ttnn.repeat_interleave(b, vh // kh, dim=2)
        return ttnn.reshape(r, [1, k1, vh * d])

    v = ttnn.slice(x, [0, 0, 2 * kw], [1, k1, 2 * kw + vh * d])
    return ttnn.concat([per_value(0), per_value(kw), v], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def conv_rows_to_slab_rows(conv_rows, geometry: KdaContractGeometry):
    """Native ``[1, K-1, C]`` (any layout / dtype) -> ``[1, S, (K-1) * 64]`` bf16 row-major interleaved DRAM, the
    convolution slab's row form (page j = contract channels ``[64 j, 64 j + 64)`` of history rows 0..K-2)."""
    import ttnn

    x = conv_rows
    if x.layout != ttnn.ROW_MAJOR_LAYOUT:
        x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if x.dtype != ttnn.bfloat16:
        x = ttnn.typecast(x, ttnn.bfloat16)
    x = conv_rows_per_value_head(x, geometry)
    k1, pages = geometry.conv_history, geometry.convolution_shards_per_layer
    x = ttnn.reshape(x, [1, k1, pages, KDA_CONVOLUTION_PAGE_CHANNELS])
    x = ttnn.permute(x, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.reshape(x, [1, pages, k1 * KDA_CONVOLUTION_PAGE_CHANNELS])


def recurrent_in_contract_dtype(rec):
    """The recurrent state in the contract's dtype (fp32, ``KDA_RECURRENT_DTYPE``): ``rec`` itself, or a new typecast
    tensor the caller deallocates. The GDN group scratch is bf16 under ``QWEN35_GDN_STATE_BF16=1``; the Snapshot
    slab and the runtime's prefix snapshots are fp32 whatever the scratch."""
    import ttnn

    return rec if rec.dtype == KDA_RECURRENT_DTYPE else ttnn.typecast(rec, KDA_RECURRENT_DTYPE)


def export_layer(states: KdaStates, rec_native, conv_rows_native, slot_tensor, layer_idx: int) -> None:
    """One GDN layer's native state -> slab batch ``slot * L + position`` (slot read on device, capturable).

    ``rec_native``: ``[1, Hv_local, D, D]`` TILE interleaved DRAM, fp32 or bf16 (cast to the slab's fp32).
    ``conv_rows_native``: ``[1, K-1, C]`` bf16 (any layout), the last K-1 conv inputs."""
    import ttnn

    pos = states.layer_position(layer_idx)
    copy = ttnn.experimental.quasar.kda.indexed_entry_copy
    rec = recurrent_in_contract_dtype(rec_native)
    copy(rec, states.recurrent, slot_tensor, index_scale=states.num_layers, index_offset=pos)
    if rec is not rec_native:
        ttnn.deallocate(rec)
    rows = conv_rows_to_slab_rows(conv_rows_native, states.geometry)
    copy(rows, states.convolution, slot_tensor, index_scale=states.num_layers, index_offset=pos)
    ttnn.deallocate(rows)


# --- host mirrors (tests, read-back) -----------------------------------------------------------------------------


def native_convolution_per_value_head(rows, geometry: KdaContractGeometry):
    """Host mirror of :func:`conv_rows_per_value_head` on one chip's native ``[K-1, C]``."""
    import torch

    k1, d = rows.shape[0], geometry.head_dim
    kh = _local_k_heads(int(rows.shape[1]), geometry)
    kw = kh * d

    def per_value(b):
        return b.reshape(k1, kh, d).repeat_interleave(geometry.local_heads // kh, dim=1).reshape(k1, -1)

    return torch.cat([per_value(rows[:, :kw]), per_value(rows[:, kw : 2 * kw]), rows[:, 2 * kw :]], dim=1)


def native_convolution_to_slab_rows(rows, geometry: KdaContractGeometry):
    """Host mirror of :func:`conv_rows_to_slab_rows`: native ``[K-1, C]`` -> slab rows ``[S, (K-1) * 64]``."""
    x = native_convolution_per_value_head(rows, geometry)
    k1, pages = geometry.conv_history, geometry.convolution_shards_per_layer
    return (
        x.reshape(k1, pages, KDA_CONVOLUTION_PAGE_CHANNELS)
        .permute(1, 0, 2)
        .reshape(pages, k1 * KDA_CONVOLUTION_PAGE_CHANNELS)
    )


def per_value_head_to_native(assembled, geometry: KdaContractGeometry, num_k_heads: int):
    """``[K-1, 3 * Hv * D]`` (KDA ``assemble_convolution``: q / k per value head) -> HF's ``[K-1, (2 Hk + Hv) D]``,
    each key head's first copy."""
    import torch

    k1, d, hv = assembled.shape[0], geometry.head_dim, geometry.num_heads
    ratio = hv // num_k_heads

    def first_copy(branch):
        return branch.reshape(k1, hv, d)[:, ::ratio].reshape(k1, num_k_heads * d)

    w = hv * d
    return torch.cat([first_copy(assembled[:, :w]), first_copy(assembled[:, w : 2 * w]), assembled[:, 2 * w :]], dim=1)


def hf_conv_state(assembled):
    """``[K-1, C]`` -> HF ``conv_state`` ``[C, K]`` (column K-1 newest; column 0, the shifted-out input, is zeros)."""
    import torch

    k1, c = assembled.shape
    return torch.cat([torch.zeros(c, 1, dtype=assembled.dtype), assembled.t()], dim=1)
