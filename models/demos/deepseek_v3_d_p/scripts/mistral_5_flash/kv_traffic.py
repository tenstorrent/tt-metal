# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""B1 sparse KV dispatch on a 4×4 Galaxy stage with X rings and Y lines."""

import math

import numpy as np

from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import KV_PITCH as ROW_BYTES
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig

from .mesh_traffic import DIRECTIONS, STRIPE, count_edges, trees

# Only the source retains the 704-byte pitch. The V/K prefix fits in one
# 64-byte-aligned scratch page including room for the 16-byte dispatch stamp.
VK_ROW_BYTES = math.ceil((2 * 256 + 4 * 4 + 16) / 64) * 64


def _header(rows):
    # dispatch_common.hpp: slot_rows_offset aligns the 16-byte header
    # and the two routing words per row. This offset also applies to a
    # partially filled packet.
    return math.ceil((16 + rows * 8) / 64) * 64


def dispatch_cost(
    requests, *, payload_bytes=FlashConfig.FABRIC_PAYLOAD_SIZE, row_bytes=ROW_BYTES, link_gbs=25, dram_gbs=512
):
    """Model the ALL send. Requests are 16-bit destination masks indexed by global row.

    Bounds assume full packets on two links per direction. Charge one
    source read and one write per destination for the DRAM minimum. Omit
    plan exchange, origin rereads, wire framing, barriers and idle slots.
    """
    if requests.dtype != np.uint16 or requests.ndim != 1 or not requests.any():
        raise ValueError("Expected nonempty per-row destination masks")
    if not all(math.isfinite(rate) and rate > 0 for rate in (link_gbs, dram_gbs)):
        raise ValueError("Expected positive bandwidths")
    if row_bytes not in (VK_ROW_BYTES, ROW_BYTES):
        raise ValueError("Expected the compact or full scaled FP8 row pitch")
    if type(payload_bytes) is not int or payload_bytes < _header(1) + row_bytes:
        raise ValueError("Expected a fabric payload large enough for one KV row")
    keys = np.flatnonzero(requests)
    masks = requests[keys]
    # Bound scratch for 1M requests. A direction uses the same link on
    # every hop of a row's multicast tree.
    links = np.zeros((64, 2), dtype=np.int64)
    dram_rows = np.bincount(keys // STRIPE % 16, minlength=16)
    for first in range(0, keys.size, 65536):
        sl = slice(first, first + 65536)
        dest = masks[sl].astype(np.int64)
        dram_rows += ((dest[:, None] >> np.arange(16)) & 1).sum(axis=0)
        hashed = keys[sl] * 2654435761
        tree, _ = trees(keys[sl] // STRIPE % 16, dest, hashed)
        count_edges(links, tree, (hashed >> 21) & 1)
    port, lane = divmod(int(links.argmax()), 2)
    rows = int(links[port, lane])
    # sparse_kv_dispatch_program_factory.cpp caps the requested row count
    # at 12. A smaller allocation after L1 fitting can require more packets.
    capacity = max(i for i in range(1, 13) if _header(i) + row_bytes * i <= payload_bytes)
    packets = math.ceil(rows / capacity)
    size = rows * row_bytes + packets * _header(capacity)
    dram = int(dram_rows.max()) * row_bytes
    return dict(
        rows_by_link=links.reshape(16, 4, 2).tolist(),
        source_chip=port // 4 if rows else None,
        direction=DIRECTIONS[port % 4] if rows else None,
        lane=lane if rows else None,
        peak_rows=rows,
        hops=int(links.sum()),
        payload_bytes=payload_bytes,
        page_stride=ROW_BYTES,
        row_bytes=row_bytes,
        rows_per_packet=capacity,
        min_packets=packets,
        peak_link_bytes=size,
        link_us=size / (link_gbs * 1000),
        peak_dram_bytes=dram,
        dram_us=dram / (dram_gbs * 1000),
    )
