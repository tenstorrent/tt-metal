# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Count actual tiled work and per-shard KV traffic of the 96-worker wide attention kernel."""


def costs(
    start,
    valid_rows,
    full,
    grouped=False,
    *,
    paired=False,
    float_attn=False,
    byte_kv=False,
    low_wo=False,
    float_ring=False,
    dynamic=False,
    profile=False,
    window=False,
    once=False,
    share=False,
):
    """Return HiFi4 chip cycles at ideal balance, plus the 512 GB/s traffic floor in microseconds."""
    if start < 0 or valid_rows < 1 or start + valid_rows > 1048576:
        raise ValueError((start, valid_rows))
    kv_pages = 0
    for offset in range(0, valid_rows, 32):
        q0 = start + offset
        q1 = start + min(offset + 32, valid_rows) - 1
        first = 0 if full else max(0, q0 - 1023) // 128
        kv_pages += 6 * (q1 // 128 - first + 1)
    q_blocks = 6 * ((valid_rows + 31) // 32)
    # Per 128 keys, QK and PV are both four-by-four tile matmuls with a single row block.
    # The additional 32 matmuls project the 16 relative channels to 1024 positions.
    # The paired control accumulates eight high planes, three
    # cross-products and an eight-plane relative projection. Keep the
    # useful MAC count independent of representation and padding.
    if float_attn and not paired:
        raise ValueError("The high precision control requires paired operands")
    if byte_kv and not float_attn:
        raise ValueError("Byte corrections require the paired precision control")
    terms = 11 if float_attn else 3 if paired else 1
    matmuls = 32 * (kv_pages * terms + q_blocks * (8 if float_attn else 1))
    if share and (not float_attn or grouped):
        raise ValueError("Grouped high-precision traffic requires paired operands and distinct readers")
    divisor = 3 if grouped or share else 1
    kv_bytes = kv_pages * (3 if byte_kv else 4 if paired else 2) * 128 * 128 * 2 // divisor
    expansion_writes = 0
    if window:
        if not byte_kv or not (full or once) or grouped or q_blocks % 96:
            raise ValueError("Window accounting requires complete compact waves")
        # The main loop reads the compact high and the full-width
        # temporary low. A complete first window can serve every wave.
        end = (start + valid_rows + 127) // 128
        first = 0 if full else max(start - 1023, 0) // 128
        if not full and end - first > 256:
            raise ValueError("Sliding expansions must fit one 256-page window")
        expanded = end - first if once and end - first <= 256 else end * (q_blocks // 96)
        kv_bytes += (2 * kv_pages // divisor + 12 * expanded) * 128 * 128
        expansion_writes = 8 * expanded * 128 * 128
    # One task reads Q, gate, relative and sink, plus 32 transposed relative profiles.
    # It also loads two coefficient sticks and writes four gated tiles per output tensor.
    query_bytes = q_blocks * (10 * 4096 + 32 * 2048 + 2 * 256 + (4 * (1 + low_wo) + profile) * 2048)
    groups = (valid_rows + 7) // 8
    projected = valid_rows + (groups - 1) * 3
    # Four cache heads per rank. Groups read three extra raw rows after the first.
    cache_bytes = 4 * (
        groups * 4 * 256 + projected * (512 + 64 * full) + valid_rows * (384 if byte_kv else 512 if paired else 256)
    )
    # One write per surviving history slot. Include prefix reads and all page-table loads.
    stop = start + valid_rows
    ring_rows = sum(min(3, min(stop, page + 128) - max(start, page)) for page in range(start // 128 * 128, stop, 128))
    cache_bytes += 4 * (512 if float_ring else 256) * (ring_rows + min(start, 3))
    cache_bytes += 96 * ((stop + 1023) // 1024) * 32
    if dynamic:
        cache_bytes += 96 * 32
    # Align the logical floor with tt.roofline.prefill_macs before tile padding and worker assignment.
    pairs = sum(min(pos + 1, 1048576 if full else 1024) for pos in range(start, stop))
    useful = 2 * 768 * pairs + 96 * 1024 * valid_rows
    return dict(
        useful_fpu_cycles_110=useful / (32**3) * 64 / 110,
        tile_matmuls=matmuls,
        tiled_fpu_cycles_96=matmuls * 64 / 96,
        kv_read_bytes=kv_bytes,
        dram_us=(kv_bytes + query_bytes + cache_bytes + expansion_writes) / 512000,
    )


def decode_costs(position, batch, full, *, byte_kv=False):
    """HiFi4 and page-transfer bounds for paired, three-head, 32-row decode."""
    if not 0 <= position < 1048576 or not 1 <= batch <= 16:
        raise ValueError((position, batch))
    first = 0 if full else max(0, position - 1023) // 128
    last = position // 128
    pages = last - first + 1
    # Every group of three Q heads shares a K/V pair. A worker handles
    # pages newest to oldest, stepping by the physical split count.
    splits = 32 // (1 << ((batch - 1).bit_length()))
    relative = min(pages, (1150 - position % 128) // 128 + 1)
    groups = batch * 2
    per_page = 2 * 16 * 11
    per_relative = 4 * 8
    max_pages = (pages + splits - 1) // splits
    max_relative = (relative + splits - 1) // splits
    # Count reads of the whole first and final pages, even when masked.
    payload = groups * pages * 2 * 128 * 128 * (3 if byte_kv else 4)
    profile = groups * relative * 4 * 2048
    return dict(
        tile_matmuls=groups * (pages * per_page + relative * per_relative),
        critical_fpu_cycles=(max_pages * per_page + max_relative * per_relative) * 64,
        kv_read_bytes=payload,
        page_dram_us=(payload + profile) / 512000,
    )
