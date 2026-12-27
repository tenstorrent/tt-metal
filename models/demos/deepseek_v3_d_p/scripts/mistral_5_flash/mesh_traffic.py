# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Directed fabric traffic on a 4×4 stage with X rings, Y lines and two links per direction."""

import math
from functools import cache

import numpy as np

from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH

STRIPE = CHUNK // 16
DIRECTIONS = ("X+", "X-", "Y+", "Y-")
WIDTH = FlashConfig.ROUTED_EXPERT_HIDDEN_SIZE
DISPATCH_BYTES = WIDTH + 64 * math.ceil(WIDTH / 1024)
COMBINE_BYTES = 2 * WIDTH + 32


def relay_traffic(start, state_width, *, link_gbs=25):
    """Payload on the four identical SP lines for one B1 GDP relay.

    Mirror RelayPlacement and sender_relay_chunk_scan. Two sender lanes
    alternate by padded head. Traffic travels up or down the line, including
    the long return from SP3 to SP0. The busiest lane gives a serialization
    floor assuming lane order is preserved across hops. Excludes headers,
    counters, the history exchange, synchronization and dependency stalls.
    """
    if type(start) is not int or not 0 <= start < DEPTH or start % 32:
        raise ValueError("Expected a 32-aligned start within one slot")
    if type(state_width) is not int or state_width not in (64, 128):
        raise ValueError("Expected a GDP relay state width of 64 or 128")
    if not math.isfinite(link_gbs) or link_gbs <= 0:
        raise ValueError("Expected positive finite GB/s per link")
    sp = tp = 4
    first = (start // (CHUNK // sp)) % sp
    per_rank = 3
    column = 128 * 32 * 4
    columns = state_width // 32
    packet = min(3 * 4096, FlashConfig.FABRIC_PAYLOAD_SIZE // 16 * 16)
    packets = [min(column - i, packet) for i in range(0, column, packet)]
    # [cut below rank 1, 2 or 3][increasing or decreasing SP rank][lane].
    links = np.zeros((sp - 1, 2, 2), dtype=np.int64)
    moves = dict(entry=0, hop=0, final=0)

    def send(kind, src, dst, head):
        if src == dst:
            return
        moves[kind] += 1
        links[min(src, dst) : max(src, dst), int(dst < src), head % 2] += 1

    for h in range(sp * per_rank):
        owner = h // per_rank
        if start:
            send("entry", owner, first, h)
        # Even an empty local interval relays the state to its successor.
        for rank in range(sp):
            send("hop", rank, (rank + 1) % sp, h)
        send("final", first, owner, h)

    payload = columns * column
    packet_count = columns * len(packets)
    transfers = tp * sum(moves.values())
    hops = tp * int(links.sum())
    peak = int(links.max())
    return dict(
        first_rank=first,
        state_width=state_width,
        column_packets=packets,
        packets_per_head=packet_count,
        heads_per_line=moves,
        heads_per_link=links.tolist(),
        payload_bytes=transfers * payload,
        packets=transfers * packet_count,
        hop_bytes=hops * payload,
        packet_hops=hops * packet_count,
        peak_link_bytes=peak * payload,
        link_gbs=link_gbs,
        link_us=peak * payload / (1000 * link_gbs),
    )


@cache
def _paths():
    """Directed edges for each line or ring span. Bit 4*chip+d is one outgoing direction."""
    import ttnn

    span_entry = ttnn._ttnn.operations.experimental.moe_block.span_entry
    paths = np.zeros((2, 4, 4, 16, 2), dtype=np.uint64)
    for axis, fixed, origin, mask, tie in np.ndindex(paths.shape):
        span = span_entry(4, axis == 0, origin, mask, tie)
        bits = 0
        for sign, hops in enumerate((span & 15, span >> 4)):
            for i in range(hops):
                pos = (origin - i if sign else origin + i) % 4
                chip = 4 * fixed + pos if axis == 0 else 4 * pos + fixed
                bits |= 1 << (4 * chip + 2 * axis + sign)
        paths[axis, fixed, origin, mask, tie] = bits
    return paths


def trees(owner, destinations, hashed):
    """Price the two axis orders with the exact C++ spans. Both dispatchers
    choose the shorter tree and break ties with bit 31. MoE hashes local token
    IDs. KV dispatch hashes absolute positions.
    """
    remote = destinations & ~(1 << owner)
    y, x = divmod(owner, 4)
    tie = (hashed >> 30) & 1
    axis = np.arange(4)
    bits = 1 << axis
    cols_in_row = (remote[:, None] >> (4 * axis)) & 15
    rows_in_col = sum(((cols_in_row[:, i, None] >> axis) & 1) << i for i in range(4))
    columns = (rows_in_col != 0) @ bits
    rows = (cols_in_row != 0) @ bits
    ring, line = _paths()
    horizontal = ring[y, x, columns, tie]
    vertical = line[x, y, rows, tie]
    for i in range(4):
        horizontal |= line[i, y, rows_in_col[:, i], tie]
        vertical |= ring[i, x, cols_in_row[:, i], tie]

    def length(tree):
        return np.unpackbits(tree.view(np.uint8)).reshape(-1, 64).sum(axis=1)

    h, v = length(horizontal), length(vertical)
    y_first = (v < h) | ((v == h) & ((hashed >> 31) & 1).astype(bool))
    return np.where(y_first, vertical, horizontal), y_first


def count_edges(links, tree, lane):
    """Accumulate each directed edge once per row, including turns and relays."""
    for i in (0, 1):
        stream = tree[lane == i].astype("<u8", copy=False)
        edges = np.unpackbits(stream.view(np.uint8), bitorder="little").reshape(-1, 64)
        links[:, i] += edges.sum(axis=0, dtype=np.int64)


def _moe_destinations(picks, owners):
    if (
        picks.shape != (CHUNK, FlashConfig.NUM_EXPERTS_PER_TOKEN)
        or picks.dtype.kind not in "iu"
        or np.any(picks < 0)
        or np.any(picks >= FlashConfig.NUM_ROUTED_EXPERTS)
        or np.any(np.diff(np.sort(picks, axis=-1), axis=-1) == 0)
    ):
        raise ValueError("Expected ten distinct block-order expert IDs per Flash token")
    chips = picks.astype(np.int64) // (FlashConfig.NUM_ROUTED_EXPERTS // 16)
    destination = np.bitwise_or.reduce(1 << chips, axis=1) & ~(1 << owners)
    # Combine returns one result per assignment. Dispatch sends the token
    # once per destination chip, even if several experts there need it.
    remote = chips != owners[:, None]
    result_counts = np.bincount(chips[remote], minlength=16)
    return destination, dict(
        remote_results=int(remote.sum()),
        combine_bytes=int(remote.sum()) * COMBINE_BYTES,
        peak_return_bytes=int(result_counts.max()) * COMBINE_BYTES,
    )


def moe_traffic(words, *, picks=None, link_gbs=25):
    """Check Flash F1 route words and model the dispatch payload on each directed link.

    Pass the head's post-top-k table, one word per local token. With picks
    alone the result is an estimate for the supplied expert assignments. The
    device sends a single 1,664-byte BFP8_B row at each hop. Exclude manifest
    packets, fences and headers. Combine byte counts are before forwarding.
    """
    from tt_py_test_utils_common import sparse_dispatch_2d_inputs as dispatch

    if not math.isfinite(link_gbs) or link_gbs <= 0:
        raise ValueError("Expected positive link bandwidth")
    owner, local = divmod(np.arange(CHUNK), STRIPE)
    results = {}
    if picks is not None:
        mask, results = _moe_destinations(picks, owner)
    if words is not None:
        if words.shape != (16, STRIPE) or words.dtype.kind not in "iu":
            raise ValueError("Expected 16 × 160 integer route words")
        raw = words.astype(np.int64).reshape(-1)
        actual = raw & 0xFFFF
        if np.any((actual >> owner) & 1):
            raise ValueError("A dispatch route must exclude its home chip")
        if picks is not None and not np.array_equal(mask, actual):
            raise ValueError("Dispatch masks disagree with the top-k expert owners")
        mask = actual
    elif picks is None:
        raise ValueError("Expected dispatch words or top-k expert IDs")
    destinations = np.unpackbits(mask.astype(np.uint16).view(np.uint8)).reshape(-1, 16).sum(axis=1)
    if np.any(destinations > FlashConfig.NUM_EXPERTS_PER_TOKEN):
        raise ValueError("More destinations than expert picks on one token")
    hashed = local * dispatch.HASH
    tree, first_y = trees(owner, mask, hashed)
    lane = (hashed >> dispatch.LINK_BIT) & 1
    flags = (first_y.astype(np.int64) << dispatch.ONE_WORD_ORDER_SHIFT) | (lane << dispatch.ONE_WORD_LINK_SHIFT)
    if words is not None and not np.array_equal(raw, np.where(mask, mask | flags, 0)):
        raise ValueError("Dispatch order or link does not match the head")
    links = np.zeros((64, 2), dtype=np.int64)
    count_edges(links, tree, lane)
    port, index = divmod(int(links.argmax()), 2)
    peak = int(links[port, index])
    rows = int(destinations.sum())
    hops = int(links.sum())
    return dict(
        route_words_checked=words is not None,
        rows_by_link=links.reshape(16, 4, 2).tolist(),
        source_chip=port // 4 if peak else None,
        direction=DIRECTIONS[port % 4] if peak else None,
        lane=index if peak else None,
        destination_rows=rows,
        hops=hops,
        peak_rows=peak,
        peak_link_bytes=peak * DISPATCH_BYTES,
        link_us=peak * DISPATCH_BYTES / (1000 * link_gbs),
        **results,
    )
