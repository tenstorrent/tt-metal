# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Inputs and the expected result of the sparse 2D dispatch, in torch only (no ttnn): shared by the device test.

The leading dimension indexes chips in row-major order. For chip idx = r * C + c with S own rows of width W:
  xbuf_in  [1, 1, S, W] bf16: local owner rows
  route    [1, 1, 1, RW * S] uint32 bits (as int32): a route word per own row - the chips holding one of the row's top_k
           experts (uniform routing: top_k distinct experts uniformly at random), the own chip excluded; the order by
           dispatch_prep's rule (the dimension-order tree with fewer links, ties by bit 31 of t * 2654435761) and the
           link by bit 29 of that hash, as the MoE block's head writes them
  packed   the dispatch's result: slot home * S + t holds home's row t on every chip its route word names (and on home),
           relays may also receive the row. Unused slots are unspecified.
"""

from __future__ import annotations

import functools

import torch

# The packed layouts, as sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_layout.hpp defines them (the head's
# router writes the same route word: moe_head/device/kernels/router_common.hpp route_words)
HASH = 2654435761  # kHashMultiplier
RING_TIE_BIT, ORDER_TIE_BIT, LINK_BIT = 30, 31, 29  # kRingTieBit; the head's order and link bits
SPAN_BITS = 4  # kSpanForward {0, 4}, kSpanBackward {4, 4}: a span byte is forward | backward << SPAN_BITS
SPAN_MASK = (1 << SPAN_BITS) - 1
ONE_WORD_MASK_BITS = 16  # kMaskInWord {0, 16}: with one word per row, mask | flags << 16
FLAG_ORDER_SHIFT, FLAG_LINK_SHIFT = 0, 1  # kFlagOrder, kFlagLink (in the flags)
ONE_WORD_ORDER_SHIFT = ONE_WORD_MASK_BITS + FLAG_ORDER_SHIFT  # 16
ONE_WORD_LINK_SHIFT = ONE_WORD_MASK_BITS + FLAG_LINK_SHIFT  # 17


def _i32(v: int) -> int:
    return v - (1 << 32) if v >= (1 << 31) else v


def _links(ab: int) -> int:
    return (ab & SPAN_MASK) + (ab >> SPAN_BITS)


def route_words(R, C, S, num_experts, top_k, num_links, wrap_x, wrap_y, span_entry, gen, column_only=False):
    """Route [N, 1, 1, 1, RW * S] int32; span_entry(n, wrap, pos, mask, tie) as mesh_routing's. column_only: only
    destinations in the row's own TP column."""
    N = R * C
    assert num_experts % N == 0
    epc = num_experts // N
    RW = 1 if N <= 16 else 2
    span = functools.lru_cache(maxsize=None)(span_entry)

    def xspan(pos, m, t):
        return span(C, wrap_x, pos, m & ~(1 << pos) & ((1 << C) - 1), (t * HASH & 0xFFFFFFFF) >> RING_TIE_BIT & 1)

    def yspan(pos, m, t):
        return span(R, wrap_y, pos, m & ~(1 << pos) & ((1 << R) - 1), (t * HASH & 0xFFFFFFFF) >> RING_TIE_BIT & 1)

    words = []
    for r in range(R):
        for c in range(C):
            me = r * C + c
            experts = torch.rand(S, num_experts, generator=gen).argsort(dim=1)[:, :top_k]
            for t in range(S):
                m = 0
                for e in experts[t].tolist():
                    m |= 1 << (e // epc)
                m &= ~(1 << me)
                if column_only:
                    m &= sum(1 << (rr * C + c) for rr in range(R))
                if m == 0:
                    words += [0] * RW
                    continue
                cm = rm = 0
                for rr in range(R):
                    row = (m >> (rr * C)) & ((1 << C) - 1)
                    cm |= row
                    rm |= (row != 0) << rr
                hx = _links(xspan(c, cm, t))
                hy = _links(yspan(r, rm, t))
                for cc in range(C):
                    if ((cm | (1 << c)) >> cc) & 1:
                        col = sum(((m >> (rr * C + cc)) & 1) << rr for rr in range(R))
                        hx += _links(yspan(r, col, t))
                for rr in range(R):
                    if ((rm | (1 << r)) >> rr) & 1:
                        hy += _links(xspan(c, (m >> (rr * C)) & ((1 << C) - 1), t))
                hsh = t * HASH & 0xFFFFFFFF
                order = 0 if hx < hy else (1 if hy < hx else (hsh >> ORDER_TIE_BIT) & 1)
                link = (hsh >> LINK_BIT) & 1 if num_links > 1 else 0
                words += (
                    [m | order << ONE_WORD_ORDER_SHIFT | link << ONE_WORD_LINK_SHIFT]
                    if RW == 1
                    else [m, order << FLAG_ORDER_SHIFT | link << FLAG_LINK_SHIFT]
                )
    return torch.tensor([_i32(w) for w in words], dtype=torch.int32).reshape(N, 1, 1, 1, RW * S)


def xbuf_inputs(R, C, S, W, gen):
    # Integers in this range survive the shared exponent exactly.
    return torch.empty(R * C, 1, 1, S, W, dtype=torch.bfloat16).random_(-127, 128, generator=gen)


def unpack_rows(rows, width):
    # BFP8_b stores a shared exponent for 16 sign-magnitude mantissas. The
    # final partial tile retains the full exponent plane. Pad its missing mantissas.
    tiles = (width + 1023) // 1024
    raw = rows.view(torch.uint8)
    assert raw.shape[1] == width + 64 * tiles
    data = torch.nn.functional.pad(raw, (0, tiles * 1024 - width)).reshape(len(rows), tiles, 1088)
    exp = data[:, :, :64].reshape(len(rows), -1)[:, : width // 16].int() - (127 + 6)
    mantissa = data[:, :, 64:].reshape(len(rows), -1)[:, :width]
    signed = (mantissa & 127).float() * torch.where(mantissa < 128, 1, -1)
    return torch.ldexp(signed.view(len(rows), -1, 16), exp.unsqueeze(-1)).reshape(len(rows), width).bfloat16()


def assert_dispatched(out, xbuf_in, route, S):
    """Decode owners once, then compare the packed bytes at every destination."""
    N, width = len(out), xbuf_in.shape[-1]
    actual = [x.view(torch.int32).reshape(N * S, -1) for x in out]
    packed = torch.cat([shard[i * S : (i + 1) * S] for i, shard in enumerate(actual)])
    assert torch.equal(unpack_rows(packed, width), xbuf_in.reshape(N * S, width)), "owner row mismatch"
    masks = route.reshape(N * S, -1)[:, 0]
    for i, shard in enumerate(actual):
        required = ((masks >> i) & 1).bool()
        assert torch.equal(shard[required], packed[required]), f"dispatch: width {width}, chip {i}"
