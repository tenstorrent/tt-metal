# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Inputs and the expected result of the sparse 2D dispatch, in torch only (no ttnn): shared by the device test.

The leading dimension indexes chips in row-major order. For chip idx = r * C + c with S own rows of width W:
  xbuf_in  [1, 1, N * S, W] bf16: full random owner rows at idx * S + t, random stale data elsewhere
  route    [1, 1, 1, RW * S] uint32 bits (as int32): a route word per own row - the chips holding one of the row's top_k
           experts (uniform routing: top_k distinct experts uniformly at random), the own chip excluded; the order by
           dispatch_prep's rule (the dimension-order tree with fewer links, ties by bit 31 of t * 2654435761) and the
           link by bit 29 of that hash, as the MoE block's head writes them
  xbuf     the dispatch's result: slot home * S + t holds home's row t on every chip its route word names (and on home),
           relays may also receive the row. All other slots keep their original contents.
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


def route_words(R, C, S, num_experts, top_k, num_links, wrap_x, wrap_y, span_entry, gen):
    """Route [N, 1, 1, 1, RW * S] int32; span_entry(n, wrap, pos, mask, tie) as mesh_routing's."""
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
    """Build the mesh tensor in place so sharding it needs no second full-size copy."""
    N = R * C
    result = torch.empty(N, 1, 1, N * S, W, dtype=torch.bfloat16)
    tags = torch.arange(N * S, dtype=torch.int16)
    for i, x in enumerate(result):
        # Tag each stale slot explicitly because random BF16 biases can repeat.
        row_bias = torch.randn(1, 1, N * S, 1, generator=gen).bfloat16()
        torch.add(row_bias, torch.randn(W, generator=gen).bfloat16(), out=x)
        x.view(torch.int16)[..., 1] = tags
        # These integers are exact for any shared exponent within the group.
        x[..., i * S : (i + 1) * S, :].random_(-127, 128, generator=gen)
    return result


def unpack_rows(rows, width):
    # BFP8_b stores a shared exponent for 16 sign-magnitude mantissas. The
    # final partial tile retains its 64-byte exponent plane in the BF16 slot.
    tiles = (width + 1023) // 1024
    data = rows.view(torch.uint8)[:, : tiles * 1088].reshape(len(rows), tiles, 1088)
    exp = data[:, :, :64].reshape(len(rows), -1)[:, : width // 16].int() - (127 + 6)
    mantissa = data[:, :, 64:].reshape(len(rows), -1)[:, :width]
    signed = (mantissa & 127).float() * torch.where(mantissa < 128, 1, -1)
    return torch.ldexp(signed.view(len(rows), -1, 16), exp.unsqueeze(-1)).reshape(len(rows), width).bfloat16()


def assert_dispatched(out, xbuf_in, route, S):
    """Decode owners once, then compare the packed bytes at every destination."""
    N, width = len(out), xbuf_in.shape[-1]
    actual = [x.view(torch.int16).reshape(N * S, width) for x in out]
    original = xbuf_in.view(torch.int16).reshape(N, N * S, width)
    packed = torch.cat([x[i * S : (i + 1) * S] for i, x in enumerate(actual)])
    owners = torch.cat([x[i * S : (i + 1) * S] for i, x in enumerate(original)])
    assert torch.equal(unpack_rows(packed, width), owners.view(torch.bfloat16)), "owner row mismatch"
    masks = route.reshape(N * S, -1)[:, 0]
    words = (width + 64 * ((width + 1023) // 1024)) // 2
    for i, shard in enumerate(actual):
        required = ((masks >> i) & 1).bool()
        required[i * S : (i + 1) * S] = True
        matches = (shard[:, :words] == packed[:, :words]).all(-1)
        unchanged = (shard == original[i]).all(-1)
        ok = matches | (~required & unchanged)
        assert torch.all(ok), f"dispatch: width {width}, chip {i}: {int((~ok).sum())} rows != model"
