// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../decoder/args.hpp"
#include "../kernels/front_io.hpp"
#include "dm.hpp"

namespace ink::decoder {
#if !defined(INK_STRIPE) || !defined(INK_DIRECT) || defined(INK_FACECAST)
#error "Query multicast requires native full stripes"
#endif
// A whole corrected stripe is one 6144-byte burst per rectangle. For a
// staged Q broadcast, intersect each destination rectangle with this row.
static __attribute__((noinline)) void cast_full(Group grid, unsigned group, unsigned src, unsigned dst, bool one_row) {
    constexpr unsigned bytes = 6144;
    const auto index = grid.first + get_arg_val<uint32_t>(grid.first + group);
    const auto count = get_arg_val<uint32_t>(index);
    for (unsigned i = 0; i < count; ++i) {
        auto box = get_arg_val<uint32_t>(index + i + 1);
        unsigned l = box & 255, t = box >> 8 & 255, r = box >> 16 & 255, b = box >> 24;
        if (one_row) {
            if (my_y[0] < t || my_y[0] > b) {
                continue;
            }
            t = b = my_y[0];
        }
        const unsigned n = (r - l + 1) * (b - t + 1);
        if (n == 1) {
            noc_async_write<bytes>(src, get_noc_addr(l, t, dst), bytes);
        } else {
            const auto addr =
                get_noc_multicast_addr(noc_index ? r : l, noc_index ? b : t, noc_index ? l : r, noc_index ? t : b, dst);
            if (my_x[0] >= l && my_x[0] <= r && my_y[0] >= t && my_y[0] <= b) {
                noc_async_write_multicast_loopback_src(src, addr, bytes, n);
            } else {
                noc_async_write_multicast<bytes>(src, addr, bytes, n);
            }
        }
    }
}

static __attribute__((noinline)) void query_stripes(
    unsigned worker, Group grid, DataflowBuffer& result, DataflowBuffer& landing) {
    constexpr unsigned bytes = 6144;
    [[maybe_unused]] const control::Group all{peers};
    const auto src = result.get_read_ptr();
    const auto base = landing.get_write_ptr();
    const auto dst = base + worker % 24 * bytes;
#ifdef INK_STRIPE_QUERY_ROWS
    // B16 consumes CB0 directly. CB2 is available as a temporary bank
    // until the expert stage starts using its CB47 alias. All Q targets
    // lie in the first six rows. Each column forwards two or three stripes.
    const unsigned col = worker % 9;
    const auto temp = DataflowBuffer(2).get_write_ptr();
    if (worker < 24) {
        const auto top = all.coord(col);
        bool contiguous = true;
        for (unsigned i = 1; i < 6; ++i) {
            contiguous &= all.coord(col + 9 * i) == top + (i << 8);
        }
        const auto target = temp + worker * bytes;
        if (contiguous) {
            auto x = top & 255, y = top >> 8;
            auto addr = get_noc_multicast_addr(x, y + (noc_index ? 5 : 0), x, y + (noc_index ? 0 : 5), target);
            noc_async_write_multicast_loopback_src(src, addr, bytes, 6);
        } else {
            for (unsigned i = 0; i < 6; ++i) {
                auto xy = all.coord(col + 9 * i);
                noc_async_write<bytes>(src, get_noc_addr(xy & 255, xy >> 8, target), bytes);
            }
        }
    }
    grid.finish(worker, true, 72);
#endif
    stripe::stamp(13);
    if (worker >= 24) {
#ifdef INK_STRIPE_KV_SEND
        const unsigned begin = worker < 48 ? 52 : 61;
        const unsigned n = worker < 48 ? 9 : 11;
        for (unsigned i = 0; i < n; ++i) {
            auto xy = all.coord(begin + (i + worker) % n);
            noc_async_write<bytes>(src, get_noc_addr(xy & 255, xy >> 8, dst), bytes);
        }
#else
        cast_full(grid, 1 + worker / 24, src, dst, false);
#endif
    }
#ifdef INK_STRIPE_QUERY_ROWS
    if (worker < 54) {
        for (unsigned stripe = col; stripe < 24; stripe += 9) {
            cast_full(grid, 1, temp + stripe * bytes, base + stripe * bytes, true);
        }
    }
#else
    else {
        cast_full(grid, 1, src, dst, false);
    }
#endif
    grid.finish(worker, true, 72);
    stripe::stamp(14);
    result.pop_front(3);
    stripe::stamp(15);
    landing.push_back(72);
}
}  // namespace ink::decoder
