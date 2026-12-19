// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "layout.hpp"
#if defined(INK_MOE_FOLD_COOP) && INK_MOE_FOLD_COOP == 3
#include "expansion.hpp"
#endif

namespace ink::moe::prefill::resident {
#ifdef INK_MOE_DISJOINT
// Each partition's tokens are ordered by routing worker and local row.
// Their packed addresses retain this order. The two-way merge checks
// whether the following expert needs any partial from the current tile.
inline bool disjoint(const volatile tt_l1_ptr Compact* plan, uint32_t a, uint32_t b) {
    const uint32_t an = plan->length[a], bn = plan->length[b];
    const auto* x = plan->token[a];
    const auto* y = plan->token[b];
    if (x[an - 1] < y[0] || y[bn - 1] < x[0]) {
        return true;
    }
    uint32_t i = 0;
    uint32_t j = 0;
    while (i < an && j < bn) {
        const uint32_t left = x[i], right = y[j];
        if (left == right) {
            return false;
        }
        i += left < right;
        j += right < left;
    }
    return true;
}
#endif

template <typename Pair, typename Down, typename Mark>
inline void read(uint32_t worker, const Pair& pair, const Down& down, DataflowBuffer& factors, Mark mark) {
    const Noc noc;
    Semaphore<> epoch(6);
    epoch.wait_min(3);
    const auto* plan = reinterpret_cast<volatile tt_l1_ptr Compact*>(DataflowBuffer(54).get_read_ptr());
    const uint32_t waves = plan->waves;
#ifdef INK_MOE_FOLD_COLUMNS
    const ColumnSpan span{worker};
#endif
#if defined(INK_MOE_FOLD_COLUMNS) || defined(INK_MOE_FOLD_WORK)
    const unsigned start = plan->pad[19];
#elif defined(INK_MOE_BALANCE) || defined(INK_MOE_W13_ROWS)
    const uint32_t start = plan->pad[worker / 9];
#else
    const uint32_t start = worker / 9 * waves;
#endif
    const uint32_t part = worker % 3;
    const uint32_t count = plan->count[part];
    const auto f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(factors.get_write_ptr());
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t e = plan->expert[start + wave_index(i, worker, waves)];
        f[2 * i] = f[512 + 2 * e];
        f[2 * i + 1] = f[513 + 2 * e];
        f[factors_flags + i] =
            (i + 1 == waves || e != plan->expert[start + wave_index(i + 1, worker, waves)]) ? 256u : 0u;
#ifdef INK_MOE_FOLD
        f[factors_flags + i] = f[factors_flags + i] | plan->length[start + wave_index(i, worker, waves)];
#endif
    }
    auto expert = [&](uint32_t j) { return plan->expert[plan->list[part][j]]; };
    for (uint32_t g = 0; g < count; g += 4) {
        uint32_t mask = 0;
        for (uint32_t j = g; j < g + 4 && j < count; ++j) {
            if (j + 1 == count || expert(j) != expert(j + 1)) {
                mask |= 1u << (j - g);
#ifdef INK_MOE_DISJOINT
                if (j % 2 == 0 && j + 1 < count && disjoint(plan, plan->list[part][j], plan->list[part][j + 1])) {
                    mask |= 16u << (j - g);
                }
#endif
            }
        }
        f[flags_base + g / 4] = mask;
    }
    factors.push_back(1);
#if defined(INK_MOE_FOLD_COOP) && INK_MOE_FOLD_COOP == 3
    unsigned triples = 0;
#endif
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t b = start + wave_index(i, worker, waves);
        const uint32_t e = plan->expert[b];
        mark(16 + 6 * i);
        if (i == 0 || e != plan->expert[start + wave_index(i - 1, worker, waves)]) {
#ifdef INK_MOE_FOLD_COLUMNS
            DataflowBuffer a(1), b2(57);
            for (unsigned k = 0; k < 72; k += 8) {
                a.reserve_back(16);
                if (span.columns() == 2) {
                    b2.reserve_back(16);
                }
                for (unsigned stripe = 0; stripe < span.columns(); ++stripe) {
                    const unsigned base = (e * 9 + span.column() + stripe) * 144;
                    auto& dest = stripe ? b2 : a;
                    for (unsigned c = 0; c < 2; ++c) {
                        for (unsigned j = 0; j < 8; ++j) {
                            noc.async_read(
                                pair,
                                dest,
                                2048,
                                {.page_id = base + c * 72 + k + j},
                                {.offset_bytes = (2 * j + c) * 2048});
                        }
                    }
                }
                noc.async_read_barrier();
                a.push_back(16);
                if (span.columns() == 2) {
                    b2.push_back(16);
                }
            }
#elif defined(INK_MOE_W13_COLUMNS)
            // Keep the DRAM layout. Interleave gate and up pairs in CB1
            // so the two-column product can reuse each input tile.
            const uint32_t base = (e * 9 + worker % 9) * 144;
            DataflowBuffer pair_weights(1);
            for (uint32_t k = 0; k < 72; k += 8) {
                pair_weights.reserve_back(16);
                for (uint32_t c = 0; c < 2; ++c) {
                    for (uint32_t j = 0; j < 8; ++j) {
                        noc.async_read(
                            pair,
                            pair_weights,
                            2048,
                            {.page_id = base + c * 72 + k + j},
                            {.offset_bytes = (2 * j + c) * 2048});
                    }
                }
                noc.async_read_barrier();
                pair_weights.push_back(16);
            }
#else
            ink::stream<1, 144, 16>(pair, (e * 9 + worker % 9) * 144);
#endif
        }
#if defined(INK_MOE_SPLIT_X) && !defined(INK_MOE_FOLD_GRID) && !defined(INK_MOE_W13_ROWS)
        else {
            Semaphore<>(3).wait_min(i + 1);
            DataflowBuffer raw(7);
            // Worker arguments 7..114 are the same validated coordinates as on the writer.
            const uint32_t cache = DataflowBuffer(6).get_write_ptr();
            [[maybe_unused]] const uint32_t rows = get_arg_val<uint32_t>(5);
#ifdef INK_MOE_ROUTER_PAIR
            constexpr uint32_t half = 0;
#elif defined(INK_MOE_SHORT_COLUMNS)
            // Each active column owner has published just one half
            // of CB7 during routing. Both DM cores must agree which
            // half holds the next pair of 16-row activation terms.
            const uint32_t half = (worker / router_parts) * router_rows < rows ? 1 : 0;
#else
            const uint32_t half = 32 * worker < rows && 32 * worker + 16 >= rows ? 1 : 0;
#endif
            const uint32_t offset = ((i + half) % 2) * 72 * 2048;
            const uint32_t n = plan->length[b];
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t index = (j + worker + 8) % n;
                const uint32_t token = unpack_token(plan->token[b][index], (rows + 31) / 32);
                const uint32_t src = cache + token / workers * 9216;
                const uint32_t xy = get_arg_val<uint32_t>(7 + token % workers);
                noc.async_read(
                    UnicastEndpoint{},
                    raw,
                    4608,
                    {.noc_x = xy & 255, .noc_y = xy >> 8, .addr = src + 4608},
                    {.offset_bytes = offset + (16 + index) * 4608});
            }
            noc.async_read_barrier();
            Semaphore<>(4).set(i + 1);
        }
#endif
#if defined(INK_MOE_FOLD_COOP) && INK_MOE_FOLD_COOP == 3
        // The first semaphore hands over an already reserved slot.
        // Fill its final 24 pages using the same three-slot rotation
        // as BRISC. The completed write precedes publication to UNPACK.
        const auto source = DataflowBuffer(59).get_write_ptr() + 48 * 64;
        const auto destination = DataflowBuffer(57).get_write_ptr();
        const auto n = plan->length[b];
        unsigned first = 0;
        do {
            const unsigned slot = triples % 3;
            Semaphore<>(3).wait_min(++triples);
            expand_rows<false, 24>(source, destination + (slot * 48 + 24) * 2048, first, n);
            Semaphore<>(4).set(triples);
            first += 3;
        } while (first < n);
#endif
        mark(17 + 6 * i);
    }
    mark(8);
    epoch.wait_min(4);
    DataflowBuffer weights(48);
#ifdef INK_MOE_SHARE_W2
    const uint32_t base_addr = weights.get_write_ptr();
    const auto coord = [worker](uint32_t p) { return get_arg_val<uint32_t>(7 + worker / 3 * 3 + p); };
    uint32_t requests[3] = {};
    uint32_t served = 0;
#endif
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t e = expert(j);
        if (j > 0 && e == expert(j - 1)) {
            continue;
        }
        // Interleave the two output columns so a single block matmul
        // retains the same K order as two independent projections.
        const uint32_t base = (e * 72 + (worker / 3) * 2) * 9;
        weights.reserve_back(18);
#ifdef INK_MOE_SHARE_W2
        const uint32_t targets = plan->destinations[e];
        const uint32_t owner = targets >> 24;
        if (owner != part) {
            // Only signal after reserving the destination. A receiver
            // never posts a second request until its first one is served.
            const auto xy = coord(owner);
            Semaphore<>(part).up(noc, xy & 255, xy >> 8, 1);
            Semaphore<>(5).wait_min(++served);
            weights.push_back(18);
            continue;
        }
#endif
        for (uint32_t k = 0; k < 9; ++k) {
            for (uint32_t c = 0; c < 2; ++c) {
                noc.async_read(
                    down, weights, 2048, {.page_id = base + 9 * c + k}, {.offset_bytes = (2 * k + c) * 2048});
            }
        }
        noc.async_read_barrier();
#ifdef INK_MOE_SHARE_W2
        // Distinct arrival counters allow a partition to skip an expert
        // without the following expert's request releasing this one.
        for (uint32_t p = 0; p < 3; ++p) {
            const uint32_t slot = (targets >> (8 * p)) & 255;
            if (p != part && slot) {
                Semaphore<>(p).wait_min(++requests[p]);
                const uint32_t xy = coord(p);
                noc.async_write(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    18 * 2048,
                    {.addr = weights.get_write_ptr()},
                    {.noc_x = xy & 255, .noc_y = xy >> 8, .addr = base_addr + (slot & 127) * 2048});
            }
        }
        noc.async_write_barrier();
        for (uint32_t p = 0; p < 3; ++p) {
            if (p != part && (targets & (128u << (8 * p)))) {
                const uint32_t xy = coord(p);
                Semaphore<>(5).up(noc, xy & 255, xy >> 8, 1);
            }
        }
#endif
        weights.push_back(18);
    }
#ifdef INK_MOE_SHARE_W2
    noc.async_atomic_barrier();
#endif
    mark(11);
}
}  // namespace ink::moe::prefill::resident
