// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_common.hpp"

#include "attention_dataflow.hpp"

namespace cascade_attention {

// The reader starts fetching K before the Q projection is complete.
// After publishing Q and the last KV row, the writer owns V on the other NoC.
// Both streams advance in leaf order with independent double buffers.
inline void stream_values(uint32_t core, uint32_t lane, uint32_t pages, uint32_t pos, uint32_t slots) {
    const InterleavedAddrGen<true> values = {.bank_base_address = get_arg_val<uint32_t>(17), .page_size = 2048};
#ifdef SPLIT_VALUE
    const InterleavedAddrGen<true> vlow = {.bank_base_address = get_arg_val<uint32_t>(19), .page_size = 2048};
#endif
    auto* map = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(30));
    for (uint32_t leaf = lane * span(pages, slots); leaf < stop(pages, lane, slots); ++leaf) {
        for (uint32_t page = leaf; page < pages; page += 96) {
            const uint32_t n = page == pages - 1 ? (pos % 128 + 1) : 128;
            cb_reserve_back(14, cascade_query::value_tiles);
            const uint32_t base = map[page] * 16;
            const uint32_t dst = get_write_ptr(14);
            for (uint32_t j = 0; j < 16; ++j) {
                const uint32_t i = tile_order<true>(j, core, true);
                const uint32_t tr = i / 4;
                if (n >= (tr + 1) * 32) {
                    noc_async_read_page(base + i, values, dst + i * 2048);
#ifdef SPLIT_VALUE
                    noc_async_read_page(base + i, vlow, dst + (16 + i) * 2048);
#endif
                } else {
                    const uint32_t rows = n > tr * 32 ? n - tr * 32 : 0;
                    read_tail(values, base + i, dst + i * 2048, rows);
#ifdef SPLIT_VALUE
                    read_tail(vlow, base + i, dst + (16 + i) * 2048, rows);
#endif
                }
            }
            noc_async_read_barrier();
            cb_push_back(14, cascade_query::value_tiles);
        }
    }
}

inline void clear_tiles(uint32_t base, uint32_t count) {
    constexpr uint32_t step = MEM_ZEROS_SIZE;
    for (uint32_t i = 0; i < count * 2048; i += step) {
        const uint32_t left = count * 2048 - i;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), base + i, left < step ? left : step);
    }
}

inline void append(uint32_t src, uint32_t addr, uint32_t row, uint32_t pos, uint32_t page) {
    const InterleavedAddrGen<true> cache = {.bank_base_address = addr, .page_size = 2048};
    for (uint32_t t = 0; t < 4; ++t) {
        const auto tile = page * 16 + (pos % 128) / 32 * 4 + t;
        for (uint32_t half = 0; half < 2; ++half) {
            noc_async_write(
                src + t * 2048 + half_row(row, half), cache.get_noc_addr(tile, half_row(pos % 32, half)), 32);
        }
    }
}

// For one child, count the consumed pages and the lower levels of its
// reduction tree. Each alternates state banks once. Both banks are
// exactly one state, so the reader pointers always return to their base.
inline uint32_t published_state(uint32_t pages, uint32_t child, uint32_t slots) {
    const uint32_t last = stop(pages, child, slots) - 1;
    uint32_t steps = 1 + (pages - 1 - last) / 96;
    for (uint32_t stride = 1; stride < span(pages, slots); stride *= 2) {
        steps += (last & stride) != 0;
    }
    for (uint32_t stride = 1; !(child & stride) && child + stride < workers(pages, slots); stride *= 2) {
        ++steps;
    }
    return steps % 2 ? 17 : 20;
}

inline void receive(uint32_t child, uint32_t state) {
    cb_reserve_back(23, 1);
    cb_reserve_back(24, 1);
    cb_reserve_back(25, 4);

    // A rank has eight query rows. Only the upper eight rows of each
    // face in the top half of the tile participate in later arithmetic.
    constexpr uint32_t live = 8 * 16 * sizeof(float);
    noc_async_read(peer_addr(child, get_read_ptr(state)), get_write_ptr(23), live);
    noc_async_read(peer_addr(child, get_read_ptr(state + 1)), get_write_ptr(24), live);

    noc_async_read_barrier();
    cb_push_back(23, 1);
    cb_push_back(24, 1);

    const uint32_t first = get_read_ptr(state + 2);
    const uint32_t target = get_write_ptr(25);
    for (uint32_t tile = 0; tile < 4; ++tile) {
        for (uint32_t face = 0; face < 2; ++face) {
            const auto offset = tile * 4096 + face * 1024;
            noc_async_read(peer_addr(child, first + offset), target + offset, live);
        }
    }
    noc_async_read_barrier();
    cb_push_back(25, 4);
}
}  // namespace cascade_attention

inline void mixer(uint32_t core) {
    using namespace cascade_attention;
#ifdef SPLIT_GQA_POST
    constexpr uint32_t planes = 2;
#else
    constexpr uint32_t planes = 1;
#endif
    cb_reserve_back(5, 32 * planes);
#if !(GQA_GATHER & 2)
    cb_wait_front(12, 1);
#endif
    auto* info = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(12));
    const uint32_t pos = info[0], last_page = info[1];
    const uint32_t row = adaptive ? info[2] : core / group;
    const uint32_t packed_lane = adaptive ? info[3] : 0;
    const uint32_t lane = adaptive ? packed_lane & 255u : core % group;
    const uint32_t slots = adaptive ? packed_lane >> 8 : group;
    const uint32_t pages = pages_for(pos), n = workers(pages, slots);
    const uint32_t ready = get_write_ptr(31);
    for (uint32_t i = 0; i < 7; ++i) {
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready + i * 32), 0);
    }
    const auto dst = get_write_ptr(5);
    if (lane == 0 && !n) {
        clear_tiles(get_write_ptr(28), 4 * planes);
    }
    if (lane < n) {
        const auto packed = get_read_ptr(4);
#if !(GQA_GATHER & 2)
        cb_reserve_back(11, cascade_query::tiles);
        const auto q = get_write_ptr(11);
        clear_tiles(q, cascade_query::tiles);
        noc_async_read_barrier();
        for (uint32_t h = 0; h < 8; ++h) {
            for (uint32_t t = 0; t < 4; ++t) {
                for (uint32_t half = 0; half < 2; ++half) {
                    noc_async_read(
                        get_noc_addr(packed + (h * 4 + t) * 2048 + half_row(row, half)),
                        q + t * 2048 + half_row(h, half),
                        32);
#ifdef SPLIT_QUERY
                    noc_async_read(
                        get_noc_addr(packed + (40 + h * 4 + t) * 2048 + half_row(row, half)),
                        q + (4 + t) * 2048 + half_row(h, half),
                        32);
#endif
                }
            }
        }
#endif
        if (lane == ((pages - 1) % 96) / span(pages, slots)) {
            append(packed + 32 * 2048, get_arg_val<uint32_t>(16), row, pos, last_page);
            append(packed + 36 * 2048, get_arg_val<uint32_t>(17), row, pos, last_page);
#ifdef SPLIT_KEY
            append(packed + 72 * 2048, get_arg_val<uint32_t>(18), row, pos, last_page);
#ifdef SPLIT_VALUE
            append(packed + 76 * 2048, get_arg_val<uint32_t>(19), row, pos, last_page);
#endif
#endif
#if GQA_B1_MOVE & 4
            // A same-NoC reader uses the local current row, excluding
            // it from DRAM. The barrier following clear_tiles then
            // retires the append while math begins. Preserve the
            // immediate fence for a second-NoC reader.
            if (split_kv(pages, slots))
#endif
            {
                noc_async_write_barrier();
            }
        }
        noc_async_read_barrier();
        cb_push_back(11, cascade_query::tiles);
    }
    // CB5 is only consumed after the complete online reduction. Launch
    // the first QK tile before spending local NoC cycles clearing padding.
    clear_tiles(dst, 32 * planes);
    noc_async_read_barrier();
    // Fence the local flag resets and destination clears before any remote
    // notifications. Each child publishes only once and then keeps its
    // state live in L1 through the closing barrier.
    barrier(core);
    stamp(10);
    if (lane < n) {
        if (split_kv(pages, slots)) {
            stream_values(core, lane, pages, pos, slots);
        }
        for (uint32_t stride = 1, level = 0; stride < n; stride *= 2, ++level) {
            const uint32_t signal = ready + level * 32;
            if (lane & stride) {
                cb_wait_front(29, 1);
                noc_semaphore_inc(peer_addr(core - stride, signal), 1);
                cb_pop_front(29, 1);
                break;
            }
            if (lane + stride < n) {
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(signal), 1);
                stamp(11 + level * 2);
                receive(core + stride, published_state(pages, lane + stride, slots));
                stamp(12 + level * 2);
            }
        }
        if (lane == 0) {
            cb_wait_front(28, 4 * planes);
            stamp(25);
        }
    }
    // Wait until all reader page-table accesses and reductions are done.
    // A solo request would serialize every consumer at one hot root. Send
    // eight 256-byte strips to the retired CB30 and transpose locally.
    barrier(core);
    stamp(26);
    if constexpr (BATCH_SIZE == 1) {
        const auto packed = get_write_ptr(30);
        if (core == 0) {
            const auto src = get_read_ptr(28);
            for (uint32_t t = 0; t < 4 * planes; ++t) {
                for (uint32_t half = 0; half < 2; ++half) {
                    exchange(core, src + t * 2048 + half * 512, packed + (t * 2 + half) * 256, 256);
                }
            }
        }
        barrier(core);
        if (core < 84) {
#if GQA_B1_MOVE & 8
            noc_async_read_one_packet_set_state(get_noc_addr(packed), 32);
#endif
            for (uint32_t h = 0; h < 8; ++h) {
                for (uint32_t t = 0; t < 4 * planes; ++t) {
                    const uint32_t target = h * 4 + t / planes + (t % planes) * 32;
                    for (uint32_t half = 0; half < 2; ++half) {
#if GQA_B1_MOVE & 8
                        noc_async_read_one_packet_with_state(
                            packed + (t * 2 + half) * 256 + h * 32, dst + target * 2048 + half * 512);
#else
                        noc_async_read(
                            get_noc_addr(packed + (t * 2 + half) * 256 + h * 32), dst + target * 2048 + half * 512, 32);
#endif
                    }
                }
            }
            noc_async_read_barrier();
        }
    } else {
        // Gather each contiguous sequence of half-rows once. The 64
        // producers own disjoint 16-column strips of CB5 on each output
        // worker. CB30's page table retired at the previous barrier.
        if (core < 64) {
            const uint32_t t = core / 2, half = core % 2;
            for (uint32_t p = 0; p < planes; ++p) {
                const uint32_t src = get_read_ptr(28) + ((t % 4) * planes + p) * 2048 + half_row(t / 4, half);
                const uint32_t strip = get_write_ptr(30) + p * 512;
                for (uint32_t i = 0; i < BATCH_SIZE; ++i) {
                    const uint32_t user = (i + core) % BATCH_SIZE;
                    const uint32_t origin = adaptive ? info[4 + user] : user * group;
                    noc_async_read(peer_addr(origin, src), strip + user * 32, 32);
                }
                noc_async_read_barrier();
                const uint32_t out = dst + (t + p * 32) * 2048 + half * 512;
                for (uint32_t i = 0; i < 84; ++i) {
                    noc_async_write(strip, peer_addr((i + core) % 84, out), BATCH_SIZE * 32);
                }
            }
        }
    }
    barrier(core);
    if (lane == 0 && n) {
        cb_pop_front(28, 4 * planes);
    }
    cb_pop_front(12, 1);
    cb_push_back(5, 32 * planes);
}
