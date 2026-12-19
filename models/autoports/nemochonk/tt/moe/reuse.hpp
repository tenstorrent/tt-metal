// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef NEMO_SHARE_SCALE
#include "scale_read.hpp"
#endif
inline void clear_directory() {
    auto dir = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(9));
    for (uint32_t e = 0; e < 512; ++e) {
        dir[e] = 0;
    }
}

#ifdef NEMO_BATCH_LEAD
// Mirror the ordinary cold reads, sourcing the IDs before the route
// records arrive. Preserve the original control loop and code generation.
template <uint32_t kt, typename GetId>
inline void prime_columns(uint32_t bank, uint32_t r, uint32_t initial, GetId get_id) {
    static_assert(NEMO_BANK_MODE == 1);
    constexpr uint32_t step = 8, residual = 8, slots = NEMO_CACHE_DEPTH;
    const auto base = get_write_ptr(3);
    const auto low = get_write_ptr(14);
    for (uint32_t j = 0; j < initial; ++j) {
        const auto id = get_id(j);
        const auto src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(5 + batch + id / 64));
        const auto stripe = src + 96 * (id % 64) * 896;
        const auto index = slots - 1 - j;
        for (uint32_t k = 0; k < kt; k += step) {
            noc_async_read_one_packet(stripe + (r * kt + k) * 576, base + (index * kt + k) * 576, step * 576);
        }
        for (uint32_t k = 0; k < kt; k += residual) {
            noc_async_read_one_packet(
                stripe + 96 * 576 + (r * kt + k) * 320, low + (index * kt + k) * 320, residual * 320);
        }
    }
}
#endif

// One worker owns a single output stripe. Store the current stripe directly
// in an unused slot, and let UNPACK use an index from a small credit FIFO.
// The DMA and matmul orders are identical to the no-reuse stream.
template <uint32_t kt, uint32_t n>
void cache_columns(uint32_t bank, uint32_t r, volatile tt_l1_ptr uint32_t* ids, Timeline<28, role>& tape) {
    constexpr uint32_t span = 10 * batch, ahead = NEMO_CREDITS;
#ifdef NEMO_FARTHEST
    // Every slot can cache a stripe. A last use returns its slot
    // only after the corresponding UNPACK credit has retired.
    constexpr uint32_t slots = NEMO_CACHE_DEPTH;
    static_assert(span + ahead < 256 && slots > ahead);
    uint32_t future[slots];
#else
    constexpr uint32_t slots = NEMO_CACHE_DEPTH - ahead;
#endif
    static_assert(slots > 0 && slots < 256);
#ifdef NEMO_SPLIT_EXPERT
    static_assert(NEMO_BANK_MODE < 2);
    const uint32_t low = get_write_ptr(14);
    // Odd modes send each plane in the largest packets that divide
    // a stripe. Even/odd pairs rotate W2 against W1 by the same amount.
    constexpr uint32_t normal = 4 * (1 + NEMO_BANK_MODE);
#if NEMO_PLANE_READS >= 2
    const uint32_t vc = (bank + r + (routed ? 0 : NEMO_PLANE_READS / 2 - 1)) & 3;
    noc_async_read_one_packet_set_state<true>(get_noc_addr_from_bank_id<true>(bank, 0), 576 * normal, vc);
#endif
#if NEMO_PLANE_READS & 1
    constexpr uint32_t step = kt == 24 ? 24 : 16, residual = kt;
#else
    constexpr uint32_t step = normal, residual = normal;
#endif
    static_assert(kt % step == 0 && kt % residual == 0);
    static_assert(step * 576 <= 16384 && residual * 320 <= 16384);
#else
    constexpr uint32_t bytes = kt * 1088;
    // Modes 0/1 use dynamic VCs. Higher pairs set the relative W2 VC.
    constexpr uint32_t packet = 4352 * (1 + (NEMO_BANK_MODE & 1));
    static_assert(bytes % packet == 0);
#if NEMO_BANK_MODE >= 2
    const uint32_t vc = (bank + r + (routed ? 0 : NEMO_BANK_MODE / 2 - 1)) % 4;
    noc_async_read_one_packet_set_state<true>(get_noc_addr_from_bank_id<true>(bank, 0), packet, vc);
#endif
#endif
    const uint32_t base = get_write_ptr(3);
    // Low 8 bits of the directory hold the current slot plus one. Use
    // high bits for the backwards scan so every slot starts empty.
    auto dir = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(9));
    auto gap = dir + 512;
    tape.mark(11);
#ifdef NEMO_PRIME_CACHE
    static_assert(batch == 16 && ahead == 3 && NEMO_FARTHEST && NEMO_SPLIT_EXPERT);
    // An active top-ten starts with three distinct IDs. A masked row
    // repeats a zero. The empty cache takes misses from the top of the
    // free stack. Start exactly those reads during the next-use scan.
#if NEMO_BATCH_IDLE == 2
    uint32_t first = 0;
    while (first < batch && ids[first * 32] == ids[first * 32 + 1]) {
        ++first;
    }
    const uint32_t initial = first == batch ? 0 : ahead;
    const auto prime = ids + first * 32;
#else
    const uint32_t initial = ids[0] == ids[1] ? 1 : ahead;
    const auto prime = ids;
#endif
#ifndef NEMO_BATCH_LEAD
    for (uint32_t j = 0; j < initial; ++j) {
        const auto id = prime[j];
        const auto src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(5 + batch + id / 64));
        const auto stripe = src + 96 * (id % 64) * 896;
        const auto index = slots - 1 - j;
        static_assert(step == 8 && residual == 8);
        for (uint32_t k = 0; k < kt; k += step) {
            noc_async_read_one_packet(stripe + (r * kt + k) * 576, base + (index * kt + k) * 576, step * 576);
        }
        for (uint32_t k = 0; k < kt; k += residual) {
            noc_async_read_one_packet(
                stripe + 96 * 576 + (r * kt + k) * 320, low + (index * kt + k) * 320, residual * 320);
        }
    }
#endif
#else
    clear_directory();
#endif
#if NEMO_BATCH_IDLE == 2
    // Right-align the live ten-term rows in [0, span). Both passes skip
    // exactly the masked records. Indices in future[], pending[] and gap[]
    // must count published credits, never skipped rows.
    static_assert(batch == 16 && ahead == 3 && NEMO_FARTHEST && NEMO_SKIP_INACTIVE);
    uint32_t cursor = span;
    for (uint32_t u = batch; u != 0; --u) {
        const auto row = ids + (u - 1) * 32;
        if (row[0] == row[1]) {
            continue;
        }
        for (uint32_t e = 10; e != 0; --e) {
            const uint32_t id = row[e - 1];
            const uint32_t next = dir[id] >> 8;
            gap[cursor - 1] = next ? next - cursor : 9999;
            dir[id] = cursor << 8;
            --cursor;
        }
    }
#else
    for (uint32_t i = span; i != 0; --i) {
        uint32_t pos = i - 1;
        uint32_t id = ids[(pos / 10) * 32 + pos % 10];
        uint32_t next = dir[id] >> 8;
        gap[pos] = next ? next - i : 9999;
        dir[id] = i << 8;
    }
#endif
    uint32_t free_slots[slots];
    uint32_t pending[ahead] = {};
    for (uint32_t j = 0; j < slots; ++j) {
        free_slots[j] = j + 1;
    }
    uint32_t available = slots;
#ifdef NEMO_PRIME_CACHE
    // The scan left low tag bytes clear. The original hit path handles
    // next-use and retirement on all primed credits.
    noc_async_read_barrier();
    for (uint32_t j = 0; j < initial; ++j) {
        dir[prime[j]] = free_slots[--available];
    }
#endif
    tape.mark(12);
    auto publish = [&](uint32_t index) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(8)) = index * kt;
        asm volatile("fence" ::: "memory");
        cb_push_back(8, 1);
    };
#ifdef NEMO_TAGGED_EXPERT
    // The head credit names a stripe that may still be in flight.
    // A hit follows the same FIFO and cannot overtake its original load.
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    uint32_t previous = 0, slot = 0;
    auto retire = [&]() {
        if (previous) {
            noc_async_read_barrier_with_trid(previous);
#ifdef NEMO_SHARE_SCALE
            scale_read::restore<kt>(base + slot * kt * 576, low + slot * kt * 320);
#endif
        }
        publish(slot);
    };
#endif
    for (uint32_t u = 0; u < batch; ++u) {
#if NEMO_BATCH_IDLE == 2
        if (ids[u * 32] == ids[u * 32 + 1]) {
            tape.mark(3 + u / 2);
            continue;
        }
#endif
        for (uint32_t e = 0; e < 10; ++e) {
#if NEMO_BATCH_IDLE == 2
            const uint32_t i = cursor++;
#else
            const uint32_t i = u * 10 + e;
#endif
            const uint32_t credit = i % ahead;
            const uint32_t id = ids[u * 32 + e];
            // Reaching this point guarantees route i-ahead was fully
            // unpacked, so a retired cache entry may now be reused.
#ifdef NEMO_TAGGED_EXPERT
            cb_reserve_back(8, i ? 2 : 1);
            uint32_t transfer = 0;
#else
            cb_reserve_back(8, 1);
#endif
            if (pending[credit]) {
                free_slots[available++] = pending[credit];
                pending[credit] = 0;
            }
#ifdef NEMO_FARTHEST
            const uint32_t tag = dir[id] & 255;
            uint32_t index;
            if (tag) {
                index = tag - 1;
            } else if (available) {
                index = free_slots[--available] - 1;
            } else {
                // At most ahead-1 slots remain in the unpack queue.
                // With no free slots, all others have a future use.
                // Last read and next use are packed above the 9-bit ID.
                uint32_t best = 0;
                index = 0;
                for (uint32_t j = 0; j < slots; ++j) {
                    const uint32_t word = future[j];
                    if (word > best && ((word >> 9) & 255) <= i) {
                        best = word;
                        index = j;
                    }
                }
                dir[best & 511] = 0;
            }
            const uint32_t next = i + gap[i];
            if (next < span) {
                future[index] = (next << 17) | ((i + ahead) << 9) | id;
                dir[id] = index + 1;
            } else {
                future[index] = 0;
                dir[id] = 0;
                pending[credit] = index + 1;
            }
            if (!tag) {
#else
            const bool keep = gap[i] <= NEMO_REUSE;
            const uint32_t tag = dir[id] & 255;
            uint32_t index;
            if (tag) {
                index = tag - 1;
                if (!keep) {
                    pending[credit] = tag;
                    dir[id] = 0;
                }
            } else {
                if (keep && available) {
                    uint32_t alloc = free_slots[--available];
                    dir[id] = alloc;
                    index = alloc - 1;
                } else {
                    index = slots + credit;
                }
#endif
                uint64_t src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(5 + batch + id / 64));
#ifdef NEMO_SPLIT_EXPERT
                src += 96 * (id % 64) * 896;
#else
                src += (n * (id % 64) + r) * bytes;
#endif
#ifdef NEMO_HOT_STRIPE_PROBE
                if (i == 0) {
                    index = 0;
#endif

#ifdef NEMO_TAGGED_EXPERT
                    transfer = 1 + (i & 1);
                    noc_async_read_set_trid(transfer);
#endif
#ifdef NEMO_SHARE_SCALE
                    scale_read::issue<kt>(src, r, base + index * kt * 576, low + index * kt * 320);
#elif defined(NEMO_SPLIT_EXPERT)
                for (uint32_t j = 0; j < kt; j += step) {
                    noc_async_read_one_packet(src + (r * kt + j) * 576, base + (index * kt + j) * 576, step * 576);
                }
                for (uint32_t j = 0; j < kt; j += residual) {
                    noc_async_read_one_packet(
                        src + 96 * 576 + (r * kt + j) * 320, low + (index * kt + j) * 320, residual * 320);
                }
#else
                uint32_t dst = base + index * bytes;
                for (uint32_t j = 0; j < bytes; j += packet) {
#if NEMO_BANK_MODE >= 2
                    noc_async_read_one_packet_with_state<true, true>(static_cast<uint32_t>(src) + j, dst + j, vc);
#else
                    noc_async_read_one_packet(src + j, dst + j, packet);
#endif
                }
#endif
#ifndef NEMO_TAGGED_EXPERT
                    noc_async_read_barrier();
#ifdef NEMO_SHARE_SCALE
                    scale_read::restore<kt>(base + index * kt * 576, low + index * kt * 320);
#endif
#endif
#ifdef NEMO_HOT_STRIPE_PROBE
                }
#endif
            }
#ifdef NEMO_HOT_STRIPE_PROBE
            index = 0;
#endif
#ifdef NEMO_TAGGED_EXPERT
            if (i) {
                retire();
            }
            previous = transfer;
            slot = index;
#else
            publish(index);
#endif
        }
        tape.mark(3 + u / 2);
    }
#ifdef NEMO_TAGGED_EXPERT
    retire();
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
#endif
}
