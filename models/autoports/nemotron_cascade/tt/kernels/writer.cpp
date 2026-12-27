// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "fabric.hpp"
#include "profile.hpp"
#include "tp_partial.hpp"
#include "attention_query.hpp"
#if defined(DECODE_RING) || SIX_SLICES == 3
#include "redistribute.hpp"
#endif

#ifdef MAMBA_WIDE
#include "mamba_wide_writer.hpp"
#elif defined(MAMBA)
#include "mamba_writer.hpp"
#elif defined(ATTENTION)
#include "attention_writer.hpp"
#endif

#ifndef POST_ONLY
// CB50 and CB6 each start at offset zero for the first activation exchange.
// All workers observe the producer's payload before any wrap can occur.
inline void pull(uint32_t worker, uint32_t source, uint32_t target) {
#if EXPERT_ROWS == 8
    // B1 faces are read from ordinary 16-row packed pages. The
    // destination CB descriptor places its second face after eight rows.
    static_assert(BATCH_SIZE == 1);
    const auto peer = peer_addr(worker, source);
    noc_async_read_one_packet(peer, target, 32);
    noc_async_read_one_packet(peer + 512, target + 256, 32);
#elif BATCH_SIZE > 16 || defined(PROJECTION_ONLY)
    noc_async_read(peer_addr(worker, source), target, 2048);
#elif BATCH_SIZE == 16
    noc_async_read(peer_addr(worker, source), target, 1024);
#elif PAIR_READ == 1 || PAIR_READ == 3
    const auto peer = peer_addr(worker, source);
    noc_async_read_one_packet(peer, target, 32);
    noc_async_read_one_packet(peer + 512, target + 512, 32);
#elif PAIR_READ == 2 || PAIR_READ == 4
    noc_async_read_one_packet_set_state(peer_addr(worker, source), 32);
    noc_async_read_one_packet_with_state(source, target);
    noc_async_read_one_packet_with_state(source + 512, target + 512);
#else
    noc_async_read(peer_addr(worker, source), target, 32 * BATCH_SIZE);
    noc_async_read(peer_addr(worker, source + 512), target + 512, 32 * BATCH_SIZE);
#endif
}

#ifdef GQA_GATHER
#include "attention_collect.hpp"
#endif

template <uint32_t source, uint32_t active, uint32_t target>
inline void collect(uint32_t core) {
    cb_reserve_back(target, active);
    if (core < active) {
        cb_wait_front(source, 1);
    }
    barrier(core);
    const uint32_t base = get_read_ptr(source);
    const uint32_t dest = get_write_ptr(target);
#ifdef DECODE_RING
#ifdef ROUTE_UNION
    relay_tiles<false, true, 1024>(core, active, base, dest);
#else
    relay_tiles<false>(core, active, base, dest);
#endif
#else
#if PAIR_READ >= 3
    // Rotate by a group of four. One wrap decision per group, constant offsets within it.
    constexpr uint32_t stop = active / 4 * 4;
    uint32_t first = (core % (stop / 4)) * 4;
    for (uint32_t i = 0; i < stop; i += 4) {
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; j++) {
            pull(first + j, base, dest + (first + j) * 2048);
        }
        first = first + 4 == stop ? 0 : first + 4;
    }
    for (uint32_t i = stop; i < active; ++i) {
        pull(i, base, dest + i * 2048);
    }
#else
#ifdef DECODE_CUT
    if (!(get_arg_val<uint32_t>(19) & 32))
#endif
        for (uint32_t i = 0; i < active; ++i) {
            uint32_t peer = (i + core) % active;
            pull(peer, base, dest + peer * 2048);
        }
#endif
    noc_async_read_barrier();
#endif
#ifdef EARLY_COLLECT
    // Normalized columns occupy CB50 throughout the entire program.
    // No writer will reuse them while a peer is still reading.
    if constexpr (source != 50)
#endif
    {
        barrier(core);
    }
    if (core < active) {
        cb_pop_front(source, 1);
    }
    cb_push_back(target, active);
}

#ifdef MOE
inline void pull_experts(uint32_t core, uint32_t base, uint32_t group, bool separate = false) {
    barrier(core);
    if (core < 84) {
#if PAIR_READ >= 3 && defined(EARLY_SHARED)
        // The shared and routed columns
        // have affine source and destination addresses within each set.
        const auto dst = get_write_ptr(5);
        uint32_t block = core % 12;
        for (uint32_t i = 0; i < 12; i++) {
            auto src = base + (block < 3 ? 2048 : 0);
            auto first = (block < 9 ? block : block - 9) * 10;
#pragma GCC unroll 2
            for (uint32_t j = 0; j < 10; ++j) {
                pull(first + j, src, dst + (block * 10 + j) * 2048);
            }
            block = block == 11 ? 0 : block + 1;
        }
#else
#ifdef DECODE_CUT
        if (!(get_arg_val<uint32_t>(19) & 64))
#endif
            for (uint32_t i = 0; i < 120; i++) {
                uint32_t col = (i + core) % 120;
#ifdef EARLY_SHARED
                const uint32_t peer = col < 90 ? col : col - 90;
                const uint32_t offset = col < 30;
#else
            uint32_t peer = col % 100;
            uint32_t offset = (group * (peer < 20 ? 2 : 1) + col / 100 + (separate ? group : 0)) % 8;
#endif
                pull(peer, base + offset * 2048, get_write_ptr(5) + col * 2048);
#if defined(WIDE_EXPERT) && defined(EARLY_SHARED)
                // The up/activation barrier above retires the second
                // normalized copy before replacing it with gated lows.
                pull(peer, get_read_ptr(56) + offset * 2048, get_read_ptr(60) + col * 2048);
#endif
            }
#endif
        noc_async_read_barrier();
    }
    // In B1 the two up tiles and final down output occupy distinct
    // CB6 slots for the whole program. Union waves reuse their storage.
#if !defined(EARLY_COLLECT) || !defined(EARLY_SHARED)
    barrier(core);
#endif
}
#endif
#endif

#ifdef MOE
#include "moe_writer.hpp"
#endif

#ifdef TP_REDUCE
#include "collective_writer.hpp"
#endif
#ifdef GROUP_PROMPT
#include "moe_prompt_writer.hpp"
#ifdef LONG_PROMPT
#include "moe_long_writer.hpp"
#endif
#endif
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
#ifdef GROUP_PROMPT
#ifdef LONG_PROMPT
    long_writer(core);
#else
    prompt_writer(core);
#endif
    return;
#endif
    stamp(0);
#ifdef POST_ONLY
    constexpr uint32_t width = 84;
#else
    const uint32_t base = get_read_ptr(6);
#ifdef FOLDED_INPUT
    stamp(1);
#else
#ifdef PACK_RMS
    // Four-row alignment preserves the SFPU lane of each partial.
    constexpr uint32_t rms_stride = 256 * ((BATCH_SIZE + 3) / 4);
#else
    constexpr uint32_t rms_stride = 4096;
#endif
    cb_reserve_back(7, 12);
    if (core < 12) {
        cb_wait_front(33, 1);
#ifdef RMS_MULTICAST
        // CB7 starts at the same offset on every worker. Each producer
        // writes one disjoint RMS stripe, including its local copy.
        exchange(core, get_read_ptr(33), get_write_ptr(7) + core * rms_stride, BATCH_SIZE * 64);
#endif
    }
    barrier(core);
    if (core < 84) {
#ifndef RMS_MULTICAST
#if defined(PROJECTION_ONLY) || BATCH_SIZE > 16
        constexpr uint32_t bytes = 4096;
#else
        constexpr uint32_t bytes = BATCH_SIZE * 64;
#endif
        for (uint32_t i = 0; i < 12; i++) {
            noc_async_read(peer_addr(i, get_read_ptr(33)), get_write_ptr(7) + i * rms_stride, bytes);
        }
        noc_async_read_barrier();
#endif
        if (core < 12) {
            cb_pop_front(33, 1);
        }
    }
    cb_push_back(7, 12);
    stamp(1);
#if SHARED_IO == 1 || SHARED_IO == 2 || SHARED_IO == 4
    if (core >= 30 && core < 84) {
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
    }
#endif
#if SHARED_IO >= 3
    if (core < 84) {
        const InterleavedAddrGen<true> shared_down = {
            .bank_base_address = get_arg_val<uint32_t>(17), .page_size = expert_down_bytes};
        cb_reserve_back(54, 15);
        for (uint32_t k = 0; k < 15; k++) {
            noc_async_read_page(129 * 1260 + k * 84 + core, shared_down, get_write_ptr(54) + k * expert_down_bytes);
        }
    }
#endif
#ifdef DUAL_INPUT_K
    // Use this processor's NoC while the math core applies the scale.
    // The peer-pull collector drains outstanding reads before releasing CB2.
    if (core < WIDTH) {
        const InterleavedAddrGen<true> w = {.bank_base_address = get_arg_val<uint32_t>(3), .page_size = 2048};
#ifdef DECODE_PAIR_UP
        constexpr uint32_t depth = 168;
#else
        constexpr uint32_t depth = 84;
#endif
        cb_reserve_back(53, DUAL_INPUT_K);
        for (uint32_t i = 0; i < DUAL_INPUT_K; ++i) {
            noc_async_read_page((depth - DUAL_INPUT_K + i) * WIDTH + core, w, get_write_ptr(53) + 2048 * i);
        }
    }
#endif
#ifdef WIDE_GATHER
    gather_normalized(core);
#elif GQA_GATHER & 1
    cascade_attention::collect_both(core);
#else
#if UNION_RING & 1
    cb_reserve_back(2, 84);
    cb_reserve_back(60, 84);
    if (core < 84) {
        cb_wait_front(50, 1);
    }
    barrier(core);
    relay_tiles<false, true, 1024, true>(
        core, 84, get_read_ptr(50), get_write_ptr(2), 100, get_read_ptr(61), false, get_write_ptr(60));
    cb_push_back(60, 84);
    cb_push_back(2, 84);
    barrier(core);
    if (core < 84) {
        cb_pop_front(50, 1);
    }
#elif defined(GATE_PREFETCH)
    // Both planes are published by CB50. Read the gate workers'
    // operands in small prefixes while the up workers take a full
    // rotated set. CB50/61 stay live until all readers finish.
    if (core < 84) {
        cb_wait_front(50, 1);
    }
    barrier(core);
    {
#ifdef ROUTE_UNION
        const bool router = core < 4;
#else
        const bool router = core >= 96;
#endif
        const uint32_t chunk = router ? GATE_PREFETCH : 84;
        const auto base = get_read_ptr(50);
        const auto low = get_read_ptr(61);
        for (uint32_t start = 0; start < 84; start += chunk) {
            cb_reserve_back(2, chunk);
            cb_reserve_back(60, chunk);
            const auto first = get_write_ptr(2);
            const auto second = get_write_ptr(60);
            for (uint32_t j = 0; j < chunk; ++j) {
                const auto offset = router ? j : (j + core) % 84;
#ifdef ROUTE_UNION
                pull(start + offset, base, first + offset * 2048);
                pull(start + offset, low, second + offset * 2048);
#else
                const auto peer = peer_addr(start + offset, base);
                const auto lpeer = peer_addr(start + offset, low);
                const auto dest = first + offset * 2048;
                const auto tail = second + offset * 2048;
#if EXPERT_ROWS == 8
                constexpr uint32_t face = 256;
#else
                constexpr uint32_t face = 512;
#endif
                noc_async_read_one_packet(peer, dest, 32);
                noc_async_read_one_packet(peer + 512, dest + face, 32);
                noc_async_read_one_packet(lpeer, tail, 32);
                noc_async_read_one_packet(lpeer + 512, tail + face, 32);
#endif
            }
            noc_async_read_barrier();
            cb_push_back(60, chunk);
            cb_push_back(2, chunk);
        }
        if (core < 84) {
            cb_pop_front(50, 1);
        }
    }
#else
    collect<50, 84, 2>(core);
#if defined(MAMBA_WIDE) || defined(WIDE_PROJECTION) || defined(SPLIT_QKV)
    collect<61, 84, 60>(core);
#endif
#endif
#if defined(ROUTER_LO) && !defined(GATE_PREFETCH) && !(UNION_RING & 1)
    // CB50 publishes both halves before the collector barrier. The
    // second source is never reused for another row in decode.
#ifdef WIDE_EXPERT
    {
#elif defined(EARLY_SHARED)
    if (core >= 96) {
#else
    if (core < 4) {
#endif
        cb_reserve_back(60, 84);
        const uint32_t src = get_read_ptr(61);
        const uint32_t dst = get_write_ptr(60);
        for (uint32_t k = 0; k < 84; ++k) {
            const uint32_t peer = (k + core) % 84;
            pull(peer, src, dst + peer * 2048);
        }
        noc_async_read_barrier();
        cb_push_back(60, 84);
    }
#endif
#endif
#if SHARED_IO >= 3
    // The unconditional NoC read barrier in collect also retires CB54.
    if (core < 84) {
        cb_push_back(54, 15);
    }
#endif
#ifdef DUAL_INPUT_K
    if (core < WIDTH) {
#ifdef DECODE_RING
        // The optional relay uses writes only. Explicitly retire the
        // independent weight stream before the math core sees its tail.
        noc_async_read_barrier();
#endif
        cb_push_back(53, DUAL_INPUT_K);
    }
#endif
#endif  // FOLDED_INPUT
    stamp(2);
#ifdef MOE
    expert_exchange(core, base);
    constexpr uint32_t width = 84;
#else
#if !defined(PROJECTION_ONLY) && !defined(LM_HEAD)
#ifdef MAMBA
    mamba_collect(core, base);
#else
#if GQA_GATHER & 2
    cascade_attention::collect_direct(core);
#elif defined(SPLIT_QUERY)
    // Split columns publish two components at CB6 slots 0 and 1.
    // Retire normalized CB2 before aliasing it.
    cb_reserve_back(4, cascade_query::stride);
    const uint32_t local_count = core < cascade_query::low_columns ? 2 : 1;
    if (core < WIDTH) {
        cb_wait_front(6, local_count);
    }
    barrier(core);
    for (uint32_t i = 0; i < cascade_query::stride; ++i) {
        const uint32_t column = (i + core) % cascade_query::stride;
        const bool low = column >= WIDTH;
        pull(low ? column - WIDTH : column, get_read_ptr(6) + (low ? 2048 : 0), get_write_ptr(4) + column * 2048);
    }
    noc_async_read_barrier();
    barrier(core);
    if (core < WIDTH) {
        cb_pop_front(6, local_count);
    }
    cb_push_back(4, cascade_query::stride);
#else
    collect<6, WIDTH, 4>(core);
#endif
#endif
    stamp(3);
    mixer(core);
    stamp(4);
    constexpr uint32_t width = 84;
#else
    constexpr uint32_t width = WIDTH;
#endif
#endif
#endif
#ifndef LM_HEAD
    if (core < width) {
        cb_wait_front(partial_cb, 1);
        stamp(7);
    }
#endif
#ifdef TP_REDUCE
    collective_write(core);
    stamp(8);
#endif
#ifdef WIDE_PROJECTION
    constexpr uint32_t result = 6, bytes_per_tile = 4096;
#elif defined(FP32_OUTPUT)
    constexpr uint32_t result = 52, bytes_per_tile = 4096;
#else
    constexpr uint32_t result = 6, bytes_per_tile = 2048;
#endif
#ifdef LM_HEAD
    const auto workers = get_arg_val<uint32_t>(16);
#else
    constexpr uint32_t workers = 100;
#endif
    for (uint32_t col = core; core < workers && col < width; col += workers) {
        const InterleavedAddrGen<true> dst = {
            .bank_base_address = get_arg_val<uint32_t>(5), .page_size = bytes_per_tile};
#if defined(PROJECTION_ONLY) && defined(SPLIT_QUERY)
        const uint32_t count = col < cascade_query::low_columns ? 2 : 1;
        cb_wait_front(result, count);
        if (col < cascade_query::low_columns) {
            noc_async_write_page(col + WIDTH, dst, get_read_ptr(result) + 2048);
        }
#else
        constexpr uint32_t count = 1;
        cb_wait_front(result, count);
#endif
#if defined(WRITE_RESIDUAL_L1)
        // Pack wrote the local residual directly. Fan out one copy to
        // this column's RMS stripe on workers 0..11 in the next program.
        const uint32_t src = get_read_ptr(result);
        const auto stripe = peer_addr(col / 7, src + 4096 * (1 + col % 7));
#if WRITE_RESIDUAL_L1 == 2
        noc_async_write(src, stripe, 4096);
#elif BATCH_SIZE == 16
        noc_async_write(src, stripe, 2048);
#else
        noc_async_write(src, stripe, 64 * BATCH_SIZE);
        noc_async_write(src + 1024, stripe + 1024, 64 * BATCH_SIZE);
#endif
#elif COMPACT_IO == 3 && defined(TP_REDUCE) && defined(FP32_OUTPUT)
        const auto addr = dst.get_noc_addr(col);
        noc_async_write(get_read_ptr(result), addr, 64);
        noc_async_write(get_read_ptr(result) + 1024, addr + 1024, 64);
#else
        noc_async_write_page(col, dst, get_read_ptr(result));
#endif
        noc_async_write_barrier();
        cb_pop_front(result, count);
    }
    stamp(9);
    flush_stamps(core);
}
