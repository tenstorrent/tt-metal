// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// One router per row. Exchange disjoint dense 130-way gate vectors and
// membership bitsets. The root issues groups of six or eight unique expert slices.
inline void expert_exchange(uint32_t core, uint32_t base) {
#ifdef OMIT_PADDING
    // The selector scratch occupies the first 896 B. The final 128-byte
    // metadata record is stable until the sampler at the end of the step.
    const uint32_t meta = get_write_ptr(9) + 1024;
    if (core == 0) {
        const InterleavedAddrGen<true> record = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 128};
        noc_async_read_page(0, record, meta);
        // The following bias barrier completes both reads.
    }
#endif
#ifdef SPLIT_GATE
    if (core < BATCH_SIZE * 4) {
        const InterleavedAddrGen<true> bias = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 4096};
        noc_async_read_page(core % 4, bias, get_write_ptr(11));
        noc_async_read_barrier();
    }
#else
    if (core < BATCH_SIZE) {
        const InterleavedAddrGen<true> bias = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 4096};
        for (uint32_t i = 0; i < 4; i++) {
            noc_async_read_page(i, bias, get_write_ptr(11) + i * 4096);
        }
        noc_async_read_barrier();
    }
#endif
#ifdef UNION_SHARED
    cb_reserve_back(59, 30);
    auto publish_shared = [&]() {
        if (core >= shared_worker && core < shared_worker + 30) {
            cb_wait_front(6, 1);
            const auto src = get_read_ptr(6);
            const auto dst = get_write_ptr(59) + 2048 * (core - shared_worker);
            for (uint32_t i = 0; i < 84; i++) {
                const auto peer = (i + core) % 84;
#if BATCH_SIZE == 16
                noc_async_write(src, peer_addr(peer, dst), 1024);
#else
                noc_async_write(src, peer_addr(peer, dst), BATCH_SIZE * 32);
                noc_async_write(src + 512, peer_addr(peer, dst + 512), BATCH_SIZE * 32);
#endif
            }
            noc_async_write_barrier();
            cb_pop_front(6, 1);
        }
    };
#endif
    if (core < 4) {
        cb_wait_front(10, 1);
        const uint32_t src = get_read_ptr(10);
        const uint32_t dst = get_write_ptr(12) + 4096 * core;
#if UNION_PUBLISH & 1
        // One selector per (row, shard). Keep the original face offsets
        // in CB12. Only those two 16-float rows have a consumer here.
        for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
            const auto peer = 4 * row + core;
            const auto offset = 64 * row;
            noc_async_write(src + offset, peer_addr(peer, dst + offset), 64);
            noc_async_write(src + offset + 1024, peer_addr(peer, dst + offset + 1024), 64);
        }
#elif UNION_PUBLISH & 8
        exchange(core, src, dst, BATCH_SIZE * 64);
        exchange(core, src + 1024, dst + 1024, BATCH_SIZE * 64);
#else
        exchange(core, src, dst, 4096);
#endif
        noc_async_write_barrier();
        cb_pop_front(10, 1);
#if UNION_PUBLISH & 2
        for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
            noc_semaphore_inc(peer_addr(4 * row + core, get_semaphore(3)), 1);
        }
#endif
    }
#if UNION_PUBLISH & 2
    if (core < BATCH_SIZE * 4) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 1);
    }
#else
    barrier(core);
#endif
    stamp(3);
    const uint32_t scratch = get_write_ptr(9);
    const uint32_t gates = get_write_ptr(17);
#ifdef SPLIT_GATE
    if (core < BATCH_SIZE * 4) {
        gate_candidates(core % 4, core / 4);
#if UNION_PUBLISH & 4
        // Four disjoint candidate vectors, one merge owner per row.
        // All owners still rendezvous after publishing their gates.
        noc_async_write_barrier();
        noc_semaphore_inc(peer_addr(core / 4, get_semaphore(4)), 1);
#endif
    }
#if UNION_SHARED == 1
    publish_shared();
#endif
#if UNION_PUBLISH & 4
    if (core < BATCH_SIZE) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), 4);
    }
#else
    barrier(core);
#endif
    const uint32_t scores = scratch + 512;
#else
    const uint32_t scores = get_write_ptr(12);
#endif
    if (core < BATCH_SIZE) {
        select_experts(core, scores, get_write_ptr(11), scratch);
        const auto* routes = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        auto* values = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + 64);
        auto* bits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 64 + 288);
        for (uint32_t i = 0; i < 160; i++) {
            values[i] = 0;
        }
        for (uint32_t j = 0; j < 8; j++) {
            const uint32_t idx = routes[j];
            values[idx] = routes[8 + j];
            bits[idx / 32] |= 1u << (idx % 32);
        }
#ifdef GATHER_GATES
        noc_async_write(scratch + 64, peer_addr(0, gates + 320 * core), 320);
#else
        exchange(core, scratch + 64, gates + 320 * core, 320);
#endif
    }
#if UNION_SHARED == 2 || (UNION_SHARED == 1 && !defined(SPLIT_GATE))
    publish_shared();
#endif
    barrier(core);
    cb_reserve_back(14, 1);
    const uint32_t schedule = get_write_ptr(14);
    if (core == 0) {
#ifdef GATHER_GATES
        // One multicast after all disjoint 320-byte rows have arrived.
        // The local copy remains valid during schedule construction.
        noc_async_write_multicast(gates, grid_addr(gates), 320 * BATCH_SIZE, 99);
#endif
        auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        uint32_t count = 0;
#ifdef UNION_SHARED
        constexpr uint32_t words = 4;
#else
        constexpr uint32_t words = 5;
#endif
        for (uint32_t word = 0; word < words; word++) {
            uint32_t mask = 0;
#ifdef OMIT_PADDING
            // Shared slices 128 and 129 are unconditional. Even an
            // all-padding capture needs a well-formed final wave.
            if (word == 4) {
                mask = 3;
            }
#endif
            for (uint32_t row = 0; row < BATCH_SIZE; row++) {
#ifdef OMIT_PADDING
                if (reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta)[2 * row + 1] == 0xffffffffu) {
                    continue;
                }
#endif
                mask |= reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gates + 320 * row + 288)[word];
            }
            while (mask) {
                uint32_t bit = __builtin_ctz(mask);
                out[++count] = word * 32 + bit;
                mask ^= 1u << bit;
            }
        }
#if defined(UNION_LOG) || defined(COMBINED_UNION_LOG)
        // The scratch range after the 576-byte schedule and before the
        // slot metadata at +1024 is dead. Commit the unpadded union on
        // the same NoC as the schedule, before its completion barrier.
        const InterleavedAddrGen<true> log = {.bank_base_address = get_arg_val<uint32_t>(20), .page_size = 64};
#ifdef COMBINED_UNION_LOG
#if defined(UNION_SHARED) || !defined(OMIT_PADDING) || defined(UNION_LOG)
#error "A combined union must include both unconditional shared slices."
#endif
        // Word four starts at 3, even on a completely padded capture.
        // Keep the read count independent of shared scheduling policy.
        out[160] = count - 2;
#else
        out[160] = count;
#endif
        noc_async_write(scratch + 640, log.get_noc_addr(get_arg_val<uint32_t>(21)), 4);
#endif
        out[0] = (count + union_slices - 1) / union_slices;
#ifdef UNION_SHARED
        // Even an empty capture runs one (shared-only) final wave.
        if (count == 0) {
            out[0] = 1;
        }
#endif
#ifdef TRIM_UNION
        // Record the number of real slices in the last group separately.
        // The expert list occupies at most entries 1..130.
        out[136] = count - (out[0] - 1) * union_slices;
#else
        while (count % union_slices) {
            out[++count] = 130;
        }
#endif
        exchange(core, scratch, schedule, 576);
    }
#if UNION_SHARED == 3
    publish_shared();
#endif
    barrier(core);
#ifdef UNION_SHARED
    cb_push_back(59, 30);
#endif
    stamp(4);
    const auto* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(schedule);
    cb_push_back(14, 1);
    cb_reserve_back(18, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18)) = plan[0];
#ifdef TRIM_UNION
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18))[1] = plan[136] * 15;
#endif
    cb_push_back(18, 1);
    for (uint32_t group = 0; group < plan[0]; group++) {
#ifdef TRIM_UNION
        uint32_t active = group + 1 == plan[0] ? plan[136] * 15 : union_width;
#else
        constexpr uint32_t active = union_width;
#endif
        cb_reserve_back(5, union_width);
        if (group > 0) {
            barrier(core);
        }
        for (uint32_t col = core; col < active; col += 100) {
            uint32_t id = plan[1 + group * union_slices + col / 15];
            cb_reserve_back(13, 1);
            auto* gate = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(13));
            for (uint32_t row = 0; row < BATCH_SIZE; row++) {
                gate[row % 16 * 16 + row / 16 * 512] =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gates + 320 * row)[id];
            }
            cb_push_back(13, 1);
            cb_wait_front(6, 1);
#ifndef SIX_SLICES
            cb_pop_front(6, 1);
#endif
        }
#ifdef SIX_SLICES
#if SIX_SLICES == 1
        barrier(core);
        if (core < 84) {
            for (uint32_t i = 0; i < union_width; i++) {
                const auto peer = (i + core) % union_width;
                pull(peer, base + (group % 8) * 2048, get_write_ptr(5) + peer * 2048);
            }
            noc_async_read_barrier();
        }
#elif UNION_RING & 2
        relay_tiles<false, true, 1024, true>(
            core, active, get_read_ptr(6), get_write_ptr(5), 100, get_read_ptr(56), false, get_write_ptr(57));
#elif SIX_SLICES == 3
        relay_tiles<false, true, BATCH_SIZE * 64>(core, active, get_read_ptr(6), get_write_ptr(5));
#else
        // Each producer publishes to all 84 consumers. Before the next
        // group, every receiving CB must be free again (barrier above).
        if (core < active) {
            const uint32_t src = get_read_ptr(6);
            const uint32_t dst = get_write_ptr(5) + core * 2048;
            for (uint32_t i = 0; i < 84; i++) {
                const uint32_t peer = (i + core) % 84;
#if BATCH_SIZE > 16
                noc_async_write(src, peer_addr(peer, dst), 2048);
#elif BATCH_SIZE == 16
                noc_async_write(src, peer_addr(peer, dst), 1024);
#else
                noc_async_write(src, peer_addr(peer, dst), BATCH_SIZE * 32);
                noc_async_write(src + 512, peer_addr(peer, dst + 512), BATCH_SIZE * 32);
#endif
#ifdef WIDE_EXPERT
                const auto lo = get_read_ptr(56);
                const auto dest = get_write_ptr(57) + core * 2048;
#if BATCH_SIZE >= 16
                noc_async_write(lo, peer_addr(peer, dest), BATCH_SIZE * 64);
#else
                noc_async_write(lo, peer_addr(peer, dest), BATCH_SIZE * 32);
                noc_async_write(lo + 512, peer_addr(peer, dest + 512), BATCH_SIZE * 32);
#endif
#endif
            }
        }
#endif
        barrier(core);
        if (core < active) {
#ifdef WIDE_EXPERT
            cb_wait_front(56, 1);
            cb_pop_front(56, 1);
#endif
            cb_pop_front(6, 1);
        }
#else
        pull_experts(core, base, group);
#endif
        if (core < 84) {
            cb_push_back(5, union_width);
        }
    }
    stamp(5);
    if (core < 84) {
        cb_wait_front(partial_cb, 1);
    }
    stamp(6);
}
