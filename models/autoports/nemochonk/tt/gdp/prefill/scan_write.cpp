// SPDX-License-Identifier: Apache-2.0
#include "prompt.hpp"
#ifdef NEMO_PAGE_CARRY
#include "ckernel.h"
#include "ckernel_defs.h"
#endif
#include "../markers.hpp"
#include "../projection/sync.hpp"

void kernel_main() {
    constexpr auto sa = TensorAccessorArgs<1>();
    constexpr auto ha = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
#ifndef NEMO_L1_GATE
    constexpr auto ya = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
#endif
    const auto state = TensorAccessor(sa, get_arg_val<uint32_t>(0), 4096);
    const auto hist = TensorAccessor(ha, get_arg_val<uint32_t>(1), 4224);
    const auto projected = TensorAccessor(xa, get_arg_val<uint32_t>(2), 1568);
#ifndef NEMO_L1_GATE
    const auto out = TensorAccessor(ya, get_arg_val<uint32_t>(3), 128);
#endif
    uint32_t head = get_arg_val<uint32_t>(4), rows = get_arg_val<uint32_t>(5);
    const auto first = read_prompt<42, 7>(head, rows);
#ifdef NEMO_PAGE_CARRY
    // Only PACK needs the additional destination. One mailbox word
    // per invocation, before waiting for any packets from the scan.
    const uint32_t checkpoint = checkpoint_rows(first);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, checkpoint / 8);
#endif
    // Private history scratch, safe to reuse after the write barrier.
    cb_reserve_back(34, 3);
    auto finish = [&](const Prompt& meta, uint32_t offset) {
        const uint32_t slot = meta.slot;
        const bool fresh = meta.fresh;
        cb_wait_front(26, 8);
        if (!meta.count) {
            cb_pop_front(26, 8);
            return;
        }
        for (uint32_t i = 0; i < 8; ++i) {
            noc_async_write(get_read_ptr(26) + 4096 * i, state.get_noc_addr(slot * 8 + i), 4096);
        }
        // Delay overwriting the old history until all chunks have consumed it.
        uint32_t temp = get_write_ptr(34);
        for (uint32_t t = 0; t < 3; ++t) {
            if (fresh && meta.count + t < 3) {
                for (uint32_t j = 0; j < 1408; j += 64) {
                    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), temp + t * 1408 + j, 64);
                }
                continue;
            }
            auto src = meta.count + t < 3 ? hist.get_noc_addr(slot) + (meta.count + t) * 1408
                                          : projected.get_noc_addr((offset + meta.count + t - 3) * 6 + head);
            noc_async_read(src, temp + t * 1408, 1408);
        }
        noc_async_read_barrier();
        noc_async_write(temp, hist.get_noc_addr(slot), 4224);
        noc_async_write_barrier();
        cb_pop_front(26, 8);
    };
    if (get_arg_val<uint32_t>(6)) {
        auto dbg = TensorAccessor(sa, get_arg_val<uint32_t>(6), 4096);
        cb_wait_front(35, 7);
        for (uint32_t t = 0; t < 7; ++t) {
            noc_async_write(get_read_ptr(35) + t * 4096, dbg.get_noc_addr(78 + head * 7 + t), 4096);
        }
        noc_async_write_barrier();
        cb_pop_front(35, 7);
    }
#ifdef NEMO_REMOTE_GATE
    const auto partner = get_arg_val<uint32_t>(9);
    auto returned = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    // CB43 on the gate worker follows CB52 exactly. Each page holds
    // three heads of either gated values or two operands per position.
    constexpr uint32_t stride = NEMO_REMOTE_GATE * 8192;
    const auto ring = get_write_ptr(52) + 48 * 2048;
#endif
    Markers stamps;
    for (uint32_t start = 0; start < rows; start += 8) {
#if NEMO_REMOTE_GATE == 2 || defined(NEMO_LOCAL_QUERY_GATE)
        cb_wait_front(44, 13);
        cb_wait_front(45, 2);
#elif defined(NEMO_BATCH_GATE)
        // The scan has already computed the elementwise gate in FP32.
        // Move the eight query rows to consecutive rows for one RMSNorm.
        cb_wait_front(33, 2);
#else
        cb_wait_front(32, 2);
#endif
#ifdef NEMO_SCAN_DETAIL
        if (start % 128 == 0) {
            stamps.mark(Markers::detail + start / 128);
        } else if (start % 128 == 120) {
            stamps.mark(Markers::detail + NEMO_SCAN_DETAIL + start / 128);
        }
#endif
        if (start < 128) {
            stamps.mark(start / 8);
        }
#ifdef NEMO_REMOTE_GATE
        const uint32_t page = start / 32;
        if (page >= 8 && start % 32 == 0) {
            noc_semaphore_wait_min(returned, page - 7);
        }
        const auto dest = ring + (page % 8 * 3 + head % 3) * stride;
        noc_async_write_one_packet_set_state(get_noc_addr(partner >> 16, partner & 65535, dest), 64);
        auto gather = [&](uint32_t src, uint32_t dst) {
            for (uint32_t t = 0; t < 8; ++t) {
                const auto row = t * 4 + 3;
                const auto target = start % 32 + t;
                for (uint32_t j = 0; j < 4; ++j) {
                    const auto face = (j / 2) * 4096 + (j % 2) * 1024;
                    const auto from = src + face + (row / 16) * 2048 + (row % 16) * 64;
                    const auto to = dst + face + (target / 16) * 2048 + (target % 16) * 64;
                    noc_async_write_one_packet_with_state(from, to);
                }
            }
        };
#if NEMO_REMOTE_GATE == 2
        gather(get_read_ptr(45), dest);
        gather(get_read_ptr(44) + 10 * 4096, dest + 8192);
        noc_async_write_barrier();
        cb_pop_front(45, 2);
        cb_pop_front(44, 13);
#else
        gather(get_read_ptr(33), dest);
        noc_async_write_barrier();
        cb_pop_front(33, 2);
#endif
        if (start % 32 == 24) {
            auto ready = get_noc_addr(partner >> 16, partner & 65535, get_semaphore(3 + head % 3));
            noc_semaphore_inc(ready, 1);
            noc_async_atomic_barrier();
        }
#elif defined(NEMO_LOCAL_QUERY_GATE)
        // CB44 and CB45 independently retain the two operands while
        // compute updates the state. The four query rows per sixteen
        // source rows go to consecutive positions, exactly as below.
        if (start % 32 == 0) {
            cb_reserve_back(43, 4);
        }
        const auto corr = get_read_ptr(45), gate = get_read_ptr(44) + 10 * 4096;
        const auto dst = get_write_ptr(43) + (start % 32) / 16 * 2048 + (start % 16) * 64;
        noc_async_read_one_packet_set_state(get_noc_addr(corr), 64);
        for (uint32_t t = 0; t < 8; ++t) {
            const auto row = t * 4 + 3;
            const auto off = (row / 16) * 2048 + (row % 16) * 64;
#pragma GCC unroll 4
            for (uint32_t j = 0; j < 4; ++j) {
                const auto face = (j / 2) * 4096 + (j % 2) * 1024;
                noc_async_read_one_packet_with_state(corr + face + off, dst + face + t * 64);
                noc_async_read_one_packet_with_state(gate + face + off, dst + face + t * 64 + 8192);
            }
        }
        noc_async_read_barrier();
        cb_pop_front(45, 2);
        cb_pop_front(44, 13);
        if (start % 32 == 24) {
            cb_push_back(43, 4);
            cb_wait_front(52, 2);
            cb_pop_front(52, 2);
        }
#elif defined(NEMO_BATCH_GATE)
        if (start % 32 == 0) {
            cb_reserve_back(43, 2);
        }
        const uint32_t act = get_read_ptr(33);
        noc_async_read_one_packet_set_state(get_noc_addr(act), 64);
        for (uint32_t t = 0; t < 8; ++t) {
            uint32_t row = t * 4 + 3;
            uint32_t target = start % 32 + t;
            for (uint32_t j = 0; j < 4; ++j) {
                uint32_t common = (j / 2) * 4096 + (j % 2) * 1024;
                uint32_t src = act + common + (row / 16) * 2048 + (row % 16) * 64;
                uint32_t dst = get_write_ptr(43) + common + (target / 16) * 2048 + (target % 16) * 64;
                noc_async_read_one_packet_with_state(src, dst);
            }
        }
        noc_async_read_barrier();
        cb_pop_front(33, 2);
        if ((start + 8) % 32 == 0 || start + 8 >= rows) {
            cb_push_back(43, 2);
            cb_wait_front(52, 2);
            // Streaming wraps at 24 pairs. At most seven 64-token
            // panels are in flight between entry and output projection.
            cb_pop_front(52, 2);
        }
#else
        for (uint32_t t = 0; t < 8 && start + t < rows; ++t) {
            uint32_t row = t * 4 + 3;
            for (uint32_t j = 0; j < 4; ++j) {
                uint32_t src = get_read_ptr(32) + (j / 2) * 2048 + (row / 16) * 1024 + (j % 2) * 512 + (row % 16) * 32;
#ifdef NEMO_L1_GATE
                // One pair of BF16 tiles for each 32 tokens on the scan worker.
                uint32_t token = start + t;
                uint32_t dest = get_write_ptr(52) + (token / 32 % 24) * 4096 + (j / 2) * 2048 +
                                (token / 16 % 2) * 1024 + (j % 2) * 512 + (token % 16) * 32;
                noc_async_write(src, get_noc_addr(dest), 32);
#else
                noc_async_write(src, out.get_noc_addr((start + t) * 6 + head) + 32 * j, 32);
#endif
            }
        }
        noc_async_write_barrier();
        cb_pop_front(32, 2);
#endif
#ifdef NEMO_GDP_PANELS
#ifdef NEMO_SHORT_W2
        // CB52 is immutable after a full 32-row gate page. Four
        // independent semaphore bytes carry one credit per head.
        if (start % 32 == 24) {
            publish_panel(9, 1 + start / 32);
        }
#else
        if ((start + 8) % 64 == 0 || start + 8 >= rows) {
#ifdef NEMO_PROFILE
            const uint32_t interval = rows == 4096 ? 1024 : 512;
            if (rows == 4 * interval && (start + 8) % interval == 0) {
                stamps.mark(start / interval);
            }
#endif
#ifdef NEMO_SCAN_DETAIL
            if (start % 128 == 120) {
                stamps.mark(Markers::detail + 2 * NEMO_SCAN_DETAIL + start / 128);
            }
#endif
#ifndef NEMO_REMOTE_GATE
            publish_panel(9, 1 + start / 64);
#endif
        }
#endif
#endif
#ifdef NEMO_PAGE_CARRY
        if (start + 8 == checkpoint) {
            // Always at least 32 rows. The three convolution history rows
            // came from this trace, never from a previous slot occupant.
            // Drain CB26 here before PACK can need it for the live carry.
            finish(Prompt{6 * NEMO_PAGE_CARRY + head, checkpoint, true}, 0);
        }
#endif
#ifdef NEMO_PACK_ROWS
        if ((start + 8) % NEMO_PACK_ROWS == 0) {
            const uint32_t offset = start + 8 - NEMO_PACK_ROWS;
            finish(offset ? segment_prompt<42>(head, offset) : first, offset);
        }
#endif
    }
#if defined(FUSED_PROJ) && !defined(NEMO_GDP_PANELS)
    signal_next(9);
#endif
#ifdef NEMO_REMOTE_GATE
    noc_semaphore_wait_min(returned, rows / 32);
#endif
    stamps.write(sa, 88 + head);
#ifdef NEMO_SCAN_DETAIL
    constexpr uint32_t pages = 3 * NEMO_SCAN_DETAIL / 16;
    stamps.write(sa, Markers::writer_page + pages * head, Markers::detail / 16, pages);
#endif
#ifndef NEMO_PACK_ROWS
    finish(first, 0);
#endif
}
