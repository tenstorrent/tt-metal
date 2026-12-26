// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mix hub: one gather over the device line per group (NCRISC backward, BRISC forward), in row_ccl's persistent
// landing slots with its call counters (row_ccl/kernels/row_ccl.h).  The workers fill this device's slices in CB_LAND;
// NCRISC multicasts every device's slice to the same place on the workers.  The devices' sums of squares travel behind
// the last group's slice, and the scales they give follow it to the workers. A round's slot parity comes back two
// rounds later, so neither RISC sends round g + 1 before round g left its slots. Compile-time args: 0 rows, accessor
// (constants). Runtime args: 0 rank, 1 constants, 2 slots, 3 slot stride, 4-5 arrival counters (per parity), 6 call
// counter,
//   7 started count, 8 started calls, 9-13 the workers' NoC rectangle and count, then the fabric connection.

#include "../../row_ccl/kernels/row_ccl.h"
#include "../../kernels/started.h"
#include "../../kernels/settle.h"
#include "mtp_mix.h"

using namespace mtp_mix;

constexpr uint32_t rows = get_compile_time_arg_val(0), GROUPS = groups_of(rows);
constexpr auto const_args = TensorAccessorArgs<1>();
constexpr uint32_t connection_args = 14;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

FORCE_INLINE uint64_t workers_mcast(uint32_t addr) {
    const uint32_t x0 = get_arg_val<uint32_t>(9), y0 = get_arg_val<uint32_t>(10);
    const uint32_t x1 = get_arg_val<uint32_t>(11), y1 = get_arg_val<uint32_t>(12);
    return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr) : get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

// The fewest equal packets that carry `bytes`.
constexpr uint32_t packet_count(uint32_t bytes) {
    uint32_t packets = 1;
    while (bytes % packets != 0 || bytes / packets > PACKET_MAX || bytes / packets % 16 != 0 ||
           ROUND_SLOTS % packets != 0) {
        ++packets;
    }
    return packets;
}

// This device's `bytes` of a round to every peer along this RISC's direction, the increments adding up to ROUND_SLOTS.
template <uint32_t bytes>
FORCE_INLINE void cast_round(LineSender& line, uint32_t src, uint32_t dst, uint32_t counter) {
    constexpr uint32_t packets = packet_count(bytes), size = bytes / packets;
    for (uint32_t p = 0; p < packets; ++p) {
        noc_async_writes_flushed();
        fabric_multicast_noc_fused_unicast_with_atomic_inc(
            &line.connection,
            line.header,
            src + p * size,
            size,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(my_x[0], my_y[0], dst + p * size, 0),
                safe_get_noc_addr(my_x[0], my_y[0], counter, 0),
                ROUND_SLOTS / packets,
                true},
            1,
            static_cast<uint8_t>(line.range));
    }
}

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t slots = get_arg_val<uint32_t>(2), stride = get_arg_val<uint32_t>(3);
    const uint32_t counters[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5)};
    const uint32_t call = read_call_counter(get_arg_val<uint32_t>(6));
    const uint32_t land = get_write_ptr(CB_LAND);
    const uint32_t own_last = land + ((GROUPS - 1) * DEVICES + rank) * SLICE_BYTES;
    volatile tt_l1_ptr uint32_t* count = words(get_semaphore(SEM_COUNT));
    volatile tt_l1_ptr uint32_t* done = words(get_semaphore(SEM_DONE));
    volatile tt_l1_ptr uint32_t* sums_ready = words(get_semaphore(SEM_SUMS));

    size_t connection_arg = connection_args;
    LineSender line;
    line.open<DEVICES>(rank, connection_arg);
    const auto send = [&](uint32_t g) {
        if (line.has_peers) {
            const uint32_t slot = slots + (((call + g) & 1) * DEVICES + rank) * stride,
                           counter = counters[(call + g) & 1];
            const uint32_t src = land + (g * DEVICES + rank) * SLICE_BYTES;
            if (g + 1 == GROUPS) {
                cast_round<SLICE_BYTES + 2 * SUM_BYTES>(line, src, slot, counter);
            } else {
                cast_round<SLICE_BYTES>(line, src, slot, counter);
            }
        }
    };

#if defined(COMPILE_FOR_BRISC)
    noc_semaphore_wait_min(count, WORKERS);
    for (uint32_t g = 0; g < GROUPS; ++g) {
        noc_semaphore_wait_min(done, g);
        if (g + 1 == GROUPS) {
            noc_semaphore_wait_min(sums_ready, 1);
        }
        send(g);
    }
    line.close();
    noc_async_full_barrier();
    noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], get_semaphore(SEM_SENT)), 1);
    noc_async_atomic_barrier();
#else
    const uint32_t flag = get_semaphore(SEM_FLAG), workers = get_arg_val<uint32_t>(13);
    const auto set_flag = [&](uint32_t value) {
        words(flag)[0] = value;
        settle(flag);
        noc_async_write_barrier();
        noc_semaphore_set_multicast(flag, workers_mcast(flag), workers);
        noc_async_writes_flushed();
    };
    const auto constants = TensorAccessor(const_args, get_arg_val<uint32_t>(1));
    cb_reserve_back(CB_ONES, 2);
    noc_async_read(constants.get_noc_addr(PAGE_ONES), get_write_ptr(CB_ONES), T16);
    noc_async_read(constants.get_noc_addr(PAGE_ONES + 1), get_write_ptr(CB_ONES) + T16, T16);
    cb_reserve_back(CB_TOTALS, 2);
    const uint32_t totals = get_write_ptr(CB_TOTALS);
    for (uint32_t w = 0; w < FACE32 / 4; ++w) {
        words(totals)[w] = 0;
        words(totals + T32)[w] = 0;
    }
    noc_async_read_barrier();
    cb_push_back(CB_ONES, 2);
    fused_started::Started{get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8)}.begin_and_wait(workers);
    set_flag(1);

    noc_semaphore_wait_min(count, WORKERS);
    cb_reserve_back(CB_STATS, 1);
    cb_push_back(CB_STATS, 1);
    const auto place_sums = [&]() {
        cb_wait_front(CB_LOCAL, 1);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < SUMS; ++i) {
            words(own_last + SLICE_BYTES)[i] = words(get_read_ptr(CB_LOCAL))[i];
        }
        invalidate_l1_cache();
        cb_pop_front(CB_LOCAL, 1);
        *sums_ready = 1;
    };
    for (uint32_t g = 0; g < GROUPS; ++g) {
        if (g + 1 == GROUPS) {
            place_sums();
        }
        send(g);
        const uint32_t group = land + g * DEVICES * SLICE_BYTES;
        const uint32_t from = slots + ((call + g) & 1) * DEVICES * stride;
        noc_async_write_barrier();
        noc_async_write_multicast(
            group + rank * SLICE_BYTES, workers_mcast(group + rank * SLICE_BYTES), SLICE_BYTES, workers);
        noc_semaphore_wait_min(words(counters[(call + g) & 1]), (DEVICES - 1) * ROUND_SLOTS * ((call + g) / 2 + 1));
        for (uint32_t q = 0; q < DEVICES; ++q) {
            if (q != rank) {
                noc_async_write_barrier();
                noc_async_write_multicast(
                    from + q * stride, workers_mcast(group + q * SLICE_BYTES), SLICE_BYTES, workers);
            }
        }
        set_flag(2 + g);
        if (g + 1 < GROUPS) {
            *done = g + 1;
        } else {
            // rows = 1: a hidden row per branch, all in one mean; else one mean per token row
            invalidate_l1_cache();
            for (uint32_t q = 0; q < DEVICES; ++q) {
                const uint32_t in = (q == rank ? own_last : from + q * stride) + SLICE_BYTES;
                for (uint32_t r = 0; r < TILE_ROWS; ++r) {
                    words(totals)[rows == 1 ? (q * TILE_ROWS + r) * 16 : q * 16 + r] = words(in)[r];
                    words(totals + T32)[q * 16 + r] = words(in)[TILE_ROWS + r];
                }
            }
            invalidate_l1_cache();
            cb_push_back(CB_TOTALS, 2);
        }
    }
    cb_wait_front(CB_RECIP, 2);
    invalidate_l1_cache();
    const uint32_t scales = get_write_ptr(CB_SCALES_IN);
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t in = get_read_ptr(CB_RECIP) + i * T32;
        for (uint32_t r = 0; r < TILE_ROWS; ++r) {
            words(scales)[i * TILE_ROWS + r] = words(in)[rows == 1 ? 0 : r];
        }
    }
    settle(scales + (2 * TILE_ROWS - 1) * 4);
    noc_async_write_barrier();
    noc_async_write_multicast(scales, workers_mcast(scales), SUM_BYTES, workers);
    set_flag(2 + GROUPS);
    cb_pop_front(CB_RECIP, 2);
    line.close();
    noc_async_full_barrier();
    noc_semaphore_wait_min(words(get_semaphore(SEM_SENT)), 1);
    write_call_counter(get_arg_val<uint32_t>(6), call + GROUPS);
#endif
}
