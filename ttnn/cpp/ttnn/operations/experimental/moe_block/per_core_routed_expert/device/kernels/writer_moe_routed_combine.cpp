// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine, writer: per token tile u and column block b the block_tiles output tiles, pages
// u * d_tiles + b * block_tiles + i of the [N, d] TILE output. The token tiles go batch after batch (num_batches equal
// batches of rows; one unless fused with a consumer).
//
// signal: after each batch every core tells the master core (core 0, NoC x | y << 16 in common arg 1) that its writes
// have landed (write barrier, then an increment of sem_done on the master); the master, once all num_cores have,
// increments the semaphore rs_sem on each of the num_rs_cores consumer cores (common args 2 ..) once, and the consumer
// (a reduce-scatter in the same program) reads that batch. sem_done counts over all batches, so a core may count batch
// b + 1 only once the master has all of batch b (else a fast core's b + 1 could stand in for a slow core's b): the
// master releases batch b + 1 by incrementing sem_release on every combine core (NoC coordinates in the common args
// after the consumer cores), and each core waits for that before counting it.
//
// step_order: the token tiles in the groups of combine_order.hpp, one signal per group (see below).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"
#include "combine_order.hpp"

void kernel_main() {
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t DB = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr uint32_t num_batches = get_named_compile_time_arg_val("num_batches");
    constexpr bool signal = get_named_compile_time_arg_val("signal") != 0;
    constexpr uint32_t sem_done = get_named_compile_time_arg_val("sem_done");
    constexpr uint32_t rs_sem = get_named_compile_time_arg_val("rs_sem");
    constexpr uint32_t num_rs_cores = get_named_compile_time_arg_val("num_rs_cores");
    constexpr uint32_t sem_release = get_named_compile_time_arg_val("sem_release");
    constexpr bool step_order = get_named_compile_time_arg_val("step_order") != 0;
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t ring_index = get_named_compile_time_arg_val("ring_index");
    constexpr uint32_t cb_progress = get_named_compile_time_arg_val("cb_progress");
    // diagnostic only (wrong output): no rows combined, every group signalled at once
    constexpr bool skip_combine = get_named_compile_time_arg_val("skip_combine") != 0;
    constexpr uint32_t whole_batches = get_named_compile_time_arg_val("whole_batches");
    constexpr auto out_args = TensorAccessorArgs<0>();

    Noc noc;
    CircularBuffer cbo(cb_out);
    const uint32_t page = cbo.get_tile_size();
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), page);

    const uint32_t me =
        get_absolute_logical_x() * grid_y + get_absolute_logical_y() - get_named_compile_time_arg_val("grid_y0");
    constexpr uint32_t UB = num_units / num_batches;  // token tiles per batch

    // writer_w (with combine_pairs): the weight matrices, built here from the pair page the reader hands over per
    // token tile (cb_hand; the same tiles in the same order as the reader's), whenever one is ready and a W half is
    // free, while waiting for output tiles. Each pair's fp32 weight at (its token, its place in the list).
    constexpr bool WRITER_W = get_named_compile_time_arg_val("writer_w") != 0;
    constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t O_INDEX = get_named_compile_time_arg_val("o_index");
    constexpr uint32_t INDEX_SET_BYTES = get_named_compile_time_arg_val("index_set_bytes");
    constexpr uint32_t O_PAIRS = get_named_compile_time_arg_val("o_pairs");
    [[maybe_unused]] CircularBuffer cbw(get_named_compile_time_arg_val("cb_weights"));
    [[maybe_unused]] CircularBuffer cbhand(get_named_compile_time_arg_val("cb_hand"));
    [[maybe_unused]] const uint32_t sbase =
        CircularBuffer(get_named_compile_time_arg_val("cb_scratch")).get_write_ptr();
    [[maybe_unused]] uint32_t* pair_at_all = reinterpret_cast<uint32_t*>(sbase + O_PAIRS) + 32 * K;  // [2][32 K]
    [[maybe_unused]] uint32_t last_pairs[2] = {0, 0};
    [[maybe_unused]] uint32_t w_built = 0, w_total = 0;
    if constexpr (WRITER_W) {
        using Order = moe_combine_order::StepOrder<ring_size, num_batches, UB, num_cores, whole_batches>;
        w_total = skip_combine ? 0
                  : step_order ? Order::total(me)
                               : num_batches * (UB / num_cores + (me < UB % num_cores ? 1 : 0));
        volatile tt_l1_ptr uint32_t* w_all = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
        for (uint32_t i = 0; i < 2 * K * 1024; ++i) {
            w_all[i] = 0;
        }
    }
    const auto try_build = [&]() {
        if constexpr (WRITER_W) {
            if (w_built == w_total || !cbhand.pages_available_at_front(1) || !cbw.pages_reservable_at_back(K)) {
                return;
            }
            DeviceZoneScopedN("CW-WBUILD");
            asm volatile("fence" ::: "memory");  // the page came over the NoC (the reader's read)
            const uint32_t* page = reinterpret_cast<const uint32_t*>(sbase + O_INDEX + (w_built % 2) * INDEX_SET_BYTES);
            const uint32_t half_w = w_built % 2;
            uint32_t* pair_at = pair_at_all + half_w * 32 * K;
            volatile tt_l1_ptr uint32_t* w_tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_write_ptr());
            for (uint32_t p = 0; p < last_pairs[half_w]; ++p) {
                w_tiles[pair_at[p]] = 0;
            }
            const uint32_t npairs = page[0];
            for (uint32_t p = 0; p < npairs; ++p) {
                const uint32_t i = page[4 + 2 * p] >> 24, c = p % 32;
                const uint32_t at = (p / 32) * 1024 + ((i >> 4) * 2 + (c >> 4)) * 256 + (i & 15) * 16 + (c & 15);
                w_tiles[at] = page[5 + 2 * p];
                pair_at[p] = at;
            }
            last_pairs[half_w] = npairs;
            asm volatile("fence" ::: "memory");
            cbw.push_back(K);
            cbhand.pop_front(1);
            ++w_built;
        }
    };
    const auto wait_out = [&]() {
        if constexpr (WRITER_W) {
            while (!cbo.pages_available_at_front(DB)) {
                try_build();
            }
        } else {
            cbo.wait_front(DB);
        }
    };

    if constexpr (step_order) {
        // The groups of combine_order.hpp in order. After each group every core writes its progress (groups done) to
        // its slot on the master core (core 0; slots of 16 bytes in cb_progress); the master forwards each group to
        // the reduce-scatter (one increment of rs_sem on each of its cores) once every slot has it, polling after each
        // of its own output blocks. The master zeroes the slots first and then releases the cores (sem_release).
        using Order = moe_combine_order::StepOrder<ring_size, num_batches, UB, num_cores, whole_batches>;
        const uint32_t master = get_common_arg_val<uint32_t>(1);
        CircularBuffer cbp(cb_progress);
        const uint32_t slots = cbp.get_write_ptr();
        volatile tt_l1_ptr uint32_t* release = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_release));
        uint32_t forwarded = 0;
        const auto forward = [&]() {
            invalidate_l1_cache();
            while (forwarded < Order::G) {
                for (uint32_t c = 0; c < num_cores; ++c) {
                    if (reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + c * 16)[0] <= forwarded) {
                        return;
                    }
                }
                for (uint32_t c = 0; c < num_rs_cores; ++c) {
                    const uint32_t xy = get_common_arg_val<uint32_t>(2 + c);
                    noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(rs_sem)), 1);
                }
                ++forwarded;
            }
        };
        if (me == 0) {
            for (uint32_t c = 0; c < num_cores; ++c) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + c * 16)[0] = 0;
            }
            asm volatile("fence" ::: "memory");
            for (uint32_t c = 0; c < num_cores; ++c) {
                const uint32_t xy = get_common_arg_val<uint32_t>(2 + num_rs_cores + c);
                noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(sem_release)), 1);
            }
        }
        const uint64_t my_slot = get_noc_addr(master & 0xFFFF, master >> 16, slots + me * 16);
        for (uint32_t k = 0; k < Order::G; ++k) {
            uint32_t start, count;
            Order::share(me, k, start, count);
            if constexpr (skip_combine) {
                count = 0;
            }
            for (uint32_t j = start; j < start + count; ++j) {
                const uint32_t u = Order::unit(ring_index, k, j);
                for (uint32_t b = 0; b < DT / DB; ++b) {
                    wait_out();
                    for (uint32_t i = 0; i < DB; ++i) {
                        noc.async_write(
                            cbo, out_acc, page, {.offset_bytes = i * page}, {.page_id = u * DT + b * DB + i});
                    }
                    noc.async_write_barrier();
                    cbo.pop_front(DB);
                    if (me == 0) {
                        forward();
                    }
                }
            }
            // this group's writes (and the previous progress write: the slot's values land in order) have landed
            noc_async_write_barrier();
            noc_semaphore_wait_min(release, 1);
            noc_inline_dw_write(my_slot, k + 1);
            if (me == 0) {
                noc_async_write_barrier();
                forward();
            }
        }
        if (me == 0) {
            while (forwarded < Order::G) {
                forward();
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }
    constexpr uint32_t BASE = UB / num_cores, REM = UB % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    for (uint32_t batch = 0; batch < num_batches; ++batch) {
        for (uint32_t u = batch * UB + start; u < batch * UB + start + count; ++u) {
            for (uint32_t b = 0; b < DT / DB; ++b) {
                {
                    DeviceZoneScopedN("CW-WAIT");
                    wait_out();
                }
                DeviceZoneScopedN("CW-WRITE");
                for (uint32_t i = 0; i < DB; ++i) {
                    noc.async_write(cbo, out_acc, page, {.offset_bytes = i * page}, {.page_id = u * DT + b * DB + i});
                }
                noc.async_write_barrier();
                cbo.pop_front(DB);
            }
        }
        if constexpr (signal) {
            // the batch's writes have landed (write barrier above): count this core on the master, once the master
            // has every core's count of the batch before
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_release)), batch);
            const uint32_t master = get_common_arg_val<uint32_t>(1);
            noc_semaphore_inc(get_noc_addr(master & 0xFFFF, master >> 16, get_semaphore(sem_done)), 1);
            if (me == 0) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done)), num_cores * (batch + 1));
                for (uint32_t c = 0; c < num_rs_cores; ++c) {
                    const uint32_t xy = get_common_arg_val<uint32_t>(2 + c);
                    noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(rs_sem)), 1);
                }
                if (batch + 1 < num_batches) {
                    for (uint32_t c = 0; c < num_cores; ++c) {
                        const uint32_t xy = get_common_arg_val<uint32_t>(2 + num_rs_cores + c);
                        noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(sem_release)), 1);
                    }
                }
            }
        }
    }
    if constexpr (signal) {
        noc_async_atomic_barrier();
    }
}
