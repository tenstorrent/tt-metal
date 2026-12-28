// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine, writer: per token tile u and column block b the block_tiles output tiles, pages
// u * d_tiles + b * block_tiles + i of the [N, d] TILE output. The token tiles are the ones the reader took (unit ids in
// cb_units, increasing, then END_UNIT): batch after batch (num_batches equal batches of rows; one unless fused with a
// consumer).
//
// signal: after each batch every core tells the master core (core 0, NoC x | y << 16 in common arg 1) that its writes
// have landed (write barrier, then an increment of sem_done on the master); the master, once all num_cores have,
// increments the semaphore rs_sem on each of the num_rs_cores consumer cores (common args 2 ..) once, and the consumer
// (a reduce-scatter in the same program) reads that batch. sem_done counts over all batches, so a core may count batch
// b + 1 only once the master has all of batch b (else a fast core's b + 1 could stand in for a slow core's b): the
// master releases batch b + 1 by incrementing sem_release on every combine core (NoC coordinates in the common args
// after the consumer cores), and each core waits for that before counting it.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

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
    constexpr uint32_t cb_units = get_named_compile_time_arg_val("cb_units");
    constexpr uint32_t END_UNIT = 0xFFFFFFFF;
    constexpr auto out_args = TensorAccessorArgs<0>();

    Noc noc;
    CircularBuffer cbo(cb_out);
    const uint32_t page = cbo.get_tile_size();
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), page);

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t UB = num_units / num_batches;  // token tiles per batch

    // batch `batch` is done on this core: its tiles of it (all taken before any tile of the next batch) written
    const auto batch_done = [&](uint32_t batch) {
        if constexpr (signal) {
            // the batch's writes have landed (write barrier after each block): count this core on the master, once
            // the master has every core's count of the batch before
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
    };

    // the reader's token tiles (taken from one counter: increasing, batch after batch) until END_UNIT
    CircularBuffer cbunit(cb_units);
    uint32_t batch = 0;
    while (true) {
        cbunit.wait_front(1);
        invalidate_l1_cache();  // the page was written by the reader (another RISC)
        const uint32_t u = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbunit.get_read_ptr());
        cbunit.pop_front(1);
        if (u == END_UNIT) {
            break;
        }
        for (; batch < u / UB; ++batch) {
            batch_done(batch);
        }
        for (uint32_t b = 0; b < DT / DB; ++b) {
            cbo.wait_front(DB);
            for (uint32_t i = 0; i < DB; ++i) {
                noc.async_write(cbo, out_acc, page, {.offset_bytes = i * page}, {.page_id = u * DT + b * DB + i});
            }
            noc.async_write_barrier();
            cbo.pop_front(DB);
        }
    }
    for (; batch < num_batches; ++batch) {
        batch_done(batch);
    }
    if constexpr (signal) {
        noc_async_atomic_barrier();
    }
}
