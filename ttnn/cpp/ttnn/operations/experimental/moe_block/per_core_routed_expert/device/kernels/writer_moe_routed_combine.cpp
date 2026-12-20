// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_routed_combine, writer: per token tile u and column block b the block_tiles output tiles, pages
// u * d_tiles + b * block_tiles + i of the [N, d] TILE output. The token tiles go batch after batch (num_batches equal
// batches of rows; one unless fused with a consumer).
//
// step_order (fused with a ring reduce-scatter in the same program): the token tiles in the groups of
// combine_order.hpp, and the consumer's semaphore rs_sem on each of its num_rs_cores cores (NoC x | y << 16 in common
// args 4 ..) incremented once per group, after every combine core's writes of that group have landed (see below).
//
// pair_lists: this RISC also builds the compute's weight matrices (combine_weights.hpp), a few token tiles ahead of
// the one whose output it waits on. Common args: the destination, combine_row_index, the routing, then (step order)
// the master core and the cores to signal.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "combine_order.hpp"
#include "combine_weights.hpp"

void kernel_main() {
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t DB = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr uint32_t num_batches = get_named_compile_time_arg_val("num_batches");
    constexpr uint32_t rs_sem = get_named_compile_time_arg_val("rs_sem");
    constexpr uint32_t num_rs_cores = get_named_compile_time_arg_val("num_rs_cores");
    constexpr uint32_t sem_release = get_named_compile_time_arg_val("sem_release");
    constexpr bool step_order = get_named_compile_time_arg_val("step_order") != 0;
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t ring_index = get_named_compile_time_arg_val("ring_index");
    constexpr uint32_t cb_progress = get_named_compile_time_arg_val("cb_progress");
    // staged: the rows go to the reduce-scatter's L1 staging buffer (moe_routing_device_operation.hpp, CombineSignal)
    constexpr bool staged = get_named_compile_time_arg_val("staged") != 0;
    constexpr uint32_t staging_buffers = get_named_compile_time_arg_val("staging_buffers");
    constexpr uint32_t staging_group_pages = get_named_compile_time_arg_val("staging_group_pages");
    constexpr uint32_t staging_progress_page = get_named_compile_time_arg_val("staging_progress_page");
    constexpr uint32_t num_readers = get_named_compile_time_arg_val("num_readers");
    constexpr bool pair_lists = get_named_compile_time_arg_val("pair_lists") != 0;
    constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
    constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
    constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
    constexpr uint32_t K = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t N = get_named_compile_time_arg_val("num_rows");
    constexpr uint32_t W_T = get_named_compile_time_arg_val("weights_rows");
    constexpr uint32_t I_T = get_named_compile_time_arg_val("index_rows");
    constexpr uint32_t o_wroute = get_named_compile_time_arg_val("o_wroute");
    constexpr uint32_t wroute_bytes = get_named_compile_time_arg_val("wroute_bytes");
    constexpr uint32_t o_wpairs = get_named_compile_time_arg_val("o_wpairs");
    constexpr uint32_t w_bufs = get_named_compile_time_arg_val("w_bufs");
    // weight matrices built ahead of the tile whose output is awaited (< w_bufs: a W set is free once the compute is
    // done with the tile w_bufs before)
    constexpr uint32_t W_LEAD = w_bufs - 1;
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto index_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

    Noc noc;
    CircularBuffer cbo(cb_out);
    const uint32_t page = cbo.get_tile_size();
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), page);
    const auto index_acc =
        TensorAccessor(index_args, get_common_arg_val<uint32_t>(1), get_named_compile_time_arg_val("route_page_bytes"));
    const auto weight_acc = TensorAccessor(
        weight_args, get_common_arg_val<uint32_t>(2), get_named_compile_time_arg_val("weights_page_bytes"));

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t UB = num_units / num_batches;  // token tiles per batch

    // pair_lists: the weight matrices (built in the same token tile order as the reader's and the compute's)
    using Walk = moe_combine_order::UnitWalk<ring_size, num_batches, UB, num_cores, step_order>;
    using Builder = moe_combine_weights::Builder<K, N, W_T, I_T, w_bufs>;
    const uint32_t scratch = CircularBuffer(cb_scratch).get_write_ptr();
    Walk w_walk(me, ring_index);
    Builder builder(cb_weights, cb_meta, scratch + o_wroute, wroute_bytes, scratch + o_wpairs);
    static_assert(!pair_lists || Builder::fits);
    if constexpr (pair_lists) {
        builder.zero_sets();
    }
    moe_combine_weights::Ahead<Builder, Walk, Noc, decltype(index_acc), decltype(weight_acc)> ahead(
        builder, w_walk, noc, index_acc, weight_acc, pair_lists);
    uint32_t tile_n = 0;  // this core's token tiles so far
    const auto matrices = [&]() {
        if constexpr (pair_lists) {
            ahead.upto(tile_n, W_LEAD);
        }
        ++tile_n;
    };

    if constexpr (step_order) {
        // The groups of combine_order.hpp in order. After each group every core writes its progress (groups done) to
        // its slot on the master core (core 0; slots of 16 bytes in cb_progress); the master forwards each group to
        // the reduce-scatter (one increment of rs_sem on each of its cores) once every slot has it, polling after each
        // of its own output blocks. The master zeroes the slots first and then releases the cores (sem_release).
        using Order = moe_combine_order::StepOrder<ring_size, num_batches, UB, num_cores>;
        const uint32_t master = get_common_arg_val<uint32_t>(3);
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
                    const uint32_t xy = get_common_arg_val<uint32_t>(4 + c);
                    noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(rs_sem)), 1);
                }
                ++forwarded;
            }
        };
        // staged: the readers' progress (groups done), read here from the staging buffer's progress page
        const uint32_t poll = slots + num_cores * 16;
        if (me == 0) {
            for (uint32_t c = 0; c < num_cores; ++c) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + c * 16)[0] = 0;
            }
            if constexpr (staged) {
                for (uint32_t w = 0; w < num_readers * 4; ++w) {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(poll)[w] = 0;
                }
                asm volatile("fence" ::: "memory");
                noc_async_write(poll, out_acc.get_noc_addr(staging_progress_page), num_readers * 16);
                noc_async_write_barrier();  // zeroed before any core polls it (they wait for the release)
            }
            asm volatile("fence" ::: "memory");
            for (uint32_t c = 0; c < num_cores; ++c) {
                const uint32_t xy = get_common_arg_val<uint32_t>(4 + num_rs_cores + c);
                noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(sem_release)), 1);
            }
        }
        const uint64_t my_slot = get_noc_addr(master & 0xFFFF, master >> 16, slots + me * 16);
        // staged: group k's buffer is free once every reader is past group k - staging_buffers
        const auto wait_free = [&](uint32_t k) {
            noc_semaphore_wait_min(release, 1);
            const uint64_t progress = out_acc.get_noc_addr(staging_progress_page);
            while (true) {
                noc_async_read(progress, poll, num_readers * 16);
                noc_async_read_barrier();
                invalidate_l1_cache();
                uint32_t done = 0xFFFFFFFF;
                for (uint32_t r = 0; r < num_readers; ++r) {
                    const uint32_t v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(poll + r * 16)[0];
                    done = v < done ? v : done;
                }
                if (done + staging_buffers > k) {
                    return;
                }
                if (me == 0) {
                    forward();
                }
            }
        };
        for (uint32_t k = 0; k < Order::G; ++k) {
            uint32_t start, count;
            Order::share(me, k, start, count);
            if constexpr (staged) {
                if (k >= staging_buffers && count > 0) {
                    wait_free(k);
                }
            }
            for (uint32_t j = start; j < start + count; ++j) {
                const uint32_t u = Order::unit(ring_index, k, j);
                matrices();
                // staged: slice j / US of the group at its half of buffer k % staging_buffers
                const uint32_t first = staged ? (k % staging_buffers) * staging_group_pages +
                                                    (j / Order::US) * (staging_group_pages / 2) + (j % Order::US) * DT
                                              : u * DT;
                for (uint32_t b = 0; b < DT / DB; ++b) {
                    cbo.wait_front(DB);
                    for (uint32_t i = 0; i < DB; ++i) {
                        noc.async_write(
                            cbo, out_acc, page, {.offset_bytes = i * page}, {.page_id = first + b * DB + i});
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
            matrices();
            for (uint32_t b = 0; b < DT / DB; ++b) {
                cbo.wait_front(DB);
                for (uint32_t i = 0; i < DB; ++i) {
                    noc.async_write(cbo, out_acc, page, {.offset_bytes = i * page}, {.page_id = u * DT + b * DB + i});
                }
                noc.async_write_barrier();
                cbo.pop_front(DB);
            }
        }
    }
}
