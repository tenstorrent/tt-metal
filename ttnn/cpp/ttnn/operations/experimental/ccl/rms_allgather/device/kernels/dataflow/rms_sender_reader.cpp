// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "hostdevcommon/common_values.hpp"
#include "experimental/kernel_args.h"

// split REDUCE across cores
void kernel_main() {
    constexpr uint32_t num_blocks = get_arg(args::num_blocks);
    constexpr uint32_t num_x = get_arg(args::num_x);
    constexpr uint32_t num_y = get_arg(args::num_y);
    constexpr bool use_two_stage_reduce = get_arg(args::use_two_stage_reduce);
    constexpr uint32_t num_blocks_first_stage = get_arg(args::num_blocks_first_stage);
    constexpr uint32_t num_blocks_second_stage = get_arg(args::num_blocks_second_stage);
    constexpr uint32_t single_tile_size_bytes = get_arg(args::single_tile_size_bytes);
    // num_mcast_dests = num_x * num_y, the cell count of the multicast bounding
    // box. For non-rectangular shard grids this differs from num_blocks (the
    // worker count). The NoC ack counter must be credited against the
    // rectangle size or noc_async_write_barrier() will wait forever.
    constexpr uint32_t num_mcast_dests = get_arg(args::num_mcast_dests);

    Noc noc_obj;
    UnicastEndpoint remote_ep;
    DataflowBuffer cb_ex_partial2_obj(dfb::ex_partial2);
    DataflowBuffer cb_ex2_obj(dfb::ex2);
    DataflowBuffer cb_ex_external2_obj(dfb::ex_external2);
    DataflowBuffer cb_stats_reduced_obj(dfb::stats_reduced);  // [E[x], E[x^2]] local to sender
    DataflowBuffer cb_ex_global_obj(dfb::ex_global);          // [E[x], E[X^2]] global to all cores

    Semaphore<> post_reduce_sender_sem(sem::post_reduce_sender);
    Semaphore<> reduce_receiver_sem(sem::reduce_receiver);
    Semaphore<> reduce_sender_sem(sem::reduce_sender);
    Semaphore<> reduce_second_stage_sem(sem::reduce_second_stage);

    const uint32_t mcast_dest_noc_start_x = get_arg(args::mcast_dest_noc_start_x);
    const uint32_t mcast_dest_noc_start_y = get_arg(args::mcast_dest_noc_start_y);
    const uint32_t mcast_dest_noc_end_x = get_arg(args::mcast_dest_noc_end_x);
    const uint32_t mcast_dest_noc_end_y = get_arg(args::mcast_dest_noc_end_y);
    const uint32_t start_x = get_arg(args::start_x);
    const uint32_t start_y = get_arg(args::start_y);

    const auto in0_remote_noc_x = get_arg(args::mcast_noc_x);
    const auto in0_remote_noc_y = get_arg(args::mcast_noc_y);

    uint32_t remote_noc_x[num_blocks];
    uint32_t remote_noc_y[num_blocks];

    uint32_t x = start_x, y = start_y;
    for (uint32_t i = 0; i < num_blocks; ++i) {
        remote_noc_x[i] = in0_remote_noc_x[x];
        remote_noc_y[i] = in0_remote_noc_y[y];
        ++x;
        if (x == num_x) {
            x = 0;
            ++y;
            if (y == num_y) {
                y = 0;
            }
        }
    }

    const auto& global_reduce_sender = [&](auto& cb_partial,
                                           auto& cb_external,
                                           auto& cb_reduce_first_stage) __attribute__((always_inline)) {
        // global reduce
        // wait for local data ready
        cb_partial.wait_front(1);  // TODO test for layernorm

        // inc semaphore of other cores, tell other all-to-all workers to start
        if constexpr (num_blocks > 1) {
            reduce_sender_sem.set(VALID);
            reduce_receiver_sem.wait(num_blocks - 1);
            reduce_receiver_sem.set(0);
            // num_dests counts the multicast bounding-box cells excluding self,
            // not the worker count.
            reduce_sender_sem.set_multicast(
                noc_obj,
                mcast_dest_noc_start_x,
                mcast_dest_noc_start_y,
                mcast_dest_noc_end_x,
                mcast_dest_noc_end_y,
                num_mcast_dests - 1);
        }

        // read data from other cores - first stage reduce
        uint32_t l1_read_addr_ex_par = cb_partial.get_read_ptr();
        // read from both stage
        // first stage
        cb_external.reserve_back(num_blocks_first_stage);
        uint32_t write_offset = 0;
        for (uint32_t block = 0; block < num_blocks_first_stage; ++block) {
            noc_obj.async_read<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                remote_ep,
                cb_external,
                single_tile_size_bytes,
                {.noc_x = remote_noc_x[block], .noc_y = remote_noc_y[block], .addr = l1_read_addr_ex_par},
                {.offset_bytes = write_offset});
            write_offset += single_tile_size_bytes;
        }
        l1_read_addr_ex_par += single_tile_size_bytes;
        noc_obj.async_read_barrier();
        cb_external.push_back(num_blocks_first_stage);
        // The push moved the write pointer past the first-stage partials.
        write_offset = 0;

        // sync with second-stage all-to-all workers
        if constexpr (use_two_stage_reduce) {
            uint32_t l1_read_addr_ex = cb_reduce_first_stage.get_read_ptr();
            uint32_t block_index_stride = num_x;
            reduce_second_stage_sem.wait(num_blocks_second_stage - 1);
            reduce_second_stage_sem.set(0);

            uint32_t curr_block_index = block_index_stride;
            for (uint32_t block = 0; block < num_blocks_second_stage - 1; ++block) {
                noc_obj.async_read<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                    remote_ep,
                    cb_external,
                    single_tile_size_bytes,
                    {.noc_x = remote_noc_x[curr_block_index],
                     .noc_y = remote_noc_y[curr_block_index],
                     .addr = l1_read_addr_ex},
                    {.offset_bytes = write_offset});
                write_offset += single_tile_size_bytes;
                curr_block_index += block_index_stride;
            }
            l1_read_addr_ex += single_tile_size_bytes;
            noc_obj.async_read_barrier();
            cb_external.push_back(
                (num_blocks_second_stage - 1));  // push back partials from all cores -> compute can start reducing now
        }
        cb_partial.pop_front(1);
    };
    global_reduce_sender(cb_ex_partial2_obj, cb_ex_external2_obj, cb_ex2_obj);

    const auto& global_semaphore_set = [&]() __attribute__((always_inline)) {
        post_reduce_sender_sem.set(VALID);

        // num_dests counts the multicast bounding-box cells (loopback includes
        // self), not the worker count.
        post_reduce_sender_sem.set_multicast<NocOptions::MCAST_INCL_SRC>(
            noc_obj,
            mcast_dest_noc_start_x,
            mcast_dest_noc_start_y,
            mcast_dest_noc_end_x,
            mcast_dest_noc_end_y,
            num_mcast_dests);
        noc_obj.async_write_barrier();
    };

    const auto& post_global_reduce_sender = [&](auto& cb_ex, auto& cb_ex_global_arg)
                                                __attribute__((always_inline)) {
                                                    // num_dests counts the multicast bounding-box cells
                                                    // (loopback includes self), not the worker count.
                                                    noc_obj.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                                                        cb_ex,
                                                        read_ptr_view(cb_ex_global_arg),
                                                        single_tile_size_bytes,
                                                        num_mcast_dests,
                                                        {},
                                                        {.noc_x_start = mcast_dest_noc_start_x,
                                                         .noc_y_start = mcast_dest_noc_start_y,
                                                         .noc_x_end = mcast_dest_noc_end_x,
                                                         .noc_y_end = mcast_dest_noc_end_y},
                                                        false);
                                                    noc_obj.async_write_barrier();
                                                };
    cb_stats_reduced_obj.wait_front(1);
    cb_ex_global_obj.reserve_back(1);
    post_global_reduce_sender(cb_stats_reduced_obj, cb_ex_global_obj);
    cb_ex_global_obj.push_back(1);
    cb_stats_reduced_obj.pop_front(1);
    global_semaphore_set();
}
