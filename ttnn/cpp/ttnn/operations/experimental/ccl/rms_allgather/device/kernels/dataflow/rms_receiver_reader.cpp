// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc_semaphore.h"
#include "hostdevcommon/common_values.hpp"
#include "experimental/kernel_args.h"

// split REDUCE across cores
void kernel_main() {
    constexpr uint32_t num_blocks = get_arg(args::num_blocks);
    constexpr bool is_all_to_all_worker = get_arg(args::is_all_to_all_worker) == 1;
    constexpr uint32_t num_x = get_arg(args::num_x);
    constexpr uint32_t num_y = get_arg(args::num_y);
    constexpr bool use_two_stage_reduce = get_arg(args::use_two_stage_reduce);
    constexpr uint32_t num_blocks_first_stage = get_arg(args::num_blocks_first_stage);
    constexpr uint32_t num_blocks_second_stage = get_arg(args::num_blocks_second_stage);
    constexpr uint32_t single_tile_size_bytes = get_arg(args::single_tile_size_bytes);

    Noc noc_obj;
    UnicastEndpoint remote_ep;
    DataflowBuffer cb_ex_partial2_obj(dfb::ex_partial2);  // E[(x-E[x])^2] partial reduce
    DataflowBuffer cb_ex2_obj(dfb::ex2);                  // E[(x-E[x])^2] global reduce
    DataflowBuffer cb_ex_external2_obj(dfb::ex_external2);
    DataflowBuffer cb_ex_global_obj(dfb::ex_global);  // [E[x], E[X^2]] global to all cores

    Semaphore<> post_reduce_sender_sem(sem::post_reduce_sender);
    Semaphore<> reduce_second_stage_sem(sem::reduce_second_stage);
    Semaphore<> reduce_receiver_sem(sem::reduce_receiver);
    Semaphore<> reduce_sender_sem(sem::reduce_sender);

    post_reduce_sender_sem.set(INVALID);

    const uint32_t all_to_all_tile_offset_bytes = get_arg(args::all_to_all_tile_offset_bytes);
    const bool is_second_stage_reader = get_arg(args::is_second_stage_reader);
    const uint32_t start_x = get_arg(args::start_x);
    const uint32_t start_y = get_arg(args::start_y);
    const auto in0_remote_noc_x = get_arg(args::mcast_noc_x);
    const auto in0_remote_noc_y = get_arg(args::mcast_noc_y);

    constexpr uint32_t num_first_stage_addrs = is_all_to_all_worker ? num_blocks_first_stage : 1;
    constexpr uint32_t num_second_stage_addrs = is_all_to_all_worker ? num_blocks_second_stage : 1;
    uint32_t remote_noc_x_first_stage[num_first_stage_addrs];
    uint32_t remote_noc_y_first_stage[num_first_stage_addrs];
    uint32_t remote_noc_x_second_stage[num_second_stage_addrs];
    uint32_t remote_noc_y_second_stage[num_second_stage_addrs];
    if constexpr (is_all_to_all_worker) {
        if constexpr (use_two_stage_reduce) {
            uint32_t x = start_x, y = start_y;
            for (uint32_t i = 0; i < num_blocks_first_stage; ++i) {
                remote_noc_x_first_stage[i] = in0_remote_noc_x[x];
                remote_noc_y_first_stage[i] = in0_remote_noc_y[y];
                ++x;
                if (x == num_x) {
                    x = 0;
                }
            }
            x = start_x;
            y = 0;
            for (uint32_t i = 0; i < num_blocks_second_stage; ++i) {
                remote_noc_x_second_stage[i] = in0_remote_noc_x[x];
                remote_noc_y_second_stage[i] = in0_remote_noc_y[y];
                ++y;
            }
        } else {
            uint32_t x = start_x, y = start_y;
            for (uint32_t i = 0; i < num_blocks; ++i) {
                remote_noc_x_first_stage[i] = in0_remote_noc_x[x];
                remote_noc_y_first_stage[i] = in0_remote_noc_y[y];
                ++x;
                if (x == num_x) {
                    x = 0;
                    ++y;
                    if (y == num_y) {
                        y = 0;
                    }
                }
            }
        }
    } else {
        remote_noc_x_first_stage[0] = in0_remote_noc_x[0];
        remote_noc_y_first_stage[0] = in0_remote_noc_y[0];
        remote_noc_x_second_stage[0] = in0_remote_noc_x[0];
        remote_noc_y_second_stage[0] = in0_remote_noc_y[0];
    }

    // global reduce
    // wait for local data ready
    cb_ex_partial2_obj.wait_front(1);

    // inc mcast sender
    reduce_sender_sem.set(INVALID);
    reduce_receiver_sem.up(noc_obj, in0_remote_noc_x[0], in0_remote_noc_y[0], 1);
    reduce_sender_sem.wait(VALID);

    if constexpr (is_all_to_all_worker) {
        // read data from other cores - reduce first stage
        uint32_t l1_read_addr_ex_par = cb_ex_partial2_obj.get_read_ptr();
        l1_read_addr_ex_par += all_to_all_tile_offset_bytes;
        // read data from other cores - second stage reduce
        uint32_t l1_read_addr_ex = 0;
        [[maybe_unused]] uint32_t block_index_stride = 0;
        if constexpr (use_two_stage_reduce) {
            l1_read_addr_ex = cb_ex2_obj.get_read_ptr();
            block_index_stride = num_x;
        }
        cb_ex_external2_obj.reserve_back(num_blocks_first_stage);
        uint32_t write_offset = 0;

        for (uint32_t block = 0; block < num_blocks_first_stage; block++) {
            noc_obj.async_read<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                remote_ep,
                cb_ex_external2_obj,
                single_tile_size_bytes,
                {.noc_x = remote_noc_x_first_stage[block],
                 .noc_y = remote_noc_y_first_stage[block],
                 .addr = l1_read_addr_ex_par},
                {.offset_bytes = write_offset});
            write_offset += single_tile_size_bytes;
        }
        l1_read_addr_ex_par += single_tile_size_bytes;
        noc_obj.async_read_barrier();
        cb_ex_external2_obj.push_back(num_blocks_first_stage);
        // The push moved the write pointer past the first-stage partials.
        write_offset = 0;

        // read data from other cores - reduce first stage
        if constexpr (use_two_stage_reduce) {
            if (is_second_stage_reader) {  // gather data from a column of cores (if row major)
                reduce_second_stage_sem.wait(num_blocks_second_stage - 1);
                reduce_second_stage_sem.set(0);
                // read data from other cores - second stage reduce
                for (uint32_t block = 0; block < num_blocks_second_stage - 1; ++block) {
                    noc_obj.async_read<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                        remote_ep,
                        cb_ex_external2_obj,
                        single_tile_size_bytes,
                        {.noc_x = remote_noc_x_second_stage[block + 1],
                         .noc_y = remote_noc_y_second_stage[block + 1],
                         .addr = l1_read_addr_ex},
                        {.offset_bytes = write_offset});
                    write_offset += single_tile_size_bytes;
                }
                l1_read_addr_ex += single_tile_size_bytes;
                noc_obj.async_read_barrier();
                cb_ex_external2_obj.push_back(num_blocks_second_stage - 1);
            }
        }

        // sync with the gather worker
        cb_ex2_obj.wait_front(1);
        reduce_second_stage_sem.up(noc_obj, remote_noc_x_second_stage[0], remote_noc_y_second_stage[0], 1);
    }
    cb_ex_partial2_obj.pop_front(1);
    // Signal the compute kernel cb_ex_global ready
    cb_ex_global_obj.reserve_back(1);
    post_reduce_sender_sem.wait(VALID);
    cb_ex_global_obj.push_back(1);
    cb_ex2_obj.pop_front(1);
}
