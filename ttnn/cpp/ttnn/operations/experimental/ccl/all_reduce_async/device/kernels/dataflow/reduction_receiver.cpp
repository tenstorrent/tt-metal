// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <optional>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////
    constexpr uint32_t total_num_reduction_tiles = get_arg(args::total_num_reduction_tiles);
    constexpr bool fuse_residual = get_arg(args::fuse_residual) != 0;
    constexpr uint32_t num_residual_tiles = get_arg(args::num_residual_tiles);
    constexpr uint32_t num_out_tiles = get_arg(args::num_out_tiles);

    // runtime args
    const uint32_t has_work = get_arg(args::has_work);
    if (has_work == 0) {
        return;
    }

    GlobalSemaphore out_ready_sem(global_sem::semaphore);
    const uint32_t out_ready_sem_wait_value = get_arg(args::out_ready_sem_wait_value);

    DataflowBuffer cb(dfb::reduction);
    DataflowBuffer cb_out(dfb::out);
    std::optional<DataflowBufferAnyPattern> cb_res;

    // 0. Fused residual: its shard is already resident in L1 (DFB borrowed from the residual tensor), just publish it
    if constexpr (fuse_residual) {
        cb_res.emplace(*dfb::get_token_if_present<"residual">());
        cb_res->push_back(num_residual_tiles);
    }

    // 1. Wait for signal from All-Gather worker
    out_ready_sem.wait(out_ready_sem_wait_value);

    // 2. Signal compute kernel to start processing
    cb.push_back(total_num_reduction_tiles);
    out_ready_sem.set(0);

    // 3. Acknowledge the reduced tiles. The output DFB is the output shard, so popping keeps the data.
    cb_out.wait_front(num_out_tiles);
    cb_out.pop_front(num_out_tiles);
}
