// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "experimental/kernel_args.h"
#include "matmul_wo_ring_common.h"

void kernel_main() {
    // Compile time arguments
    constexpr uint32_t num_cores = get_arg(args::num_cores);

    // DFBs. s2c_in2 is this collector's shard of the partials, which the DRAM cores write into.
    DataflowBuffer cb_s2c_in2(dfb::s2c_in2);
#ifdef ARCH_QUASAR
    DataflowBuffer cb_s2c_out(dfb::s2c_out);
#endif

    // Constants for the kernel
    constexpr uint32_t num_w_tiles_w = matmul_wo_ring::NUM_W_TILES_W;
    constexpr uint32_t num_n_tiles_per_iter = matmul_wo_ring::N_TILES_PER_ITER;
    constexpr uint32_t max_num_tiles_h = matmul_wo_ring::MAX_K_TILES_PER_CORE;
    constexpr uint32_t num_iters = num_w_tiles_w / num_n_tiles_per_iter;

    //-------------------------------------------------------------------------
    // Collector core
    //-------------------------------------------------------------------------
    Semaphore<> my_semaphore(sem::reduce);
    uint32_t semaphore_value = num_cores;

    for (uint32_t iter_id = 0; iter_id < num_iters; ++iter_id) {
        cb_s2c_in2.reserve_back(num_cores);

        // Wait for all 12 cores to send their data to this core
        my_semaphore.wait_min(semaphore_value);
        cb_s2c_in2.push_back(num_cores);
        semaphore_value += num_cores;
    }
#ifdef ARCH_QUASAR
    // Quasar firmware waits at exit until every bound DFB is empty: retire the output shard the compute packed.
    cb_s2c_out.wait_front(num_iters);
    cb_s2c_out.pop_front(num_iters);
#endif
}
