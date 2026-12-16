// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"

// split REDUCE across cores
void kernel_main() {
    constexpr uint32_t num_batch_group = get_arg(args::num_batch_group);

    constexpr uint32_t per_core_N = get_arg(args::per_core_N);
    const uint32_t per_core_N_bytes = get_arg(args::per_core_N_bytes);
    const uint32_t per_core_N_bytes_with_stride = get_arg(args::per_core_N_bytes_with_stride);
    constexpr uint32_t per_core_M = get_arg(args::per_core_M);
    constexpr uint32_t tile_height = get_arg(args::tile_height);

    const uint32_t mcast_sender_noc_x = get_arg(args::mcast_sender_noc_x);
    const uint32_t mcast_sender_noc_y = get_arg(args::mcast_sender_noc_y);

    const Noc noc;
    Semaphore<> reduce_receiver_sem(sem::reduce_receiver);
    Semaphore<> reduce_sender_sem(sem::reduce_sender);
    DataflowBuffer dfb_ex_partial(dfb::ex_partial);
    DataflowBuffer dfb_ex_global(dfb::ex_global);
    DataflowBuffer dfb_in0(dfb::in0);
#ifdef READER_REPACK
    DataflowBuffer dfb_repack(dfb::repack);
    DataflowBuffer dfb_repack_out(dfb::repack_out);
#endif
    // Tile output with both gamma and beta: compute owns out0 (see the program factory), so it
    // isn't bound here.
#if defined(UNTILIZE_OUT) or not(defined(FUSE_GAMMA) and defined(FUSE_BETA))
    DataflowBuffer dfb_out0(dfb::out0);
#endif

#if defined(TILIZE_IN) and not defined(READER_REPACK)
    // The input shard is already in L1. Compute tilizes it without waiting but pops every page, so mark the
    // whole shard present here to keep in0's counts balanced.
    constexpr uint16_t in0_pages = per_core_M * per_core_N;
    dfb_in0.reserve_back(in0_pages);
    dfb_in0.push_back(in0_pages);
#endif

#if defined(READER_REPACK) and defined(TILIZE_IN)
    const uint32_t in0_l1_read_addr = dfb_in0.get_read_ptr();
    uint32_t src_addr_in0 = in0_l1_read_addr;
    const UnicastEndpoint self_ep;
    for (uint32_t m = 0; m < per_core_M; ++m) {
        dfb_repack.reserve_back(per_core_N);
        uint32_t l1_write_addr_repack = dfb_repack.get_write_ptr();
        for (uint32_t i = 0; i < tile_height; ++i) {
            noc.async_read(
                self_ep,
                CoreLocalMem<uint32_t>(l1_write_addr_repack),
                per_core_N_bytes,
                {.noc_x = my_x[0], .noc_y = my_y[0], .addr = src_addr_in0},
                {});
            src_addr_in0 += per_core_N_bytes;
            l1_write_addr_repack += per_core_N_bytes_with_stride;
        }
        noc.async_read_barrier();
        dfb_repack.push_back(per_core_N);
    }
#endif

    for (uint32_t i = 0; i < num_batch_group; ++i) {
        for (uint32_t j = 0; j < 2; ++j) {
            dfb_ex_partial.wait_front(1);
            reduce_sender_sem.set(INVALID);
            dfb_ex_global.reserve_back(1);
            reduce_receiver_sem.up(noc, mcast_sender_noc_x, mcast_sender_noc_y, 1);
            reduce_sender_sem.wait(VALID);
            dfb_ex_global.push_back(1);
            dfb_ex_partial.pop_front(1);
        }
    }

#if defined(READER_REPACK) and defined(UNTILIZE_OUT)
    uint32_t l1_write_addr_repack = dfb_out0.get_write_ptr();
    for (uint32_t m = 0; m < per_core_M; ++m) {
        dfb_repack_out.wait_front(per_core_N);
        const uint32_t repack_l1_read_addr = dfb_repack_out.get_read_ptr();
        uint32_t src_addr_repack = repack_l1_read_addr;
        const UnicastEndpoint repack_self_ep;
        for (uint32_t i = 0; i < tile_height; ++i) {
            noc.async_read(
                repack_self_ep,
                CoreLocalMem<uint32_t>(l1_write_addr_repack),
                per_core_N_bytes,
                {.noc_x = my_x[0], .noc_y = my_y[0], .addr = src_addr_repack},
                {});
            src_addr_repack += per_core_N_bytes_with_stride;
            l1_write_addr_repack += per_core_N_bytes;
        }
        noc.async_read_barrier();
        dfb_repack_out.pop_front(per_core_N);
    }
#endif

#if not(defined(READER_REPACK) and defined(UNTILIZE_OUT)) and \
    not(not defined(UNTILIZE_OUT) and defined(FUSE_GAMMA) and defined(FUSE_BETA))
    // out0 is the output shard. Compute pushes the whole block into it and nothing reads it as a stream, so
    // drain it here once compute is done. Skipped where compute pushes nothing into out0 (repack writes it
    // directly) and where compute owns it (tile output with both gamma and beta).
    constexpr uint16_t out0_pages = per_core_M * per_core_N;
    dfb_out0.wait_front(out0_pages);
    dfb_out0.pop_front(out0_pages);
#endif
}
