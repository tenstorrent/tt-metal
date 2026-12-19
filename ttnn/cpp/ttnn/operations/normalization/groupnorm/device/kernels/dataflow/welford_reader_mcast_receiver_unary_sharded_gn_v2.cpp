// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "welford_combine.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "ckernel.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t num_batches = get_arg(args::num_batches);

    constexpr std::uint32_t per_core_N = get_arg(args::per_core_N);
    const std::uint32_t per_core_N_bytes = get_arg(args::per_core_N_bytes);
    const std::uint32_t per_core_N_bytes_with_stride = get_arg(args::per_core_N_bytes_with_stride);
    constexpr std::uint32_t per_core_M = get_arg(args::per_core_M);
    constexpr std::uint32_t tile_height = get_arg(args::tile_height);

    // These are numbers in absolute terms, on a per group, per batch without tiling
    constexpr uint32_t block_hw = get_arg(args::block_hw);
    constexpr uint32_t num_groups = get_arg(args::num_groups);
    constexpr uint32_t tile_width = get_arg(args::tile_width);
    // When set, stats DFBs hold fp32; the Welford combine reads/writes them as float not bf16.
    constexpr bool stats_is_fp32 = get_arg(args::stats_is_fp32) != 0;

    const auto mcast_sender_noc_x = get_arg(args::mcast_sender_noc_x);
    const auto mcast_sender_noc_y = get_arg(args::mcast_sender_noc_y);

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
    DataflowBuffer dfb_out0(dfb::out0);

#if defined(TILIZE_IN) and not defined(READER_REPACK)
    // The input shard is already in L1. Compute tilizes it without waiting but pops every page, so mark the
    // whole shard present here to keep in0's counts balanced.
    constexpr uint16_t in0_pages = per_core_M * per_core_N;
    dfb_in0.reserve_back(in0_pages);
    dfb_in0.push_back(in0_pages);
#endif

    constexpr std::uint32_t single_tile_size_bytes = get_tile_size(dfb::ex_partial);

    // This is the stride between two consecutive local means/variances in the dfb_ex_partial
    constexpr uint32_t local_stride = 2;
    constexpr uint32_t single_row_size_bytes = single_tile_size_bytes / tile_height;
    constexpr uint32_t local_stride_per_group = local_stride * single_row_size_bytes;
    // Combine overload picked by pointer type: const float* -> fp32 combine, volatile uint16_t* -> bf16.
    using stats_read_t = std::conditional_t<stats_is_fp32, const float, volatile uint16_t>;
    using stats_write_t = std::conditional_t<stats_is_fp32, float, uint16_t>;

#if defined(READER_REPACK) and defined(TILIZE_IN)
    const std::uint32_t in0_l1_read_addr = dfb_in0.get_read_ptr();
    std::uint32_t src_addr_in0 = in0_l1_read_addr;
    const UnicastEndpoint self_ep;
    for (std::uint32_t m = 0; m < per_core_M; ++m) {
        dfb_repack.reserve_back(per_core_N);
        std::uint32_t l1_write_addr_repack = dfb_repack.get_write_ptr();
        for (std::uint32_t i = 0; i < tile_height; ++i) {
            noc.async_read(
                self_ep,
                CoreLocalMem<std::uint32_t>(l1_write_addr_repack),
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

    for (std::uint32_t i = 0; i < num_batches; ++i) {
        // Read mean and variance arrays from dfb_ex_partial, then combine using Welford
        // wait for local data ready
        dfb_ex_partial.wait_front(2);
        auto local_means_ptr = dfb_ex_partial.get_read_ptr();
        auto local_vars_ptr = local_means_ptr + single_tile_size_bytes;

        dfb_ex_global.reserve_back(2 * num_groups);
        auto global_means_ptr = dfb_ex_global.get_write_ptr();
        auto global_vars_ptr = global_means_ptr + single_tile_size_bytes;

        for (uint32_t m = 0; m < num_groups; ++m) {
            auto* p_local_means = reinterpret_cast<stats_read_t*>(local_means_ptr);
            auto* p_local_vars = reinterpret_cast<stats_read_t*>(local_vars_ptr);

#ifdef WELFORD_SFPU_LOCAL_COMBINE
            const auto local_result =
                make_welford_stats(p_local_means[0], p_local_vars[0], block_hw * tile_width * tile_width);
#else
            const auto local_result =
                combine_welford_stats<tile_width, block_hw * tile_width, local_stride>(p_local_means, p_local_vars);
#endif

            // Write this to dfb_ex_global
            auto* p_global_means = reinterpret_cast<volatile stats_write_t*>(global_means_ptr);
            auto* p_global_vars = reinterpret_cast<volatile stats_write_t*>(global_vars_ptr);
            p_global_means[0] = local_result.mean;
            p_global_vars[0] = local_result.variance;

            // A RISC-V store can retire before it lands in L1. load_blocking reads the mean and variance
            // back, which makes those stores land before the sender NoC-reads these addresses.
            (void)ckernel::load_blocking(p_global_means);
            (void)ckernel::load_blocking(p_global_vars);

            // Signal to sender that our partial data is ready
            reduce_receiver_sem.up(noc, mcast_sender_noc_x, mcast_sender_noc_y, 1);

            // Wait for sender to signal that it has sent the global data
            reduce_sender_sem.wait(VALID);
            reduce_sender_sem.set(INVALID);

            local_means_ptr += local_stride_per_group;
            local_vars_ptr += local_stride_per_group;
            global_means_ptr += 2 * single_tile_size_bytes;
            global_vars_ptr += 2 * single_tile_size_bytes;
        }

        dfb_ex_partial.pop_front(2);
        dfb_ex_global.push_back(2 * num_groups);
    }

#if defined(READER_REPACK) and defined(UNTILIZE_OUT)
    std::uint32_t l1_write_addr_repack = dfb_out0.get_write_ptr();
    for (std::uint32_t m = 0; m < per_core_M; ++m) {
        dfb_repack_out.wait_front(per_core_N);
        const std::uint32_t repack_l1_read_addr = dfb_repack_out.get_read_ptr();
        std::uint32_t src_addr_repack = repack_l1_read_addr;
        const UnicastEndpoint repack_self_ep;
        for (std::uint32_t i = 0; i < tile_height; ++i) {
            noc.async_read(
                repack_self_ep,
                CoreLocalMem<std::uint32_t>(l1_write_addr_repack),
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

#if not(defined(READER_REPACK) and defined(UNTILIZE_OUT))
    // out0 is the output shard. Compute pushes the whole block into it and nothing reads it as a stream, so
    // drain it here once compute is done. Skipped where compute pushes nothing into out0 (repack writes it
    // directly).
    constexpr uint16_t out0_pages = per_core_M * per_core_N;
    dfb_out0.wait_front(out0_pages);
    dfb_out0.pop_front(out0_pages);
#endif
}
