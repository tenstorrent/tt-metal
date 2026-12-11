// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "welford_combine.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_mcast_cores = get_arg(args::num_mcast_cores);
    constexpr uint32_t num_batches = get_arg(args::num_batches);

    constexpr uint32_t per_core_N = get_arg(args::per_core_N);
    const uint32_t per_core_N_bytes = get_arg(args::per_core_N_bytes);
    const uint32_t per_core_N_bytes_with_stride = get_arg(args::per_core_N_bytes_with_stride);
    constexpr uint32_t per_core_M = get_arg(args::per_core_M);
    constexpr uint32_t tile_height = get_arg(args::tile_height);

    // These are numbers in absolute terms, on a per group, per batch, per core with tiling
    constexpr uint32_t block_hw = get_arg(args::block_hw);
    constexpr uint32_t num_groups = get_arg(args::num_groups);
    constexpr uint32_t tile_width = get_arg(args::tile_width);
    // When set, stats DFBs hold fp32; the Welford combine reads/writes them as float not bf16, and the cross-core
    // stride is in fp32 elements.
    constexpr bool stats_is_fp32 = get_arg(args::stats_is_fp32) != 0;

    const bool has_mcast_first_group = get_arg(args::has_mcast_first_group) == 1;
    const bool has_mcast_last_group = get_arg(args::has_mcast_last_group) == 1;

    // mid mcast group
    const uint32_t mcast_dest_noc_start_x = get_arg(args::mcast_dest_noc_start_x);
    const uint32_t mcast_dest_noc_start_y = get_arg(args::mcast_dest_noc_start_y);
    const uint32_t mcast_dest_noc_end_x = get_arg(args::mcast_dest_noc_end_x);
    const uint32_t mcast_dest_noc_end_y = get_arg(args::mcast_dest_noc_end_y);
    const uint32_t num_mcast_cores_mid_group = get_arg(args::num_mcast_cores_mid_group);

    // first mcast group
    uint32_t mcast_first_group_dest_noc_start_x = 0;
    uint32_t mcast_first_group_dest_noc_start_y = 0;
    uint32_t mcast_first_group_dest_noc_end_x = 0;
    uint32_t mcast_first_group_dest_noc_end_y = 0;
    // last mcast group
    uint32_t mcast_last_group_dest_noc_start_x = 0;
    uint32_t mcast_last_group_dest_noc_start_y = 0;
    uint32_t mcast_last_group_dest_noc_end_x = 0;
    uint32_t mcast_last_group_dest_noc_end_y = 0;

    // NOC x / y of every core in the mcast group, the sender first.
    const auto noc_coord_x = get_arg(args::noc_coord_x);
    const auto noc_coord_y = get_arg(args::noc_coord_y);

    // number of cores in mcast groups
    uint32_t num_mcast_cores_first_group = 0;
    uint32_t num_mcast_cores_last_group = 0;

    // first and last group noc addrs are specified inline via coordinates in multicast write calls

    if (has_mcast_first_group and has_mcast_last_group) {
        mcast_first_group_dest_noc_start_x = get_arg(args::mcast_first_group_dest_noc_start_x);
        mcast_first_group_dest_noc_start_y = get_arg(args::mcast_first_group_dest_noc_start_y);
        mcast_first_group_dest_noc_end_x = get_arg(args::mcast_first_group_dest_noc_end_x);
        mcast_first_group_dest_noc_end_y = get_arg(args::mcast_first_group_dest_noc_end_y);
        num_mcast_cores_first_group = get_arg(args::num_mcast_cores_first_group);

        mcast_last_group_dest_noc_start_x = get_arg(args::mcast_last_group_dest_noc_start_x);
        mcast_last_group_dest_noc_start_y = get_arg(args::mcast_last_group_dest_noc_start_y);
        mcast_last_group_dest_noc_end_x = get_arg(args::mcast_last_group_dest_noc_end_x);
        mcast_last_group_dest_noc_end_y = get_arg(args::mcast_last_group_dest_noc_end_y);
        num_mcast_cores_last_group = get_arg(args::num_mcast_cores_last_group);
    } else if (has_mcast_first_group and not has_mcast_last_group) {
        mcast_first_group_dest_noc_start_x = get_arg(args::mcast_first_group_dest_noc_start_x);
        mcast_first_group_dest_noc_start_y = get_arg(args::mcast_first_group_dest_noc_start_y);
        mcast_first_group_dest_noc_end_x = get_arg(args::mcast_first_group_dest_noc_end_x);
        mcast_first_group_dest_noc_end_y = get_arg(args::mcast_first_group_dest_noc_end_y);
        num_mcast_cores_first_group = get_arg(args::num_mcast_cores_first_group);
    } else if (not has_mcast_first_group and has_mcast_last_group) {
        mcast_last_group_dest_noc_start_x = get_arg(args::mcast_last_group_dest_noc_start_x);
        mcast_last_group_dest_noc_start_y = get_arg(args::mcast_last_group_dest_noc_start_y);
        mcast_last_group_dest_noc_end_x = get_arg(args::mcast_last_group_dest_noc_end_x);
        mcast_last_group_dest_noc_end_y = get_arg(args::mcast_last_group_dest_noc_end_y);
        num_mcast_cores_last_group = get_arg(args::num_mcast_cores_last_group);
    }

    const bool has_mid_receivers = num_mcast_cores_mid_group != 0;
    const bool has_first_receivers = has_mcast_first_group && num_mcast_cores_first_group != 0;

    const Noc noc;
    Semaphore<> reduce_receiver_sem(sem::reduce_receiver);
    Semaphore<> reduce_sender_sem(sem::reduce_sender);
    reduce_sender_sem.set(VALID);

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

    constexpr uint32_t single_tile_size_bytes = get_tile_size(dfb::ex_partial);
    // This is the stride between two consecutive local means/variances in the dfb_ex_partial
    constexpr uint32_t local_stride = 2;
    // Each core's statistic goes in its own slot, one NoC read apart. A slot must also hold a whole value:
    // Quasar's NoC read alignment is 1 byte, smaller than a bf16 / fp32 statistic.
    constexpr uint32_t stats_elem_size = stats_is_fp32 ? 4 : 2;
    constexpr uint32_t stats_slot_bytes =
        NOC_L1_READ_ALIGNMENT_BYTES > stats_elem_size ? NOC_L1_READ_ALIGNMENT_BYTES : stats_elem_size;
    constexpr uint32_t global_stride = stats_slot_bytes / stats_elem_size;
    // Combine overload picked by pointer type: const float* -> fp32 combine, volatile uint16_t* -> bf16.
    using stats_read_t = std::conditional_t<stats_is_fp32, const float, volatile uint16_t>;
    using stats_write_t = std::conditional_t<stats_is_fp32, float, uint16_t>;
    constexpr uint32_t single_row_size_bytes = single_tile_size_bytes / tile_height;
    constexpr uint32_t local_stride_per_group = local_stride * single_row_size_bytes;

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
                {.noc_x = my_x[noc.get_noc_id()], .noc_y = my_y[noc.get_noc_id()], .addr = src_addr_in0},
                {});
            src_addr_in0 += per_core_N_bytes;
            l1_write_addr_repack += per_core_N_bytes_with_stride;
        }
        noc.async_read_barrier();
        dfb_repack.push_back(per_core_N);
    }
#endif

    for (uint32_t m = 0; m < num_batches; ++m) {
        // Read mean and variance arrays from dfb_ex_partial, then combine using Welford

        // wait for local data ready
        dfb_ex_partial.wait_front(2);
        auto local_means_ptr = dfb_ex_partial.get_read_ptr();
        auto local_vars_ptr = local_means_ptr + single_tile_size_bytes;

        dfb_ex_global.reserve_back(2 * num_groups);
        auto global_means_ptr = dfb_ex_global.get_write_ptr();
        auto global_vars_ptr = global_means_ptr + single_tile_size_bytes;

        for (uint32_t group = 0; group < num_groups; ++group) {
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

            if constexpr (num_mcast_cores > 1) {
                // wait for all other cores data ready
                reduce_receiver_sem.wait(num_mcast_cores - 1);
                reduce_receiver_sem.set(0);

                const UnicastEndpoint remote_ep;
                for (uint32_t i = 1; i < num_mcast_cores; ++i) {
                    noc.async_read<NocOptions::DEFAULT, stats_slot_bytes>(
                        remote_ep,
                        CoreLocalMem<uint32_t>(global_means_ptr + (i * stats_slot_bytes)),
                        stats_slot_bytes,
                        {.noc_x = noc_coord_x[i], .noc_y = noc_coord_y[i], .addr = global_means_ptr},
                        {});
                    noc.async_read<NocOptions::DEFAULT, stats_slot_bytes>(
                        remote_ep,
                        CoreLocalMem<uint32_t>(global_vars_ptr + (i * stats_slot_bytes)),
                        stats_slot_bytes,
                        {.noc_x = noc_coord_x[i], .noc_y = noc_coord_y[i], .addr = global_vars_ptr},
                        {});
                }
                noc.async_read_barrier();
            }

            // Read dfb_ex_global through read-typed views; the writes below reuse the write-typed pointers (same L1
            // addresses).
            auto* p_global_means_read = reinterpret_cast<stats_read_t*>(global_means_ptr);
            auto* p_global_vars_read = reinterpret_cast<stats_read_t*>(global_vars_ptr);
            auto global_result =
                combine_welford_stats<num_mcast_cores, block_hw * tile_width * tile_height, global_stride>(
                    p_global_means_read, p_global_vars_read);

            // Write this to dfb_ex_global
            p_global_means[0] = global_result.mean;
            p_global_vars[0] = global_result.variance;

            // A RISC-V store can retire before it lands in L1. welford_store_drain makes the mean and
            // variance stores land before the NoC multicast reads this L1.
            welford_store_drain(p_global_means);
            welford_store_drain(p_global_vars);

            // mcast to other cores
            if constexpr (num_mcast_cores > 1) {
                const uint32_t global_means_offset = global_means_ptr - dfb_ex_global.get_write_ptr();
                if (has_mid_receivers) {
                    noc.async_write_multicast(
                        CoreLocalMem<uint32_t>(global_means_ptr),
                        dfb_ex_global,
                        2 * single_tile_size_bytes,
                        num_mcast_cores_mid_group,
                        {},
                        {.noc_x_start = mcast_dest_noc_start_x,
                         .noc_y_start = mcast_dest_noc_start_y,
                         .noc_x_end = mcast_dest_noc_end_x,
                         .noc_y_end = mcast_dest_noc_end_y,
                         .offset_bytes = global_means_offset},
                        true);
                    reduce_sender_sem.set_multicast(
                        noc,
                        mcast_dest_noc_start_x,
                        mcast_dest_noc_start_y,
                        mcast_dest_noc_end_x,
                        mcast_dest_noc_end_y,
                        num_mcast_cores_mid_group,
                        false);
                }

                if (has_first_receivers) {
                    noc.async_write_multicast(
                        CoreLocalMem<uint32_t>(global_means_ptr),
                        dfb_ex_global,
                        2 * single_tile_size_bytes,
                        num_mcast_cores_first_group,
                        {},
                        {.noc_x_start = mcast_first_group_dest_noc_start_x,
                         .noc_y_start = mcast_first_group_dest_noc_start_y,
                         .noc_x_end = mcast_first_group_dest_noc_end_x,
                         .noc_y_end = mcast_first_group_dest_noc_end_y,
                         .offset_bytes = global_means_offset},
                        true);
                    reduce_sender_sem.set_multicast(
                        noc,
                        mcast_first_group_dest_noc_start_x,
                        mcast_first_group_dest_noc_start_y,
                        mcast_first_group_dest_noc_end_x,
                        mcast_first_group_dest_noc_end_y,
                        num_mcast_cores_first_group,
                        false);
                }

                if (has_mcast_last_group) {
                    noc.async_write_multicast(
                        CoreLocalMem<uint32_t>(global_means_ptr),
                        dfb_ex_global,
                        2 * single_tile_size_bytes,
                        num_mcast_cores_last_group,
                        {},
                        {.noc_x_start = mcast_last_group_dest_noc_start_x,
                         .noc_y_start = mcast_last_group_dest_noc_start_y,
                         .noc_x_end = mcast_last_group_dest_noc_end_x,
                         .noc_y_end = mcast_last_group_dest_noc_end_y,
                         .offset_bytes = global_means_offset},
                        true);
                    reduce_sender_sem.set_multicast(
                        noc,
                        mcast_last_group_dest_noc_start_x,
                        mcast_last_group_dest_noc_start_y,
                        mcast_last_group_dest_noc_end_x,
                        mcast_last_group_dest_noc_end_y,
                        num_mcast_cores_last_group,
                        false);
                }
                noc.async_write_barrier();
            }

            local_means_ptr += local_stride_per_group;
            local_vars_ptr += local_stride_per_group;
            global_means_ptr += 2 * single_tile_size_bytes;
            global_vars_ptr += 2 * single_tile_size_bytes;
        }
        dfb_ex_partial.pop_front(2);
        dfb_ex_global.push_back(2 * num_groups);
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
                {.noc_x = my_x[noc.get_noc_id()], .noc_y = my_y[noc.get_noc_id()], .addr = src_addr_repack},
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
