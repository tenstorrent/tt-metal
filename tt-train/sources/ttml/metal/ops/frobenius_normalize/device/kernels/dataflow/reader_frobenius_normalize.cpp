// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

constexpr uint32_t cb_input = tt::CBIndex::c_0;
constexpr uint32_t cb_recv = tt::CBIndex::c_3;
constexpr uint32_t cb_norm = tt::CBIndex::c_4;
constexpr uint32_t cb_sq_partial = tt::CBIndex::c_7;

constexpr uint32_t origin_phys_x = get_compile_time_arg_val(0);
constexpr uint32_t origin_phys_y = get_compile_time_arg_val(1);
constexpr uint32_t num_cores = get_compile_time_arg_val(2);
constexpr uint32_t mcast_start_x = get_compile_time_arg_val(3);
constexpr uint32_t mcast_start_y = get_compile_time_arg_val(4);
constexpr uint32_t mcast_end_x = get_compile_time_arg_val(5);
constexpr uint32_t mcast_end_y = get_compile_time_arg_val(6);
constexpr uint32_t num_active_cores = get_compile_time_arg_val(7);
constexpr uint32_t block_size = get_compile_time_arg_val(8);
constexpr auto input_args = TensorAccessorArgs<9>();

void kernel_main() {
    uint32_t runtime_args_counter = 0;
    const uint32_t input_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t num_tiles = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t start_tile_id = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t reduction_sem_id = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t core_index = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t bcast_sem_id = get_arg_val<uint32_t>(runtime_args_counter++);

    const uint32_t tile_bytes = get_tile_size(cb_input);
    const auto input_addr_gen = TensorAccessor(input_args, input_addr, tile_bytes);

    const uint32_t bcast_sem_addr = get_semaphore(bcast_sem_id);
    volatile tt_l1_ptr uint32_t* const bcast_sem_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bcast_sem_addr);

    const uint32_t norm_scalar_addr = get_write_ptr(cb_norm);
    volatile tt_l1_ptr uint32_t* const norm_scalar_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(norm_scalar_addr);

    // =========================================================================
    // Pass 1: Stream input tiles to compute for square+accumulate
    // =========================================================================
    {
        for (uint32_t tile_idx = 0; tile_idx < num_tiles; tile_idx += block_size) {
            const uint32_t current = std::min(block_size, num_tiles - tile_idx);
            read_tiles_by_row(cb_input, input_addr_gen, start_tile_id + tile_idx, current, tile_bytes, block_size);
        }
    }

    // =========================================================================
    // All-to-origin reduction: each core's 4-byte partial sum_sq goes to word
    // core_index of origin's cb_recv tile, whose other words are zero, so
    // sfpu_reduce of all 1024 FP32 elements gives sum(partials)
    // =========================================================================
    {
        cb_wait_front(cb_sq_partial, 1);
        const uint32_t partial = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_sq_partial));
        cb_pop_front(cb_sq_partial, 1);

#ifdef IS_ORIGIN
        gather_partials_at_origin(partial, num_cores, cb_recv, reduction_sem_id);
#else
        send_partial_to_origin(partial, core_index, origin_phys_x, origin_phys_y, cb_recv, reduction_sem_id);
#endif

        // =====================================================================
        // Norm broadcast: origin extracts scalar, multicasts to all cores
        // =====================================================================
#ifdef IS_ORIGIN
        cb_wait_front(cb_norm, 1);
        const uint32_t norm_tile_l1 = get_read_ptr(cb_norm);
        const uint32_t bcast_val = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(norm_tile_l1);
        *norm_scalar_ptr = bcast_val;
        cb_pop_front(cb_norm, 1);

        if constexpr (num_active_cores > 1) {
            const uint64_t mcast_dst_addr =
                get_noc_multicast_addr(mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, norm_scalar_addr);
            noc_async_write_multicast_loopback_src(norm_scalar_addr, mcast_dst_addr, 4, num_active_cores);
            noc_async_write_barrier();

            *bcast_sem_ptr = 1;
            const uint64_t mcast_sem_dst =
                get_noc_multicast_addr(mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, bcast_sem_addr);
            noc_semaphore_set_multicast_loopback_src(bcast_sem_addr, mcast_sem_dst, num_active_cores);
        } else {
            *bcast_sem_ptr = 1;
        }
#endif

        noc_semaphore_wait(bcast_sem_ptr, 1);
        noc_semaphore_set(bcast_sem_ptr, 0);

        const uint32_t norm_val = *norm_scalar_ptr;
        generate_tile_with_uint32_value(cb_norm, norm_val);
    }

    // =========================================================================
    // Pass 2: Re-read input tiles for normalization
    // =========================================================================
    {
        for (uint32_t tile_idx = 0; tile_idx < num_tiles; tile_idx += block_size) {
            const uint32_t current = std::min(block_size, num_tiles - tile_idx);
            read_tiles_by_row(cb_input, input_addr_gen, start_tile_id + tile_idx, current, tile_bytes, block_size);
        }
    }
}
