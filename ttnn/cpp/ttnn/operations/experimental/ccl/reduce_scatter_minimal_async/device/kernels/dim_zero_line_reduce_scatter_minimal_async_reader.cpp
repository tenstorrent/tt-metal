// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/global_semaphore.h"
#include "cpp/ttnn/operations/ccl/ccl_host_types.hpp"
#include "api/debug/kernel_profiler.hpp"
#include "experimental/kernel_args.h"
#include <cstdint>
#include <utility>
#include "api/tensor/noc_traits.h"

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t my_chip_id = get_arg(args::my_chip_id);
constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t tile_granularity = get_arg(args::tile_granularity);
constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t input_num_pages = get_arg(args::input_num_pages);
constexpr uint32_t output_num_pages = get_arg(args::output_num_pages);
constexpr uint32_t batch_num_pages = get_arg(args::batch_num_pages);
constexpr uint32_t slice_B = get_arg(args::slice_B);
constexpr bool sync_with_other_direction = get_arg(args::sync_with_other_direction);

namespace detail {
inline bool do_accumulate_output(const bool is_forward) {
    if constexpr (sync_with_other_direction) {
        return !is_forward;
    }
    return false;
}
}  // namespace detail

void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////

    GlobalSemaphore out_ready_sem(global_sem::out_ready);
    Semaphore<> fwd_bwd_sem(sem::fwd_bwd);
    const bool is_forward = get_arg(args::is_forward);
    const bool is_first_device_in_direction = get_arg(args::is_first_device_in_direction);
    const uint32_t num_targets_in_direction = get_arg(args::num_targets_in_direction);
    const bool do_final_reduction = get_arg(args::do_final_reduction);
    const uint32_t chunks_per_sync = get_arg(args::chunks_per_sync);
    const uint32_t start_tiles_read = get_arg(args::start_tiles_read);
    const uint32_t start_tiles_to_read = get_arg(args::start_tiles_to_read);

    const auto input_tensor_accessor = TensorAccessor(tensor::input);
    const auto intermediate_tensor_accessor = TensorAccessor(tensor::intermediate);
    const auto output_tensor_accessor = TensorAccessor(tensor::output);

    Noc noc_obj;
    DataflowBuffer cb_input(dfb::input);
    DataflowBuffer cb_intermediate(dfb::intermediate);
    DataflowBuffer cb_reader_output(dfb::reader_output);

    /**
     * Intermediate buffer is double-sized (shape [2, *input_shape]) to accommodate forward and backward.
     * BWD indexes into second half of intermediate buffer.
     */
    const uint32_t intermediate_full_offset = is_forward ? 0 : input_num_pages;

    uint32_t chunk_count = 0;
    uint32_t fwd_sync_cnt = 0;
    uint32_t sem_target = 0;

    int slice_idx = is_forward ? ring_size - 1 : 0;

    // Iterate over the slices in the direction we are going.
    // In forwards direction, count down from slice (ring_size -1) down to (my_chip_id+1), inclusive
    // In backwards direction, count up from slice 0 to (my_chip_id-1), inclusive
    // After doing all partial reductions and send, there's a final reduction step.
    // If we are not the first device in the direction, do the final reduction.
    // If this device has both FWD and BWD neighbors, the FWD reader will do final reduction first
    // and then signal the BWD reader to do its final reduction.
    for (uint32_t iter = 0; iter < num_targets_in_direction; ++iter) {
        chunk_count = 0;

        uint32_t input_tile_id_start = slice_idx * output_num_pages;
        uint32_t intermediate_tile_id_start = input_tile_id_start + intermediate_full_offset;

        if (is_first_device_in_direction) {
            // We have no incoming slices, so forward directly to writer
            DataflowBufferAnyPattern& cb_in0 = cb_reader_output;

            for (uint32_t b = 0; b < slice_B; ++b) {
                uint32_t tiles_read = start_tiles_read;
                uint32_t tiles_to_read = start_tiles_to_read;

                while (tiles_read < tiles_to_read) {
                    uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                    uint32_t num_pages_to_read = std::min(tiles_remaining_to_read, tile_granularity);

                    cb_in0.reserve_back(tile_granularity);
                    uint32_t l1_write_offset = 0;
                    for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                        uint32_t tile_id = input_tile_id_start + tiles_read + j;
                        noc_obj.async_read(
                            input_tensor_accessor,
                            cb_in0,
                            page_size,
                            {.page_id = tile_id},
                            {.offset_bytes = l1_write_offset});
                        l1_write_offset += page_size;
                    }
                    tiles_read += num_pages_to_read;

                    noc_obj.async_read_barrier();
                    cb_in0.push_back(tile_granularity);
                }
                input_tile_id_start += batch_num_pages;
            }
        } else {
            // I have incoming slices, so write my output to compute kernel and read intermediate input
            DataflowBufferAnyPattern& cb_in0 = cb_input;

            for (uint32_t b = 0; b < slice_B; ++b) {
                uint32_t tiles_read = start_tiles_read;
                uint32_t tiles_to_read = start_tiles_to_read;

                while (tiles_read < tiles_to_read) {
                    uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                    uint32_t num_pages_to_read = std::min(tiles_remaining_to_read, tile_granularity);

                    cb_in0.reserve_back(tile_granularity);
                    uint32_t l1_write_offset = 0;
                    for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                        uint32_t tile_id = input_tile_id_start + tiles_read + j;
                        noc_obj.async_read(
                            input_tensor_accessor,
                            cb_in0,
                            page_size,
                            {.page_id = tile_id},
                            {.offset_bytes = l1_write_offset});
                        l1_write_offset += page_size;
                    }

                    if (chunk_count % chunks_per_sync == 0) {
                        out_ready_sem.wait_min(++sem_target);
                    }
                    chunk_count++;

                    // read the next intermediate slice out of intermediate buffer, and put it in intermediate CB
                    cb_intermediate.reserve_back(tile_granularity);
                    l1_write_offset = 0;
                    for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                        uint32_t tile_id = intermediate_tile_id_start + tiles_read + j;
                        noc_obj.async_read(
                            intermediate_tensor_accessor,
                            cb_intermediate,
                            page_size,
                            {.page_id = tile_id},
                            {.offset_bytes = l1_write_offset});
                        l1_write_offset += page_size;
                    }

                    tiles_read += num_pages_to_read;
                    noc_obj.async_read_barrier();
                    cb_in0.push_back(tile_granularity);
                    cb_intermediate.push_back(tile_granularity);
                }
                input_tile_id_start += batch_num_pages;
                intermediate_tile_id_start += batch_num_pages;
            }
        }

        // Next slice idx
        if (is_forward) {
            slice_idx--;
        } else {
            slice_idx++;
        }
    }

    // Do the final reduction. Synchronize with other direction.
    if (do_final_reduction) {
        chunk_count = 0;

        uint32_t input_tile_id_start = my_chip_id * output_num_pages;
        uint32_t intermediate_tile_id_start = input_tile_id_start + intermediate_full_offset;
        uint32_t output_tile_id_start = 0;

        /**
         * If two cores are doing final reduction, BWD core will accumulate output with
         * incoming BWD intermediate. Use output address generator.
         * If true, output += intermediate. Otherwise, output = input + intermediate
         */
        uint32_t tile_id_start = detail::do_accumulate_output(is_forward) ? output_tile_id_start : input_tile_id_start;

        DataflowBufferAnyPattern& cb_in0 = cb_input;
        for (uint32_t b = 0; b < slice_B; ++b) {
            uint32_t tiles_read = start_tiles_read;
            uint32_t tiles_to_read = start_tiles_to_read;

            while (tiles_read < tiles_to_read) {
                // Wait for FWD writer to signal that it has done its final reduction
                if (detail::do_accumulate_output(is_forward)) {
                    fwd_bwd_sem.wait_min(++fwd_sync_cnt);
                }

                uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                uint32_t num_pages_to_read = std::min(tiles_remaining_to_read, tile_granularity);

                cb_in0.reserve_back(tile_granularity);
                uint32_t l1_write_offset = 0;
                for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                    uint32_t tile_id = tile_id_start + tiles_read + j;
                    if (detail::do_accumulate_output(is_forward)) {
                        noc_obj.async_read(
                            output_tensor_accessor,
                            cb_in0,
                            page_size,
                            {.page_id = tile_id},
                            {.offset_bytes = l1_write_offset});
                    } else {
                        noc_obj.async_read(
                            input_tensor_accessor,
                            cb_in0,
                            page_size,
                            {.page_id = tile_id},
                            {.offset_bytes = l1_write_offset});
                    }
                    l1_write_offset += page_size;
                }

                if (chunk_count % chunks_per_sync == 0) {
                    out_ready_sem.wait_min(++sem_target);
                }
                chunk_count++;

                // read the next intermediate slice out of the intermediate buffer, and put it in intermediate CB
                cb_intermediate.reserve_back(tile_granularity);
                l1_write_offset = 0;
                for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                    uint32_t intermediate_tile_id = intermediate_tile_id_start + tiles_read + j;
                    noc_obj.async_read(
                        intermediate_tensor_accessor,
                        cb_intermediate,
                        page_size,
                        {.page_id = intermediate_tile_id},
                        {.offset_bytes = l1_write_offset});
                    l1_write_offset += page_size;
                }

                tiles_read += num_pages_to_read;
                noc_obj.async_read_barrier();
                cb_in0.push_back(tile_granularity);
                cb_intermediate.push_back(tile_granularity);
            }
            tile_id_start += batch_num_pages;
            intermediate_tile_id_start += batch_num_pages;
        }
    }

    // Reset my output ready semaphore
    out_ready_sem.set(0);
}
