// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/global_semaphore.h"
#include "cpp/ttnn/operations/ccl/ccl_host_types.hpp"
#include "api/debug/kernel_profiler.hpp"
#include <cstdint>
#include <utility>
#include "api/tensor/noc_traits.h"

using address_t = uint32_t;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t my_chip_id = get_compile_time_arg_val(0);
constexpr uint32_t ring_size = get_compile_time_arg_val(1);
constexpr uint32_t cb_input_id = get_compile_time_arg_val(2);
constexpr uint32_t cb_intermediate_id = get_compile_time_arg_val(3);
constexpr uint32_t cb_reader_output_id = get_compile_time_arg_val(4);
constexpr uint32_t tile_granularity = get_compile_time_arg_val(5);
constexpr uint32_t page_size = get_compile_time_arg_val(6);
constexpr uint32_t input_num_pages = get_compile_time_arg_val(7);
constexpr uint32_t output_num_pages = get_compile_time_arg_val(8);
constexpr uint32_t batch_num_pages = get_compile_time_arg_val(9);
constexpr uint32_t slice_B = get_compile_time_arg_val(10);
constexpr bool sync_with_other_direction = get_compile_time_arg_val(11);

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

    uint32_t arg_idx = 0;
    // Load the input tensor spec
    address_t input_tensor_address = get_common_arg_val<address_t>(ttnn::ccl::ReduceScatterCommonArgs::input);
    address_t intermediate_tensor_address =
        get_common_arg_val<address_t>(ttnn::ccl::ReduceScatterCommonArgs::intermediate);
    address_t output_tensor_address = get_common_arg_val<address_t>(ttnn::ccl::ReduceScatterCommonArgs::output);
    GlobalSemaphore out_ready_sem(get_common_arg_val<uint32_t>(ttnn::ccl::ReduceScatterCommonArgs::semaphore_0));
    Semaphore<> fwd_bwd_sem(get_arg_val<uint32_t>(arg_idx++));
    const bool is_forward = get_arg_val<uint32_t>(arg_idx++);
    const bool is_first_device_in_direction = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_targets_in_direction = get_arg_val<uint32_t>(arg_idx++);
    const bool do_final_reduction = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t chunks_per_sync = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t start_tiles_read = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t start_tiles_to_read = get_arg_val<uint32_t>(arg_idx++);

    constexpr auto input_tensor_args = TensorAccessorArgs<12>();
    const auto input_tensor_accessor = TensorAccessor(input_tensor_args, input_tensor_address);
    constexpr auto intermediate_tensor_args = TensorAccessorArgs<input_tensor_args.next_compile_time_args_offset()>();
    const auto intermediate_tensor_accessor = TensorAccessor(intermediate_tensor_args, intermediate_tensor_address);
    constexpr auto output_tensor_args = TensorAccessorArgs<intermediate_tensor_args.next_compile_time_args_offset()>();
    const auto output_tensor_accessor = TensorAccessor(output_tensor_args, output_tensor_address);

    Noc noc_obj;
    CircularBuffer cb_input(cb_input_id);
    CircularBuffer cb_intermediate(cb_intermediate_id);
    CircularBuffer cb_reader_output(cb_reader_output_id);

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
            CircularBuffer& cb_in0 = cb_reader_output;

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
            CircularBuffer& cb_in0 = cb_input;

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

        CircularBuffer& cb_in0 = cb_input;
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
