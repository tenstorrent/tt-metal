// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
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
constexpr uint32_t ct_input_num_pages = get_compile_time_arg_val(7);
constexpr uint32_t ct_input_batch_num_pages = get_compile_time_arg_val(8);
constexpr uint32_t ct_input_channel_num_pages = get_compile_time_arg_val(9);
constexpr uint32_t ct_output_batch_num_pages = get_compile_time_arg_val(10);
constexpr uint32_t ct_output_channel_num_pages = get_compile_time_arg_val(11);
constexpr uint32_t input_tensor_B = get_compile_time_arg_val(12);
constexpr uint32_t input_tensor_Wt = get_compile_time_arg_val(13);
constexpr uint32_t slice_C = get_compile_time_arg_val(14);
constexpr uint32_t slice_Ht = get_compile_time_arg_val(15);
constexpr uint32_t slice_Wt = get_compile_time_arg_val(16);
constexpr bool sync_with_other_direction = get_compile_time_arg_val(17);
constexpr uint32_t dim = get_compile_time_arg_val(18);
constexpr bool runtime_rows = get_compile_time_arg_val(19);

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
    const uint32_t start_pages_read_in_row = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t start_row_offset = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t worker_id = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_workers = get_arg_val<uint32_t>(arg_idx++);

    constexpr auto input_tensor_args = TensorAccessorArgs<20>();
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
    uint32_t input_num_pages = ct_input_num_pages;
    uint32_t input_batch_num_pages = ct_input_batch_num_pages;
    uint32_t input_channel_num_pages = ct_input_channel_num_pages;
    uint32_t output_batch_num_pages = ct_output_batch_num_pages;
    uint32_t output_channel_num_pages = ct_output_channel_num_pages;
    uint32_t tiles_read_begin = start_tiles_read;
    uint32_t tiles_read_end = start_tiles_to_read;
    uint32_t pages_in_row_begin = start_pages_read_in_row;
    uint32_t row_offset_begin = start_row_offset;
    uint32_t intermediate_full_offset = is_forward ? 0 : input_num_pages;
    if constexpr (runtime_rows) {
        const uint32_t input_Ht = get_common_arg_val<uint32_t>(ttnn::ccl::ReduceScatterCommonArgs::input_Ht);
        const uint32_t intermediate_half_pages =
            get_common_arg_val<uint32_t>(ttnn::ccl::ReduceScatterCommonArgs::intermediate_half_pages);
        input_num_pages = input_Ht * input_tensor_Wt;
        input_batch_num_pages = input_num_pages;
        input_channel_num_pages = input_num_pages;
        output_channel_num_pages = input_Ht * slice_Wt;
        output_batch_num_pages = output_channel_num_pages;
        tiles_read_begin = ttnn::runtime_length::balanced_start(worker_id, output_channel_num_pages, num_workers);
        tiles_read_end = ttnn::runtime_length::balanced_end(worker_id, output_channel_num_pages, num_workers);
        pages_in_row_begin = tiles_read_begin % slice_Wt;
        row_offset_begin = tiles_read_begin / slice_Wt * input_tensor_Wt;
        intermediate_full_offset = is_forward ? 0 : intermediate_half_pages;
    }

    uint32_t chunk_count = 0;
    uint32_t fwd_sync_cnt = 0;
    uint32_t sem_target = 0;

    for (uint32_t b = 0; b < input_tensor_B; b++) {
        int slice_idx = is_forward ? ring_size - 1 : 0;
        uint32_t batch_offset = input_batch_num_pages * b;

        // Iterate over the slices in the direction we are going.
        // In forwards direction, count down from slice (ring_size -1) down to (my_chip_id+1), inclusive
        // In backwards direction, count up from slice 0 to (my_chip_id-1), inclusive
        // After doing all partial reductions and send, there's a final reduction step.
        // If we are not the first device in the direction, do the final reduction.
        // If this device has both FWD and BWD neighbors, the FWD reader will do final reduction first
        // and then signal the BWD reader to do its final reduction.
        for (uint32_t iter = 0; iter < num_targets_in_direction; ++iter) {
            chunk_count = 0;

            uint32_t input_tile_id_start;
            if constexpr (dim == 3) {
                input_tile_id_start = slice_idx * slice_Wt + batch_offset;
            } else if constexpr (dim == 2) {
                input_tile_id_start = slice_idx * slice_Ht * slice_Wt + batch_offset;
            } else if constexpr (dim == 1) {
                input_tile_id_start = slice_idx * slice_C * slice_Ht * slice_Wt + batch_offset;
            } else {
                ASSERT(false);
            }
            uint32_t intermediate_tile_id_start = input_tile_id_start + intermediate_full_offset;

            if (is_first_device_in_direction) {
                // We have no incoming slices, so forward directly to writer
                CircularBuffer& cb_in0 = cb_reader_output;
                for (uint32_t c = 0; c < slice_C; ++c) {
                    uint32_t input_pages_read_in_row = pages_in_row_begin;
                    uint32_t input_row_offset = row_offset_begin;

                    uint32_t tiles_read = tiles_read_begin;
                    uint32_t tiles_to_read = tiles_read_end;

                    while (tiles_read < tiles_to_read) {
                        uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                        uint32_t num_pages_to_read = std::min(tiles_remaining_to_read, tile_granularity);

                        cb_in0.reserve_back(tile_granularity);
                        uint32_t l1_write_offset = 0;
                        for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                            uint32_t tile_id = input_tile_id_start + input_row_offset + input_pages_read_in_row;
                            noc_obj.async_read(
                                input_tensor_accessor,
                                cb_in0,
                                page_size,
                                {.page_id = tile_id},
                                {.offset_bytes = l1_write_offset});
                            l1_write_offset += page_size;

                            input_pages_read_in_row++;
                            if (input_pages_read_in_row == slice_Wt) {
                                input_row_offset += input_tensor_Wt;
                                input_pages_read_in_row -= slice_Wt;
                            }
                        }
                        tiles_read += num_pages_to_read;

                        noc_obj.async_read_barrier();
                        cb_in0.push_back(tile_granularity);
                    }
                    input_tile_id_start += input_channel_num_pages;
                }
            } else {
                // I have incoming slices, so write my output to compute kernel and read intermediate input
                CircularBuffer& cb_in0 = cb_input;
                for (uint32_t c = 0; c < slice_C; ++c) {
                    uint32_t input_pages_read_in_row = pages_in_row_begin;
                    uint32_t input_row_offset = row_offset_begin;

                    uint32_t intermediate_pages_read_in_row = input_pages_read_in_row;
                    uint32_t intermediate_row_offset = input_row_offset;

                    uint32_t tiles_read = tiles_read_begin;
                    uint32_t tiles_to_read = tiles_read_end;

                    while (tiles_read < tiles_to_read) {
                        uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                        uint32_t num_pages_to_read = std::min(tiles_remaining_to_read, tile_granularity);

                        cb_in0.reserve_back(tile_granularity);
                        uint32_t l1_write_offset = 0;
                        for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                            uint32_t tile_id = input_tile_id_start + input_row_offset + input_pages_read_in_row;
                            noc_obj.async_read(
                                input_tensor_accessor,
                                cb_in0,
                                page_size,
                                {.page_id = tile_id},
                                {.offset_bytes = l1_write_offset});
                            l1_write_offset += page_size;

                            input_pages_read_in_row++;
                            if (input_pages_read_in_row == slice_Wt) {
                                input_row_offset += input_tensor_Wt;
                                input_pages_read_in_row -= slice_Wt;
                            }
                        }
                        tiles_read += num_pages_to_read;

                        if (chunk_count % chunks_per_sync == 0) {
                            out_ready_sem.wait_min(++sem_target);
                        }
                        chunk_count++;

                        // read the next intermediate slice out of intermediate buffer, and put it in intermediate CB
                        cb_intermediate.reserve_back(tile_granularity);
                        l1_write_offset = 0;
                        for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                            uint32_t tile_id =
                                intermediate_tile_id_start + intermediate_row_offset + intermediate_pages_read_in_row;
                            noc_obj.async_read(
                                intermediate_tensor_accessor,
                                cb_intermediate,
                                page_size,
                                {.page_id = tile_id},
                                {.offset_bytes = l1_write_offset});
                            l1_write_offset += page_size;

                            intermediate_pages_read_in_row++;
                            if (intermediate_pages_read_in_row == slice_Wt) {
                                intermediate_row_offset += input_tensor_Wt;
                                intermediate_pages_read_in_row -= slice_Wt;
                            }
                        }

                        noc_obj.async_read_barrier();
                        cb_in0.push_back(tile_granularity);
                        cb_intermediate.push_back(tile_granularity);
                    }
                    input_tile_id_start += input_channel_num_pages;
                    intermediate_tile_id_start += input_channel_num_pages;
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

            uint32_t input_tile_id_start;
            if constexpr (dim == 3) {
                input_tile_id_start = my_chip_id * slice_Wt + batch_offset;
            } else if constexpr (dim == 2) {
                input_tile_id_start = my_chip_id * slice_Ht * slice_Wt + batch_offset;
            } else if constexpr (dim == 1) {
                input_tile_id_start = my_chip_id * slice_C * slice_Ht * slice_Wt + batch_offset;
            } else {
                ASSERT(false);
            }
            uint32_t input_pages_read_in_row = pages_in_row_begin;
            uint32_t input_row_offset = row_offset_begin;
            uint32_t input_stride_Wt = input_tensor_Wt;

            uint32_t intermediate_tile_id_start = input_tile_id_start + intermediate_full_offset;
            uint32_t intermediate_pages_read_in_row_per_channel = input_pages_read_in_row;
            uint32_t intermediate_row_offset_per_channel = input_row_offset;
            uint32_t intermediate_stride_Wt = input_tensor_Wt;

            uint32_t output_tile_id_start = b * output_batch_num_pages;
            uint32_t output_pages_read_in_row = input_pages_read_in_row;
            uint32_t output_row_offset = input_row_offset / input_tensor_Wt * slice_Wt;
            uint32_t output_stride_Wt = slice_Wt;

            /**
             * If two cores are doing final reduction, BWD core will accumulate output with
             * incoming BWD intermediate. Use output address generator.
             * If true, output += intermediate. Otherwise, output = input + intermediate
             */
            const bool accumulate_output = sync_with_other_direction && !is_forward;
            uint32_t tile_id_start;
            uint32_t stride_Wt;
            uint32_t channel_num_pages;
            if (accumulate_output) {
                tile_id_start = output_tile_id_start;
                stride_Wt = output_stride_Wt;
                channel_num_pages = output_channel_num_pages;
            } else {
                tile_id_start = input_tile_id_start;
                stride_Wt = input_stride_Wt;
                channel_num_pages = input_channel_num_pages;
            }

            CircularBuffer& cb_in0 = cb_input;
            for (uint32_t c = 0; c < slice_C; ++c) {
                uint32_t pages_read_in_row;
                uint32_t row_offset;
                if (accumulate_output) {
                    pages_read_in_row = output_pages_read_in_row;
                    row_offset = output_row_offset;
                } else {
                    pages_read_in_row = input_pages_read_in_row;
                    row_offset = input_row_offset;
                }

                uint32_t intermediate_pages_read_in_row = intermediate_pages_read_in_row_per_channel;
                uint32_t intermediate_row_offset = intermediate_row_offset_per_channel;

                uint32_t tiles_read = tiles_read_begin;
                uint32_t tiles_to_read = tiles_read_end;

                while (tiles_read < tiles_to_read) {
                    // Wait for FWD writer to signal that it has done its final reduction
                    if (accumulate_output) {
                        fwd_bwd_sem.wait_min(++fwd_sync_cnt);
                    }

                    uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                    uint32_t num_pages_to_read = std::min(tiles_remaining_to_read, tile_granularity);

                    cb_in0.reserve_back(tile_granularity);
                    uint32_t l1_write_offset = 0;
                    for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                        uint32_t tile_id = tile_id_start + row_offset + pages_read_in_row;
                        if (accumulate_output) {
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

                        pages_read_in_row++;
                        if (pages_read_in_row == slice_Wt) {
                            row_offset += stride_Wt;
                            pages_read_in_row -= slice_Wt;
                        }
                    }
                    tiles_read += num_pages_to_read;

                    if (chunk_count % chunks_per_sync == 0) {
                        out_ready_sem.wait_min(++sem_target);
                    }
                    chunk_count++;

                    // read the next intermediate slice out of the intermediate buffer, and put it in intermediate CB
                    cb_intermediate.reserve_back(tile_granularity);
                    l1_write_offset = 0;
                    for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                        uint32_t intermediate_tile_id =
                            intermediate_tile_id_start + intermediate_row_offset + intermediate_pages_read_in_row;
                        noc_obj.async_read(
                            intermediate_tensor_accessor,
                            cb_intermediate,
                            page_size,
                            {.page_id = intermediate_tile_id},
                            {.offset_bytes = l1_write_offset});
                        l1_write_offset += page_size;

                        intermediate_pages_read_in_row++;
                        if (intermediate_pages_read_in_row == slice_Wt) {
                            intermediate_row_offset += intermediate_stride_Wt;
                            intermediate_pages_read_in_row -= slice_Wt;
                        }
                    }

                    noc_obj.async_read_barrier();
                    cb_in0.push_back(tile_granularity);
                    cb_intermediate.push_back(tile_granularity);
                }
                tile_id_start += channel_num_pages;
                intermediate_tile_id_start += input_channel_num_pages;
            }
        }
    }
    // Reset my output ready semaphore
    out_ready_sem.set(0);
}
