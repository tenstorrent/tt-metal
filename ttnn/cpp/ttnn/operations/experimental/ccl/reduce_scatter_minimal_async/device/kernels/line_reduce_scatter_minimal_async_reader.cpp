// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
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
constexpr uint32_t ct_input_num_pages = get_arg(args::input_num_pages);
constexpr uint32_t ct_input_batch_num_pages = get_arg(args::input_batch_num_pages);
constexpr uint32_t ct_input_channel_num_pages = get_arg(args::input_channel_num_pages);
constexpr uint32_t ct_output_batch_num_pages = get_arg(args::output_batch_num_pages);
constexpr uint32_t ct_output_channel_num_pages = get_arg(args::output_channel_num_pages);
constexpr uint32_t input_tensor_B = get_arg(args::input_tensor_B);
constexpr uint32_t input_tensor_Wt = get_arg(args::input_tensor_Wt);
constexpr uint32_t slice_C = get_arg(args::slice_C);
constexpr uint32_t slice_Ht = get_arg(args::slice_Ht);
constexpr uint32_t slice_Wt = get_arg(args::slice_Wt);
constexpr bool sync_with_other_direction = get_arg(args::sync_with_other_direction);
constexpr uint32_t dim = get_arg(args::dim);
constexpr bool runtime_rows = get_arg(args::runtime_rows);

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
    const uint32_t start_pages_read_in_row = get_arg(args::start_pages_read_in_row);
    const uint32_t start_row_offset = get_arg(args::start_row_offset);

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
        constexpr uint32_t num_workers = get_arg(args::num_workers);
        const uint32_t worker_id = get_arg(args::worker_id);
        const uint32_t input_Ht = get_arg(args::input_Ht);
        const uint32_t intermediate_half_pages = get_arg(args::intermediate_half_pages);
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
                DataflowBufferAnyPattern& cb_in0 = cb_reader_output;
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
                DataflowBufferAnyPattern& cb_in0 = cb_input;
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

            DataflowBufferAnyPattern& cb_in0 = cb_input;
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
