// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/scratchpad.h"
#include <cstdint>
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"

constexpr uint32_t stick_size = get_arg(args::stick_size);

void kernel_main() {
    // Common runtime args
    const uint32_t stick_start_id = get_arg(args::stick_start_id);
    const uint32_t input_halo_dim_size = get_arg(args::input_halo_dim_size);
    const uint32_t output_halo_dim_size = get_arg(args::output_halo_dim_size);
    const uint32_t padding_left = get_arg(args::padding_left);
    const uint32_t num_sticks_to_read = get_arg(args::num_sticks_to_read);
    const uint32_t num_sticks_per_halo_dim = get_arg(args::num_sticks_per_halo_dim);
    const uint32_t logical_h = get_arg(args::logical_h);
    const uint32_t device_h_offset = get_arg(args::device_h_offset);
    const uint32_t t_front_pad_stick_offset = get_arg(args::t_front_pad_stick_offset);
    const bool do_masking = (logical_h > 0);

    // This core's rows and its share of the T front padding's zero sticks, each split over the
    // local-copy cores as the host splits them (runtime_length.hpp), by the core's index, fixed
    // when the program is built.
    const uint32_t local_core_index = get_arg(args::local_core_index);
    const uint32_t num_local_cores = get_arg(args::num_local_cores);
    const auto [total_rows_start, rows_end] =
        ttnn::runtime_length::balanced_range(local_core_index, get_arg(args::local_copy_units), num_local_cores);
    const uint32_t rows_count = rows_end - total_rows_start;
    const auto [zero_fill_start, zero_fill_end] =
        ttnn::runtime_length::balanced_range(local_core_index, t_front_pad_stick_offset, num_local_cores);
    const uint32_t zero_fill_count = zero_fill_end - zero_fill_start;

    const auto dst_accessor = TensorAccessor(tensor::output);

    Noc noc_obj;
    DataflowBuffer cb_output(dfb::out);
    // One zeroed stick: the source of the zero sticks this kernel writes to the output.
    Scratchpad<uint8_t> zero_stick(scratch::zero_stick);
    if (zero_fill_count > 0 || do_masking) {
        noc_obj.async_write_zeros(zero_stick, stick_size);
        noc_obj.write_zeros_l1_barrier();
    }

    // Phase A: zero-fill this core's slice of the T-front output region.
    // Covers all H positions (interior + H-halo) at T < t_front_pad.
    for (uint32_t s = 0; s < zero_fill_count; ++s) {
        noc_obj.async_write(zero_stick, dst_accessor, stick_size, {}, {.page_id = zero_fill_start + s});
        noc_obj.async_write_barrier();
    }

    // Phase B: copy input sticks (from CB) to output at T-offset t_front_pad_stick_offset.
    for (uint32_t s = 0; s < rows_count; s++) {
        const uint32_t linear_row = total_rows_start + s;  // [0 .. outer_dim_size*input_halo_dim_size)
        const uint32_t outer_idx = linear_row / input_halo_dim_size;
        const uint32_t t = linear_row % input_halo_dim_size;
        const uint32_t outer_dim_offset = outer_idx * (num_sticks_per_halo_dim * output_halo_dim_size);
        const bool masked = do_masking && (device_h_offset + t >= logical_h);

        uint32_t dst_stick_id =
            (t + padding_left) * num_sticks_per_halo_dim + stick_start_id + outer_dim_offset + t_front_pad_stick_offset;
        for (uint32_t iter = 0; iter < num_sticks_to_read; ++iter) {
            cb_output.wait_front(1);
            if (masked) {
                noc_obj.async_write(zero_stick, dst_accessor, stick_size, {}, {.page_id = dst_stick_id});
            } else {
                noc_obj.async_write(cb_output, dst_accessor, stick_size, {}, {.page_id = dst_stick_id});
            }

            dst_stick_id++;
            noc_obj.async_write_barrier();
            cb_output.pop_front(1);
        }
    }
    noc_obj.async_write_barrier();
}
