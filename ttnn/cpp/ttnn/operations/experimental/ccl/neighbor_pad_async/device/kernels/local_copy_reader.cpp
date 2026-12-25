// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include <cstdint>
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

constexpr uint32_t stick_size = get_arg(args::stick_size);

void kernel_main() {
    // Common runtime args
    const uint32_t stick_start_id = get_arg(args::stick_start_id);
    const uint32_t input_halo_dim_size = get_arg(args::input_halo_dim_size);
    const uint32_t num_sticks_to_read = get_arg(args::num_sticks_to_read);
    const uint32_t num_sticks_per_halo_dim = get_arg(args::num_sticks_per_halo_dim);

    // Per-core runtime args (only work distribution — truly unique per core)
    const uint32_t total_rows_start = get_arg(args::total_rows_start);
    const uint32_t rows_count = get_arg(args::rows_count);

    uint32_t read_size = stick_size;
    const auto src_accessor = TensorAccessor(tensor::input);

    Noc noc_obj;
    DataflowBuffer cb_output(dfb::out);

    for (uint32_t s = 0; s < rows_count; s++) {
        const uint32_t linear_row = total_rows_start + s;  // [0 .. outer_dim_size*input_halo_dim_size)
        const uint32_t outer_idx = linear_row / input_halo_dim_size;
        const uint32_t t = linear_row % input_halo_dim_size;
        const uint32_t outer_dim_offset = outer_idx * (num_sticks_per_halo_dim * input_halo_dim_size);

        uint32_t src_stick_id = t * num_sticks_per_halo_dim + stick_start_id + outer_dim_offset;
        for (uint32_t iter = 0; iter < num_sticks_to_read; ++iter) {
            cb_output.reserve_back(1);
            noc_obj.async_read(src_accessor, cb_output, read_size, {.page_id = src_stick_id}, {});
            src_stick_id++;
            noc_obj.async_read_barrier();
            cb_output.push_back(1);
        }
    }
}
