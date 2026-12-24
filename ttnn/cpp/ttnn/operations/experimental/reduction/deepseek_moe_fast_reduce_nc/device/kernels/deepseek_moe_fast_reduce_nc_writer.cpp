// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tuple>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t num_cores_to_be_used = get_arg(args::num_cores_to_be_used);
constexpr uint32_t input_tensor_Wt = get_arg(args::input_tensor_Wt);
constexpr uint32_t slice_Wt = get_arg(args::slice_Wt);
constexpr uint32_t num_output_tensors = std::tuple_size_v<std::remove_cv_t<decltype(tensor::outputs)>>;

void kernel_main() {
    Noc noc;

    DataflowBuffer cb_compute_output(dfb::out);

    const uint32_t start_tiles_read = get_arg(args::start_tiles_read);
    const uint32_t start_tiles_to_read = get_arg(args::start_tiles_to_read);
    const uint32_t start_slice_row_offset = get_arg(args::start_slice_row_offset);
    const uint32_t start_pages_read_in_row = get_arg(args::start_pages_read_in_row);

    constexpr uint32_t one_tile = 1;

    // TensorAccessors
    const auto output_slice_tensor_accessor_tuple = make_tensor_accessors(tensor::outputs);
    const auto output_slice_tensor_accessors =
        make_abstract_tensor_accessor_wrappers(output_slice_tensor_accessor_tuple);

    uint32_t slice_row_offset = start_slice_row_offset;
    uint32_t pages_read_in_row = start_pages_read_in_row;

    uint32_t slice_id = pages_read_in_row / slice_Wt;
    uint32_t intra_slice_offset = pages_read_in_row % slice_Wt;

    uint32_t tiles_read = start_tiles_read;
    uint32_t tiles_to_read = start_tiles_to_read;
    while (tiles_read < tiles_to_read) {
        uint32_t normalized_page_id = slice_row_offset + intra_slice_offset;

        cb_compute_output.wait_front(one_tile);
        noc.async_write(
            cb_compute_output,
            output_slice_tensor_accessors[slice_id],
            page_size,
            {.offset_bytes = 0},
            {.page_id = normalized_page_id});
        noc.async_writes_flushed();
        cb_compute_output.pop_front(one_tile);

        tiles_read += num_cores_to_be_used;

        intra_slice_offset += num_cores_to_be_used;
        while (intra_slice_offset >= slice_Wt) {
            intra_slice_offset -= slice_Wt;
            slice_id++;
            if (slice_id == num_output_tensors) {
                slice_id = 0;
            }
        }

        pages_read_in_row += num_cores_to_be_used;
        while (pages_read_in_row >= input_tensor_Wt) {
            pages_read_in_row -= input_tensor_Wt;
            slice_row_offset += slice_Wt;
        }
    }
    noc.async_write_barrier();
}
