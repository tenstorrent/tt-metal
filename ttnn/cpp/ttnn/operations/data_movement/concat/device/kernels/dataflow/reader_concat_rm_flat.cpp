// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <utility>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/data_movement/concat/device/kernels/dataflow/concat_reader_common.hpp"

// Reads the pages of a ROW_MAJOR concat, in output page order, into the bound Dataflow Buffer. The
// output pages are the inputs' pages, one input after the other. Output page p is page p - first_i
// of input i, where first_i is the sum of the page counts of the earlier inputs.
//
// Runtime args: start_page and num_pages (this core's range of output pages). Common runtime
// varargs, the same on every core: in_pages[N] (the page count of each input).
void kernel_main() {
    const uint32_t start_page = get_arg(args::start_page);
    const uint32_t num_pages = get_arg(args::num_pages);

    constexpr uint32_t num_tensors = std::tuple_size_v<decltype(tensor::inputs)>;
    constexpr auto tensor_indices = std::make_integer_sequence<uint32_t, num_tensors>();

    DataflowBuffer dfb_out(dfb::out);
    const uint32_t page_bytes = dfb_out.get_entry_size();
    Noc noc;

    uint32_t tensor_idx = 0;
    uint32_t first = 0;  // the first output page of input tensor_idx
    for (uint32_t p = start_page; p < start_page + num_pages; ++p) {
        while (p >= first + get_common_vararg(tensor_idx)) {
            first += get_common_vararg(tensor_idx);
            ++tensor_idx;
        }
        dfb_out.reserve_back(1);
        concat_reader::with_input(tensor_idx, tensor_indices, [&](auto I) {
            const auto accessor = TensorAccessor(std::get<decltype(I)::value>(tensor::inputs));
            noc.async_read(accessor, dfb_out, page_bytes, {.page_id = p - first}, {.offset_bytes = 0});
        });
        noc.async_read_barrier();
        dfb_out.push_back(1);
    }
}
