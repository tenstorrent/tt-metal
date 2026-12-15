// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Reader of tests/ttnn/unit_tests/kernel_lib/test_eltwise_headers_metal2.py for the elements that take two DEST
// operands: pages start_id .. start_id + num_pages - 1 of tensors src and src_b into dfb::in and dfb::in_b. The
// bindings and arguments are those of reader_unary_interleaved_start_id_metal2.cpp, plus dfb::in_b and tensor::src_b.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t start_id = get_arg(args::start_id);

    Noc noc;
    DataflowBuffer dfb_a(dfb::in);
    DataflowBuffer dfb_b(dfb::in_b);
    const auto tensor_a = TensorAccessor(tensor::src);
    const auto tensor_b = TensorAccessor(tensor::src_b);
    const uint32_t page_bytes = dfb_a.get_entry_size();

    for (uint32_t i = start_id; i < start_id + num_pages; ++i) {
        dfb_a.reserve_back(1);
        dfb_b.reserve_back(1);
        noc.async_read(tensor_a, dfb_a, page_bytes, {.page_id = i}, {.offset_bytes = 0});
        noc.async_read(tensor_b, dfb_b, page_bytes, {.page_id = i}, {.offset_bytes = 0});
        noc.async_read_barrier();
        dfb_a.push_back(1);
        dfb_b.push_back(1);
    }
}
