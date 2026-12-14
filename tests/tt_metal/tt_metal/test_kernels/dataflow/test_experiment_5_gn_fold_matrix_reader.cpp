// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t num_tiles = get_arg(args::num_tiles);
    const std::uint32_t first_page = get_arg(args::first_page);

    const auto fold_accessor = TensorAccessor(tensor::fold);
    DataflowBuffer dfb_fold_matrix(dfb::fold_matrix);
    Noc noc;

    for (std::uint32_t page = 0; page < num_tiles; ++page) {
        dfb_fold_matrix.reserve_back(1);
        noc.async_read(
            fold_accessor, dfb_fold_matrix, dfb_fold_matrix.get_entry_size(), {.page_id = first_page + page}, {});
        noc.async_read_barrier();
        dfb_fold_matrix.push_back(1);
    }
}
