// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t num_blocks = get_arg(args::num_blocks);
    constexpr std::uint32_t block_tiles = get_arg(args::block_tiles);

    DataflowBuffer dst(dfb::dst);
    Noc noc;
    const std::uint32_t entry_size = dst.get_entry_size();
    const auto src = TensorAccessor(tensor::src);

    std::uint32_t page = 0;
    for (std::uint32_t i = 0; i < num_blocks; ++i) {
        dst.reserve_back(block_tiles);
        for (std::uint32_t t = 0; t < block_tiles; ++t) {
            noc.async_read(src, dst, entry_size, {.page_id = page++}, {.offset_bytes = t * entry_size});
        }
        noc.async_read_barrier();
        dst.push_back(block_tiles);
    }
}
