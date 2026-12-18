// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"

constexpr std::uint32_t kFnvOffset = 2166136261u;
constexpr std::uint32_t kFnvPrime = 16777619u;

void kernel_main() {
    constexpr std::uint32_t num_blocks = get_arg(args::num_blocks);
    constexpr std::uint32_t block_tiles = get_arg(args::block_tiles);
    constexpr std::uint32_t tile_words = get_arg(args::tile_words);
    constexpr std::uint32_t page_bytes = get_arg(args::page_bytes);
    const std::uint32_t base_page = get_arg(args::base_page);

    DataflowBuffer src(dfb::src);
    Scratchpad<std::uint32_t> hashes(scratch::hashes);
    Noc noc;
    const auto dst = TensorAccessor(tensor::dst);
    const std::uint32_t entry = src.get_entry_size();

    for (std::uint32_t blk = 0; blk < num_blocks; ++blk) {
        src.wait_front(block_tiles);
        std::uint32_t addr = src.get_read_ptr();
        for (std::uint32_t t = 0; t < block_tiles; ++t, addr += entry) {
            const volatile std::uint32_t* words = reinterpret_cast<const volatile std::uint32_t*>(addr);
            std::uint32_t h = kFnvOffset;
            for (std::uint32_t i = 0; i < tile_words; ++i) {
                h = (h ^ words[i]) * kFnvPrime;
            }
            hashes[t] = h;
        }
        noc.async_write(hashes, dst, page_bytes, {}, {.page_id = base_page + blk});
        noc.async_write_barrier();
        src.pop_front(block_tiles);
    }
}
