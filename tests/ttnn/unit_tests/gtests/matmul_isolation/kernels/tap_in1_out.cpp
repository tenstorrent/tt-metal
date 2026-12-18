// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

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
    constexpr std::uint32_t batch = get_arg(args::batch);
    constexpr std::uint32_t num_blocks_h = get_arg(args::num_blocks_h);
    constexpr std::uint32_t num_blocks_w = get_arg(args::num_blocks_w);
    constexpr std::uint32_t num_blocks_k = get_arg(args::num_blocks_k);
    constexpr std::uint32_t in1_block_tiles = get_arg(args::in1_block_tiles);
    constexpr std::uint32_t in1_tile_words = get_arg(args::in1_tile_words);
    constexpr std::uint32_t out_subblock_tiles = get_arg(args::out_subblock_tiles);
    constexpr std::uint32_t num_subblocks = get_arg(args::num_subblocks);
    constexpr std::uint32_t out_tile_bytes = get_arg(args::out_tile_bytes);
    constexpr std::uint32_t page_bytes = get_arg(args::page_bytes);
    std::uint32_t page = get_arg(args::base_page);
    std::uint32_t tile = get_arg(args::base_palette);

    DataflowBuffer in1(dfb::in1);
    DataflowBuffer out(dfb::out);
    Scratchpad<std::uint32_t> hashes(scratch::hashes);
    Noc noc;
    const auto capture = TensorAccessor(tensor::capture);
    const auto palette = TensorAccessor(tensor::palette);
    const std::uint32_t out_entry = out.get_entry_size();
#ifdef HAS_BIAS
    constexpr std::uint32_t bias_tiles = get_arg(args::bias_tiles);
    constexpr std::uint32_t bias_tile_words = get_arg(args::bias_tile_words);
    DataflowBuffer bias(dfb::bias);
#endif

    const auto hash_front = [&](auto& dfb, std::uint32_t tiles, std::uint32_t words) {
        dfb.wait_front(tiles);
        const std::uint32_t entry = dfb.get_entry_size();
        std::uint32_t addr = dfb.get_read_ptr();
        for (std::uint32_t t = 0; t < tiles; ++t, addr += entry) {
            const volatile std::uint32_t* w = reinterpret_cast<const volatile std::uint32_t*>(addr);
            std::uint32_t h = kFnvOffset;
            for (std::uint32_t i = 0; i < words; ++i) {
                h = (h ^ w[i]) * kFnvPrime;
            }
            hashes[t] = h;
        }
        noc.async_write(hashes, capture, page_bytes, {}, {.page_id = page++});
        noc.async_write_barrier();
    };

    for (std::uint32_t b = 0; b < batch; ++b) {
        for (std::uint32_t bh = 0; bh < num_blocks_h; ++bh) {
            for (std::uint32_t bw = 0; bw < num_blocks_w; ++bw) {
                for (std::uint32_t k = 0; k < num_blocks_k; ++k) {
                    hash_front(in1, in1_block_tiles, in1_tile_words);
                    in1.pop_front(in1_block_tiles);
                }
#ifdef HAS_BIAS
                if (num_blocks_w > 1 || (b == 0 && bh == 0)) {
                    hash_front(bias, bias_tiles, bias_tile_words);
                }
                if constexpr (num_blocks_w > 1) {
                    bias.pop_front(bias_tiles);
                }
#endif
                for (std::uint32_t s = 0; s < num_subblocks; ++s) {
                    out.reserve_back(out_subblock_tiles);
                    for (std::uint32_t t = 0; t < out_subblock_tiles; ++t) {
                        noc.async_read(
                            palette, out, out_tile_bytes, {.page_id = tile++}, {.offset_bytes = t * out_entry});
                    }
                    noc.async_read_barrier();
                    out.push_back(out_subblock_tiles);
                }
            }
        }
    }
#ifdef HAS_BIAS
    if constexpr (num_blocks_w == 1) {
        bias.pop_front(bias_tiles);
    }
#endif
}
