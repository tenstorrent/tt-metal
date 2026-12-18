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
    constexpr std::uint32_t batch = get_arg(args::batch);
    constexpr std::uint32_t num_blocks_h = get_arg(args::num_blocks_h);
    constexpr std::uint32_t num_blocks_w = get_arg(args::num_blocks_w);
    constexpr std::uint32_t num_blocks_k = get_arg(args::num_blocks_k);
    constexpr std::uint32_t in1_block_tiles = get_arg(args::in1_block_tiles);
    constexpr std::uint32_t out_block_tiles = get_arg(args::out_block_tiles);
    constexpr std::uint32_t out_chunk_tiles = get_arg(args::out_chunk_tiles);

    DataflowBuffer in1(dfb::in1);
    DataflowBuffer out(dfb::out);
    Noc noc;
    const std::uint32_t in1_entry = in1.get_entry_size();
    const std::uint32_t out_entry = out.get_entry_size();
    const auto in1_src = TensorAccessor(tensor::in1_src);
    const auto out_dst = TensorAccessor(tensor::out_dst);
#ifdef HAS_BIAS
    constexpr std::uint32_t bias_tiles = get_arg(args::bias_tiles);
    DataflowBuffer bias(dfb::bias);
    const std::uint32_t bias_entry = bias.get_entry_size();
    const auto bias_src = TensorAccessor(tensor::bias_src);
    std::uint32_t bias_page = 0;
#endif

    std::uint32_t in1_page = 0;
    std::uint32_t out_page = 0;
    for (std::uint32_t b = 0; b < batch; ++b) {
        for (std::uint32_t bh = 0; bh < num_blocks_h; ++bh) {
            for (std::uint32_t bw = 0; bw < num_blocks_w; ++bw) {
                for (std::uint32_t k = 0; k < num_blocks_k; ++k) {
                    in1.reserve_back(in1_block_tiles);
                    for (std::uint32_t t = 0; t < in1_block_tiles; ++t) {
                        noc.async_read(
                            in1_src, in1, in1_entry, {.page_id = in1_page++}, {.offset_bytes = t * in1_entry});
                    }
                    noc.async_read_barrier();
                    in1.push_back(in1_block_tiles);
                }
#ifdef HAS_BIAS
                if (num_blocks_w > 1 || (b == 0 && bh == 0)) {
                    bias.reserve_back(bias_tiles);
                    for (std::uint32_t t = 0; t < bias_tiles; ++t) {
                        noc.async_read(
                            bias_src, bias, bias_entry, {.page_id = bias_page++}, {.offset_bytes = t * bias_entry});
                    }
                    noc.async_read_barrier();
                    bias.push_back(bias_tiles);
                }
#endif
                for (std::uint32_t s = 0; s < out_block_tiles; s += out_chunk_tiles) {
                    out.wait_front(out_chunk_tiles);
                    for (std::uint32_t t = 0; t < out_chunk_tiles; ++t) {
                        noc.async_write(
                            out, out_dst, out_entry, {.offset_bytes = t * out_entry}, {.page_id = out_page++});
                    }
                    noc.async_write_barrier();
                    out.pop_front(out_chunk_tiles);
                }
            }
        }
    }
}
