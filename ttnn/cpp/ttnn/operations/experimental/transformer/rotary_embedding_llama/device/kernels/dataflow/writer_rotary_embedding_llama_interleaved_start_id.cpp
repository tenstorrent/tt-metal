// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    Noc noc;

    auto batch_start = get_arg(args::batch_start);
    auto batch_end = get_arg(args::batch_end);
    auto seq_t_start = get_arg(args::seq_t_start);
    auto seq_t_end = get_arg(args::seq_t_end);
    auto head_start = get_arg(args::head_start);
    auto head_end = get_arg(args::head_end);

    constexpr auto n_heads = get_arg(args::n_heads);
    constexpr auto Wt = get_arg(args::Wt);
    constexpr auto Ht = get_arg(args::Ht);
    constexpr auto rotary_Ht = get_arg(args::rotary_Ht);

    const auto s = TensorAccessor(tensor::output);

    DataflowBuffer dfb_out(dfb::out);
    // Zero-fill staging region (Wt tiles). Formerly a self-looped DFB — this kernel bound both
    // PRODUCER and CONSUMER, a shape Gen2 rejects for DM kernels — converted to a Scratchpad per
    // dm_self_loop_dfbs.md. The fake-FIFO calls translated away entirely: both FIFO pointers were
    // only ever read at their initial (base) position, so no index or wrap survives.
    Scratchpad<volatile uint32_t> zero_stage(scratch::zero);

    const uint32_t tile_bytes = dfb_out.get_entry_size();
    // Per-tile stride/size within the zero region. Its entries share `out`'s entry size: every
    // binding factory sets both to output_single_tile_size.
    const uint32_t zero_tile_bytes = tile_bytes;

#ifdef ARCH_QUASAR
    // Quasar: zero the staging region through the NoC, not with RISC element stores. The zeros are
    // consumed below as the source of a noc.async_write; Scratchpad::operator[] writes the cacheable
    // L1 view, which those NoC reads would not observe (and a fence cannot flush the D-cache, nor is
    // invalidate_l1_cache implemented). The NoC zero-fill lands in the same domain the reads use.
    noc.async_write_zeros(zero_stage, zero_stage.size_in_bytes());
    noc.write_zeros_l1_barrier();
#else
    for (uint32_t i = 0; i < zero_stage.size(); ++i) {
        zero_stage[i] = 0;
    }
#endif

    // Rotated rows (Wt tiles each) leave block_rows at a time under one write barrier.
#ifdef ROWS_PER_BLOCK
    constexpr uint32_t block_rows = ROWS_PER_BLOCK;
#else
    constexpr uint32_t block_rows = 1;
#endif
    const uint32_t rotary_seq_t_end = seq_t_end < rotary_Ht ? seq_t_end : rotary_Ht;
    const uint32_t my_rotary_seq_tiles = seq_t_start < rotary_seq_t_end ? rotary_seq_t_end - seq_t_start : 0;
    const uint32_t total_rows = (head_end - head_start) * my_rotary_seq_tiles;

    for (uint32_t batch_id = batch_start; batch_id < batch_end; ++batch_id) {
        uint32_t row = 0;
        uint32_t block_size = 0;
        uint32_t block_left = 0;
        CoreLocalMem<volatile uint32_t> out_read = zero_stage.local_mem();
        for (uint32_t head_num = head_start; head_num < head_end; ++head_num) {
            for (uint32_t seq_tile = seq_t_start; seq_tile < seq_t_end; ++seq_tile) {
                uint32_t output_curr_idx = batch_id * n_heads * Ht * Wt + head_num * Ht * Wt + seq_tile * Wt;
                const bool write_rotary_output = seq_tile < rotary_Ht;
                if (write_rotary_output && block_left == 0) {
                    block_size = total_rows - row < block_rows ? total_rows - row : block_rows;
                    block_left = block_size;
                    dfb_out.wait_front(block_size * Wt);
                    out_read = CoreLocalMem<volatile uint32_t>(dfb_out.get_read_ptr());
                }

                CoreLocalMem<volatile uint32_t> l1_read = write_rotary_output ? out_read : zero_stage.local_mem();
                const uint32_t l1_read_stride = write_rotary_output ? tile_bytes : zero_tile_bytes;
                const uint32_t write_bytes = write_rotary_output ? tile_bytes : zero_tile_bytes;
                for (uint32_t j = 0; j < Wt; j++) {
                    noc.async_write(l1_read, s, write_bytes, {}, {.page_id = output_curr_idx});
                    l1_read += l1_read_stride / sizeof(uint32_t);
                    output_curr_idx++;
                }

                if (!write_rotary_output) {
                    noc.async_write_barrier();
                    continue;
                }
                out_read = l1_read;
                ++row;
                if (--block_left == 0) {
                    noc.async_write_barrier();
                    dfb_out.pop_front(block_size * Wt);
                }
            }
        }
    }
}
