// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/scratchpad.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/local_tensor_accessor.h"
#include "embeddings_common.hpp"
#include "experimental/kernel_args.h"

void kernel_main() {
    Noc noc;

    const std::uint32_t batch_offset = get_arg(args::batch_offset);
    const std::uint32_t weights_offset = get_arg(args::weights_offset);
    const std::uint32_t num_rows = get_arg(args::num_rows);

    const std::uint32_t index_idx = get_arg(args::index_idx);

    constexpr uint32_t input_page_size = get_arg(args::input_page_size);
    constexpr uint32_t weight_stick_size = get_arg(args::weight_stick_size);

    constexpr uint32_t rows_per_block = get_arg(args::rows_per_block);  // Input elems per block
    constexpr uint32_t input_block_size_bytes = get_arg(args::input_block_size_bytes);

    constexpr uint32_t chunk_size = get_arg(args::chunk_size);
    constexpr uint32_t num_chunks = get_arg(args::num_chunks);
    constexpr uint32_t last_chunk_size = get_arg(args::last_chunk_size);

    const auto input = TensorAccessor(tensor::input);
    const auto weights = TensorAccessor(tensor::weights);

    // The local weight cache exists only for the embeddings types that serve some weight rows out of
    // local SRAM, so it is bound (and named) only on those builds.
#if defined PADDED
    prepare_local_cache(noc, scratch::local_cache, weights, weight_stick_size, get_arg(args::pad_token));
#elif defined BINARY
    prepare_local_cache(noc, scratch::local_cache, weights, weight_stick_size);
#endif

#ifdef OUTPUT_SHARDED
    // The output is sharded: this reader writes the weight sticks it gathers straight into its own
    // output shard, one chunk_size-strided row after another (the host checks they fit).
    static_assert(num_chunks == 1, "the host never chunks the rows of a sharded output");
    LocalTensorAccessor<uint8_t> out_shard(tensor::out_shard);
    uint32_t out_offset = 0;  // byte offset of the next row in the shard
#else
    // dfb_in0 stages the weight sticks this reader gathers; a writer kernel drains it to the output
    // tensor.
    DataflowBuffer dfb_in0(dfb::in0);
#endif
    // The index scratch is this reader's private page for the block of indices it is working through:
    // the NoC reads into it via the scratchpad object and the RISC reads the indices back.
    Scratchpad<volatile input_token_t> index_scratch(scratch::in1);

    uint32_t curr_row = batch_offset;  // Number of pages/rows we have read from input so far
    uint32_t offset = weights_offset;  // Which input elem we are on (bytes offset from start of row)
    uint32_t index = index_idx;
    uint32_t input_elem_size_bytes = input_block_size_bytes / rows_per_block;

#if !defined PADDED && !defined BINARY && !defined OUTPUT_SHARDED
    // Consecutive equal tokens (token_type_ids of a single-segment batch are all 0, repeated padding) would all
    // fetch the same weight page from one DRAM bank; copy the row already staged for the previous token instead.
    // This relies on three facts about dfb_in0: (1) this reader is its only producer, (2) the writer only reads it,
    // and (3) it is a FIFO ring (two slots whenever the core has more than one row, see
    // embeddings_rm_program_factory.cpp), so the previous token's slot keeps its row, even after push_back, until
    // the ring wraps and this reader reserves that slot again.
    CoreLocalMem<uint8_t> prev_mem(static_cast<uint8_t*>(nullptr));
    input_token_t prev_token = 0;
    bool have_prev = false;
#endif

#ifdef KEEP_ROWS
    // MK.1 keep: a bfloat16 TILE column over the weight rows; weight row w's value is element (w % 32, 0) of tile
    // w / 32 (face 0 rows 0-15, face 2 rows 16-31: byte (w % 32 < 16 ? 0 : 1024) + (w % 16) 32 of the page). The
    // reader fetches the KEEP_ALIGN-byte piece holding it (one read a piece: consecutive rows share it).
    static_assert(KEEP_ALIGN >= 32 && (KEEP_ALIGN & (KEEP_ALIGN - 1)) == 0, "keep pieces: a power of two >= 32 B");
#if defined PADDED || defined BINARY || defined OUTPUT_SHARDED
#error "keep: GENERIC embeddings, an interleaved output"
#endif
    const auto keep = TensorAccessor(tensor::keep);
    Scratchpad<volatile uint16_t> keep_scratch(scratch::keep_sp);
    uint32_t keep_piece = 0xFFFFFFFF;  // (tile << 16 | piece offset) of the piece in keep_scratch
#endif

    bool read_indices = true;
#ifdef INDEX_STRIDE
    // PW.1 index stride r: id positions [r first row, r (first row + num_rows)); output row i reads weight row
    // idx[r i] / r, the other r - 1 positions are skipped
    constexpr uint32_t stride = INDEX_STRIDE;
#else
    constexpr uint32_t stride = 1;
#endif
    for (uint32_t i = 0; i < num_rows * stride; ++i) {
        if (read_indices) {
            noc.async_read(
                input, index_scratch, input_block_size_bytes, {.page_id = curr_row, .offset_bytes = offset}, {});
            noc.async_read_barrier();
            read_indices = false;
        }
        input_token_t token;
        {
            // The NoC rewrites this scratchpad with each new index block, so on Quasar the DM core's L2
            // may still hold the previous block; scoped_lock invalidates the line before the read.
            // No-op on WH/BH.
            auto index_lock = index_scratch.scoped_lock(index, 1);
            token = index_scratch[index];
        }
        const bool emit = stride == 1 || (i % stride) == 0;  // (PW.1: one output row a stride of ids)
        if constexpr (stride > 1) {
            token = token / stride;
        }

#ifdef KEEP_ROWS
        bool zero_row = false;
        if (emit) {
            const uint32_t w = decoded_token_id(token);
            const uint32_t y = w % 32;
            const uint32_t byte = (y < 16 ? 0u : 1024u) + (y % 16) * 32u;
            const uint32_t piece_off = byte & ~(uint32_t)(KEEP_ALIGN - 1);
            const uint32_t piece = ((w / 32) << 16) | piece_off;
            if (piece != keep_piece) {
                noc.async_read(keep, keep_scratch, KEEP_ALIGN, {.page_id = w / 32, .offset_bytes = piece_off}, {});
                noc.async_read_barrier();
                keep_piece = piece;
            }
            const uint32_t e = (byte - piece_off) / 2;
            auto keep_lock = keep_scratch.scoped_lock(e, 1);
            zero_row = (keep_scratch[e] & 0x7FFF) == 0;  // (+-0.0: the row's padding)
        }
#endif
        for (uint32_t chunk = 0; emit && chunk < num_chunks; ++chunk) {
#ifdef OUTPUT_SHARDED
            const CoreLocalMem<uint8_t> l1_write_mem = out_shard.local_mem() + out_offset;
#else
            dfb_in0.reserve_back(1);
            const CoreLocalMem<uint8_t> l1_write_mem(dfb_in0.get_write_ptr());
#endif
            uint32_t current_chunk_size = (chunk < num_chunks - 1) ? chunk_size : last_chunk_size;
            uint32_t chunk_offset = chunk * chunk_size;
#if !defined PADDED && !defined BINARY && !defined OUTPUT_SHARDED
#ifdef KEEP_ROWS
            if (zero_row) {  // MK.1: the row's bytes zero, NoC reads of the core's zero region (an equal next token
                             // copies them: the same weight row, the same keep)
                for (uint32_t b = 0; b < current_chunk_size; b += MEM_ZEROS_SIZE) {
                    const uint32_t n =
                        current_chunk_size - b < MEM_ZEROS_SIZE ? current_chunk_size - b : MEM_ZEROS_SIZE;
                    noc.async_read(
                        CoreLocalMem<uint32_t>(reinterpret_cast<uint32_t*>(MEM_ZEROS_BASE)),
                        l1_write_mem + b,
                        n,
                        {.offset_bytes = 0},
                        {});
                }
            } else
#endif
                if (num_chunks == 1 && have_prev && token == prev_token) {
                // With a single staging slot the reserve returns the same slot, which already holds the row.
                if (!(prev_mem == l1_write_mem)) {
                    noc.async_read(prev_mem, l1_write_mem, current_chunk_size, {.offset_bytes = 0}, {});
                }
            } else {
                read_token_async(noc, token, weights, l1_write_mem, current_chunk_size, chunk_offset);
            }
            prev_mem = l1_write_mem;
            prev_token = token;
            have_prev = true;
#else
            read_token_async(noc, token, weights, l1_write_mem, current_chunk_size, chunk_offset);
#endif
            noc.async_read_barrier();
#ifdef OUTPUT_SHARDED
            out_offset += chunk_size;
#else
            dfb_in0.push_back(1);
#endif
        }

        index++;
        uint32_t total_bytes_into_page = offset + index * input_elem_size_bytes;
        bool end_of_block = index == rows_per_block;
        bool end_of_page = total_bytes_into_page == input_page_size;
        if (end_of_block || end_of_page) {
            offset += input_block_size_bytes;
            if (end_of_page) {
                offset = 0;
                curr_row++;
            }
            index = 0;
            read_indices = true;
        }
    }
}
