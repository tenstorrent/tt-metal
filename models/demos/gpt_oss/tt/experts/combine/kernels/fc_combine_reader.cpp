// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the combine fused with the ring reduce-scatter (../fused_rs.py).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"

constexpr uint32_t cb_combine_input_id = tt::CBIndex::c_0;

constexpr uint32_t num_experts = get_compile_time_arg_val(0);
// Number of tile-sized CB pages needed to hold this core's slice of one emb_dim row: the whole row
// (ceil(emb_dim / 1024) when emb_dim is a multiple of 32 but not 1024) unless the factory slices emb_dim.
constexpr uint32_t emb_dim_cb_tiles = get_compile_time_arg_val(1);
// Raw byte count of this core's slice of one emb_dim row — used for the NoC read so we transfer
// exactly those bytes and tolerate non-1024-aligned embedding dims.
constexpr uint32_t emb_dim_bytes = get_compile_time_arg_val(2);
// Experts read per NoC barrier: num_experts (all of a token's rows at once) when the factory sized
// c_0 for it, else 1. One barrier per 8 KB row left the reader latency-bound.
constexpr uint32_t experts_per_batch = get_compile_time_arg_val(3);
constexpr auto combine_accessor_args = TensorAccessorArgs<4>();
// Row-indexed combine: combine_output is a [rows, emb] table and slot j of token t reads row row_index[t, j]; a
// 32-token chunk of index pages is read at once into cb_row_index. Slots pointing at skip_row are not read: the
// expert skip drops them, so their c_0 slot only has to hold finite data (all of c_0 is zeroed once, then holds
// earlier real rows).
constexpr uint32_t ri_off = combine_accessor_args.next_compile_time_args_offset();
constexpr bool row_indexed = get_compile_time_arg_val(ri_off) != 0;
constexpr uint32_t skip_row = get_compile_time_arg_val(ri_off + 1);
constexpr uint32_t row_index_aligned_page_size = get_compile_time_arg_val(ri_off + 2);
// The table's row count: a row index at or past it is not read (a bad index must not read past the table).
constexpr uint32_t table_rows = get_compile_time_arg_val(ri_off + 3);
// c_0's total page count (every slot of the ring), from the factory: zeroed once below.
constexpr uint32_t c0_pages = get_compile_time_arg_val(ri_off + 4);
constexpr auto row_index_accessor_args = TensorAccessorArgs<ri_off + 5>();
constexpr uint32_t cb_row_index_id = tt::CBIndex::c_5;

constexpr uint32_t TOKENS_PER_CHUNK = 32;

// FUSE_RS: this core's chunks come in num_parts parts (RS slices in the order the fused reduce-scatter
// reads them), each [token_start, token_start + 32 * nchunks); RT args 5.. = num_parts, stride_tokens,
// then (token_start, nchunks) per part; a part's chunks are stride_tokens apart (chunks dealt round-robin over cores).
void kernel_main() {
    uint32_t combine_addr = get_arg_val<uint32_t>(0);
    uint32_t token_start_idx = get_arg_val<uint32_t>(1);
    uint32_t num_chunks = get_arg_val<uint32_t>(2);
    // Byte offset of this core's emb slice within a combine row (0 when the factory does not slice emb_dim).
    const uint32_t slice_offset_bytes = get_arg_val<uint32_t>(3);

    Noc noc;
    CircularBuffer cb_combine_input(cb_combine_input_id);

    const auto combine_addrg = TensorAccessor(combine_accessor_args, combine_addr);
    const uint32_t input_tile_size = cb_combine_input.get_tile_size();

    uint32_t row_index_l1 = 0;
    if constexpr (row_indexed) {
        CircularBuffer cb_row_index(cb_row_index_id);
        row_index_l1 = cb_row_index.get_write_ptr();
        // Zero all of c_0 once (every slot of the ring) so a skipped slot never hands compute uninitialized bytes.
        cb_combine_input.reserve_back(c0_pages);
        noc.async_write_zeros(cb_combine_input, c0_pages * cb_combine_input.get_tile_size());
        noc.write_zeros_l1_barrier();
    }

    constexpr uint32_t kPartsArg = 5;
    const uint32_t num_parts = get_arg_val<uint32_t>(kPartsArg);
    const uint32_t stride_tokens = get_arg_val<uint32_t>(kPartsArg + 1);
    for (uint32_t part = 0; part < num_parts; ++part) {
        token_start_idx = get_arg_val<uint32_t>(kPartsArg + 2 + 2 * part);
        const uint32_t part_chunks = get_arg_val<uint32_t>(kPartsArg + 3 + 2 * part);
        for (uint32_t chunk = 0; chunk < part_chunks; ++chunk) {
            if constexpr (row_indexed) {
                const auto row_index_addrg =
                    TensorAccessor(row_index_accessor_args, get_arg_val<uint32_t>(4), row_index_aligned_page_size);
                for (uint32_t i = 0; i < TOKENS_PER_CHUNK; ++i) {
                    noc.async_read(
                        row_index_addrg,
                        CoreLocalMem<uint32_t>(row_index_l1 + i * row_index_aligned_page_size),
                        row_index_aligned_page_size,
                        {.page_id = token_start_idx + i},
                        {});
                }
                noc.async_read_barrier();
            }
            for (uint32_t token_idx = 0; token_idx < TOKENS_PER_CHUNK; ++token_idx) {
                uint32_t global_token_idx = token_start_idx + token_idx;

                for (uint32_t expert_base = 0; expert_base < num_experts; expert_base += experts_per_batch) {
                    cb_combine_input.reserve_back(experts_per_batch * emb_dim_cb_tiles);
                    for (uint32_t e = 0; e < experts_per_batch; ++e) {
                        const uint32_t expert_idx = expert_base + e;
                        uint32_t expert_page_idx = global_token_idx * num_experts + expert_idx;
                        if constexpr (row_indexed) {
                            expert_page_idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                row_index_l1 + token_idx * row_index_aligned_page_size)[expert_idx];
                            ASSERT(expert_page_idx == skip_row || expert_page_idx < table_rows);
                        }
                        if (row_indexed && (expert_page_idx == skip_row || expert_page_idx >= table_rows)) {
                            continue;
                        }
                        noc.async_read(
                            combine_addrg,
                            cb_combine_input,
                            emb_dim_bytes,
                            {.page_id = expert_page_idx, .offset_bytes = slice_offset_bytes},
                            {.offset_bytes = e * emb_dim_cb_tiles * input_tile_size});
                    }
                    noc.async_read_barrier();
                    cb_combine_input.push_back(experts_per_batch * emb_dim_cb_tiles);
                }
            }
            token_start_idx += stride_tokens;
        }
    }  // parts
    (void)num_chunks;
}
