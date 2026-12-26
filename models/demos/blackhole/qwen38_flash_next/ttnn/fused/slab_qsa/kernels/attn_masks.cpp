// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Attention core, second data-movement RISC: per key chunk the hidden blocks of the units' query tiles, from the
// selected-block bits (page = query row, bit b = compressed block b, four keys each) plus each query's own open block,
// and the live tile faces; then the output rows.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "attn_common.h"
void kernel_main() {
    const uint32_t position_addr = get_arg_val<uint32_t>(0), bits_addr = get_arg_val<uint32_t>(1),
                   out_addr = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3),
                   units = get_arg_val<uint32_t>(4);
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows"),
                       query_tiles_max = get_named_compile_time_arg_val("query_tiles_max");
    constexpr uint32_t window = get_named_compile_time_arg_val("bits_window");  // chunks per read of the bits
    constexpr auto position_args = TensorAccessorArgs<0>();
    constexpr auto bits_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<bits_args.next_compile_time_args_offset()>();
    const auto position = TensorAccessor(position_args, position_addr);
    const auto bits = TensorAccessor(bits_args, bits_addr);
    const auto out = TensorAccessor(out_args, out_addr);

    // column 0 of ones: the row sum of the probabilities
    cb_reserve_back(cb_ones, 1);
    auto* ones = reinterpret_cast<tt_l1_ptr uint16_t*>(get_write_ptr(cb_ones));
    for (uint32_t i = 0; i < 1024; ++i) {
        ones[i] = ((i >> 8) & 1) == 0 && (i & 15) == 0 ? 0x3F80 : 0;
    }
    cb_push_back(cb_ones, 1);
    cb_reserve_back(cb_fixed, FIXED_TILES);
    auto* fixed = reinterpret_cast<tt_l1_ptr uint16_t*>(get_write_ptr(cb_fixed));
    for (uint32_t i = 0; i < FIXED_TILES * 512; ++i) {
        reinterpret_cast<tt_l1_ptr uint32_t*>(fixed)[i] = 0;
    }
    const auto datum = [&](uint32_t tile, uint32_t row, uint32_t column) -> tt_l1_ptr uint16_t& {
        return fixed[tile * 1024 + (row >> 4) * 512 + (column >> 4) * 256 + (row & 15) * 16 + (column & 15)];
    };
    for (uint32_t k = 0; k < 32; ++k) {
        for (uint32_t t = 0; t < 4; ++t) {
            datum(FIXED_BLOCKS + t, k, 8 * t + k / 4) = HIDE_BF16;
        }
        datum(FIXED_KEYS + 1, k, k) = HIDE_BF16;
        for (uint32_t hidden = k + 1; (k & 3) != 3 && hidden < (k | 3) + 1; ++hidden) {
            datum(FIXED_OPEN, k, hidden) = 0x3F80;
        }
    }
    cb_push_back(cb_fixed, FIXED_TILES);
    cb_reserve_back(cb_scratch2, 1);
    const uint32_t scratch = (get_write_ptr(cb_scratch2) + 63) & ~63u, bits_base = scratch + 64;
    noc_async_read(position.get_noc_addr(0), scratch, 4);
    noc_async_read_barrier();
    const uint32_t p0 = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch), chunks = chunks_of(p0, rows);
    const uint32_t first_query = first / HEADS, queries = (first + units - 1) / HEADS - first_query + 1;
    constexpr uint32_t window_bytes = window * CHUNK_TILES;  // 8 blocks per key tile, one bit each
    constexpr uint32_t hide2[4] = {
        0x3F803F80, 0x3F800000, 0x3F80, 0};  // two selection bits -> two bf16 datums, 1 = hidden

    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t w = c % window;
        if (w == 0) {
            for (uint32_t i = 0; i < queries; ++i) {
                for (uint32_t r = 0; r < 32; ++r) {
                    noc_async_read(
                        bits.get_noc_addr((first_query + i) * 32 + r, c * CHUNK_TILES),
                        bits_base + (i * 32 + r) * window_bytes,
                        window_bytes);
                }
            }
            noc_async_read_barrier();
        }
        cb_reserve_back(cb_mask, query_tiles_max * HIDE_TILES);
        cb_reserve_back(cb_flags, 1);
        const uint32_t tiles = get_write_ptr(cb_mask);
        auto* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_flags));
        for (uint32_t i = 0; i < queries; ++i) {
            const uint32_t rows_base = bits_base + i * 32 * window_bytes + w * CHUNK_TILES;
            uint32_t any[2][2] = {};  // [rows 0..15, 16..31][blocks 0..31, 32..63]
            for (uint32_t r = 0; r < 32; ++r) {
                const auto* b = reinterpret_cast<tt_l1_ptr uint32_t*>(rows_base + r * window_bytes);
                any[r >> 4][0] |= b[0];
                any[r >> 4][1] |= b[1];
            }
            uint32_t faces = 0;
            for (uint32_t j = 0; j < CHUNK_TILES; ++j) {
                const uint32_t top = any[0][j >> 2] >> (8 * (j & 3)), bottom = any[1][j >> 2] >> (8 * (j & 3));
                faces |=
                    ((top & 0xF ? 1u : 0) | (top & 0xF0 ? 2u : 0) | (bottom & 0xF ? 4u : 0) | (bottom & 0xF0 ? 8u : 0))
                    << (4 * j);
            }
            const uint32_t diagonal = p0 / 32 + first_query + i;  // the key tile of the queries' own positions
            const bool own = diagonal / CHUNK_TILES == c;
            const uint32_t own_tile = diagonal % CHUNK_TILES;
            if (own) {
                faces |= 9u << (4 * own_tile);
            }
            for (uint32_t h = 0; h < HIDE_TILES; ++h) {
                if (!((faces >> (16 * h)) & 0xFFFF)) {
                    continue;
                }
                auto* hide = reinterpret_cast<tt_l1_ptr uint32_t*>(tiles + (i * HIDE_TILES + h) * 2048);
                for (uint32_t r = 0; r < 32; ++r) {
                    uint32_t b = reinterpret_cast<tt_l1_ptr uint32_t*>(rows_base + r * window_bytes)[h];
                    if (own && own_tile >> 2 == h &&
                        (r & 3) != 3) {  // the open block: FIXED_OPEN hides its keys past the query
                        b |= 1u << ((own_tile & 3) * 8 + r / 4);
                    }
                    auto* left = hide + (r >> 4) * 256 + (r & 15) * 8;
#pragma GCC unroll 8
                    for (uint32_t k = 0; k < 8; ++k, b >>= 2) {
                        left[k] = hide2[b & 3];
                    }
#pragma GCC unroll 8
                    for (uint32_t k = 0; k < 8; ++k, b >>= 2) {
                        left[128 + k] = hide2[b & 3];
                    }
                }
            }
            flags[2 * i] = faces;
            flags[2 * i + 1] = own ? own_tile + 1 : 0;
        }
        for (uint32_t i = queries; i < query_tiles_max; ++i) {
            flags[2 * i] = flags[2 * i + 1] = 0;
        }
        cb_push_back(cb_mask, query_tiles_max * HIDE_TILES);
        cb_push_back(cb_flags, 1);
    }
    const uint32_t tile_bytes = get_tile_size(cb_out);
    for (uint32_t u = first; u < first + units; ++u) {
        cb_wait_front(cb_out, DIM_TILES);
        const uint32_t src = get_read_ptr(cb_out), page = (u / HEADS) * HEADS * DIM_TILES + (u % HEADS) * DIM_TILES;
        for (uint32_t d = 0; d < DIM_TILES; ++d) {
            noc_async_write(src + d * tile_bytes, out.get_noc_addr(page + d), tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, DIM_TILES);
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
}
