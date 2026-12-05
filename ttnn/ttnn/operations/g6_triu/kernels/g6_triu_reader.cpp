// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_triu reader (NCRISC / NoC0).
//
// Block operations (op_design.md Block schedule):
//   load_nonzero_tiles_block : one cb_reserve_back(block_tiles), a DRAM read for every keep/edge
//                              slot of the block issued back to back, ONE read barrier
//   mask_edge_tiles_block    : for each edge slot, RISC-V stores of 0x0000 into the leading z(r)
//                              elements of every in-tile row (kept bits never touched => bit copy)
//   then one cb_push_back(block_tiles).
// Zero tiles are never read; their slots stay unused (the writer never writes them from here).
//
// Raw dataflow for the DRAM page loop: no kernel_lib helper reads interleaved pages by a computed
// page list with a per-tile class skip (op_design.md "Helpers considered and rejected").

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "g6_triu_tile_class.hpp"

namespace {

constexpr uint32_t FACE_DIM = 16;

// Zero the first z(r) = clamp(r - delta, 0, 32) elements of every row r of one tile.
// Faces: 0 = rows 0-15 / cols 0-15, 1 = rows 0-15 / cols 16-31, 2 = rows 16-31 / cols 0-15, 3 = rows 16-31 / cols
// 16-31. ElemBytes is derived from the page size (single source: the host's page_bytes CT arg).
template <uint32_t ElemBytes>
FORCE_INLINE void mask_edge_tile(uint32_t tile_addr, int32_t delta) {
    constexpr uint32_t FACE_ROW_BYTES = FACE_DIM * ElemBytes;
    constexpr uint32_t FACE_BYTES = FACE_DIM * FACE_ROW_BYTES;
    for (uint32_t r = 0; r < g6_triu::TILE_DIM; ++r) {
        int32_t z = static_cast<int32_t>(r) - delta;
        if (z <= 0) {
            continue;
        }
        const uint32_t zu = z >= static_cast<int32_t>(g6_triu::TILE_DIM) ? g6_triu::TILE_DIM : static_cast<uint32_t>(z);
        const uint32_t row_face = r < FACE_DIM ? 0 : 2;
        const uint32_t row_base = tile_addr + row_face * FACE_BYTES + (r % FACE_DIM) * FACE_ROW_BYTES;
        const uint32_t left = zu < FACE_DIM ? zu : FACE_DIM;
        dataflow_kernel_lib::fill_l1_range<ElemBytes>(row_base, left * ElemBytes, 0);
        if (zu > FACE_DIM) {
            dataflow_kernel_lib::fill_l1_range<ElemBytes>(row_base + FACE_BYTES, (zu - FACE_DIM) * ElemBytes, 0);
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tensor_w_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t tensor_h_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t tile_stride = get_compile_time_arg_val(4);  // list stride: num_cores (cyclic) or 1 (contiguous)
    constexpr uint32_t page_bytes = get_compile_time_arg_val(5);
    constexpr auto input_args = TensorAccessorArgs<6>();
    constexpr uint32_t elem_bytes = page_bytes / (g6_triu::TILE_DIM * g6_triu::TILE_DIM);
    static_assert(elem_bytes * g6_triu::TILE_DIM * g6_triu::TILE_DIM == page_bytes, "page must be a whole 32x32 tile");

    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const int32_t d = static_cast<int32_t>(get_common_arg_val<uint32_t>(1));
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t core_tiles = get_arg_val<uint32_t>(1);

    const auto input_accessor = TensorAccessor(input_args, input_addr, page_bytes);

    g6_triu::TileCursor cursor = g6_triu::make_cursor<tensor_w_tiles, tensor_h_tiles, tile_stride>(first_tile);

    for (uint32_t m0 = 0; m0 < core_tiles; m0 += block_tiles) {
        const uint32_t n = (core_tiles - m0) < block_tiles ? (core_tiles - m0) : block_tiles;  // ragged in work only
        cb_reserve_back(cb_input_tiles, block_tiles);
        const uint32_t block_addr = get_write_ptr(cb_input_tiles);

        // load_nonzero_tiles_block
        const g6_triu::TileCursor block_start = cursor;
        bool any_edge = false;
        for (uint32_t s = 0; s < n; ++s) {
            const g6_triu::TileClass cls = g6_triu::classify(cursor.delta(d));
            if (cls != g6_triu::TileClass::Zero) {
                noc_async_read_tile(cursor.t, input_accessor, block_addr + s * page_bytes);
                any_edge |= (cls == g6_triu::TileClass::Edge);
            }
            g6_triu::advance<tensor_w_tiles, tensor_h_tiles, tile_stride>(cursor);
        }
        noc_async_read_barrier();

        // mask_edge_tiles_block
        if (any_edge) {
            g6_triu::TileCursor c = block_start;
            for (uint32_t s = 0; s < n; ++s) {
                const int32_t delta = c.delta(d);
                if (g6_triu::classify(delta) == g6_triu::TileClass::Edge) {
                    mask_edge_tile<elem_bytes>(block_addr + s * page_bytes, delta);
                }
                g6_triu::advance<tensor_w_tiles, tensor_h_tiles, tile_stride>(c);
            }
        }

        cb_push_back(cb_input_tiles, block_tiles);  // nominal quantum (ring-wrap invariant)
    }
}
