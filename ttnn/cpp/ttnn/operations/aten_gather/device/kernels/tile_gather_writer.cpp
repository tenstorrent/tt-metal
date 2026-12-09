// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_gather / tile_gather — WRITER (BRISC, NoC1).
//
// store_tiles_block: per cb_tiles page (one staged source tile + header {mask, output page of the block's k0}) one
// whole-tile write per set bit i of the mask, to output page base + i * QT (the k innermost unit order puts position
// k0 + i of the block QT pages after position k0). The page is popped once its writes have left L1 (flush, not a
// barrier: the DRAM acks overlap the next page's writes); one write barrier ends the kernel. The writer needs no walk
// of its own: it consumes pages until it has written its core_num_tiles output tiles.
//
// The tile goes from the page straight to DRAM: no assembly slot (cb_output_tiles is not needed — every output tile is
// one whole source tile, bits unchanged).
//
// Partial matrices (non_aligned: the matrix's rows or columns end mid-tile, `partial`): the staged tile of a matrix's
// last tile row / column carries x's padding rows / columns, which must not reach the output. Before its writes, the
// writer zeroes them in the staged copy itself (row_gather::zero_tile_padding: NoC zeros for the padding rows and an
// all-padding face column, RISC stores for the partial face-row tails), from the tile's position in its matrix
// (qt = output page mod QT, tile t = qt mod tiles_per_matrix).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "row_gather_common.hpp"
#include "aten_gather_args.hpp"

using namespace row_gather;

void kernel_main() {
    namespace ct = ::aten_gather::tile_gather::writer_ct;
    namespace common = ::aten_gather::tile_gather::writer_common;
    namespace rt = ::aten_gather::tile_gather::writer_rt;
    constexpr uint32_t cb_tiles = get_compile_time_arg_val(ct::CB_TILES);
    constexpr uint32_t header_bytes = get_compile_time_arg_val(ct::HEADER_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr bool partial = get_compile_time_arg_val(ct::PARTIAL) != 0;  // the matrix's rows / columns end mid-tile
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(ct::ELEM_BYTES);
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
    constexpr uint32_t face_row_bytes = FACE_WIDTH * elem_bytes;
    constexpr uint32_t face_bytes = FACE_HEIGHT * face_row_bytes;

    static_assert(tile_bytes <= NOC_MAX_BURST_SIZE, "one packet per output tile");
    static_assert(tile_bytes == 4 * face_bytes);

    const uint32_t out_addr = get_common_arg_val<uint32_t>(common::OUT_ADDR);
    // QT: output pages between positions k and k + 1
    const uint32_t qt_tiles = get_common_arg_val<uint32_t>(common::QT_TILES);
    const uint32_t core_num_tiles = get_arg_val<uint32_t>(rt::NUM_TILES);
    // partial matrices: tiles per matrix, tile columns per matrix, valid rows / columns of the last tile row / column
    const uint32_t tiles_per_matrix = get_common_arg_val<uint32_t>(common::TILES_PER_MATRIX);
    const uint32_t mat_col_tiles = get_common_arg_val<uint32_t>(common::MAT_COL_TILES);
    const uint32_t last_rows = get_common_arg_val<uint32_t>(common::LAST_ROWS);
    const uint32_t last_cols = get_common_arg_val<uint32_t>(common::LAST_COLS);

    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    [[maybe_unused]] const Noc noc;  // NoC1

    uint32_t written = 0;
    while (written < core_num_tiles) {
        {
            MaybeDeviceZoneScope("tg_w_wait");  // starved on the reader's staged tile
            cb_wait_front(cb_tiles, 1);
        }
        MaybeDeviceZoneScope("tg_w_write");  // padding zeroing + the fan-out writes of one staged tile + flush
        invalidate_l1_cache();               // the header was stored by NCRISC
        const uint32_t page = get_read_ptr(cb_tiles);
        volatile tt_l1_ptr uint32_t* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
        uint32_t mask = header[0];
        const uint32_t base = header[1];
        if constexpr (partial) {
            const uint32_t t = (base % qt_tiles) % tiles_per_matrix;  // the tile's position in its matrix
            const uint32_t tr = t / mat_col_tiles;
            const uint32_t tc = t - tr * mat_col_tiles;
            const uint32_t vr = (tr + 1) * mat_col_tiles == tiles_per_matrix ? last_rows : TILE_HEIGHT;
            const uint32_t vc = tc + 1 == mat_col_tiles ? last_cols : TILE_WIDTH;
            if (vr < TILE_HEIGHT || vc < TILE_WIDTH) {
                zero_tile_padding<elem_bytes, face_row_bytes, face_bytes>(noc, page + header_bytes, vr, vc);
                noc.write_zeros_l1_barrier();
            }
        }
        for (uint32_t i = 0; mask != 0; ++i, mask >>= 1) {
            if (mask & 1u) {
                noc_async_write<tile_bytes>(page + header_bytes, out_acc.get_noc_addr(base + i * qt_tiles), tile_bytes);
                ++written;
            }
        }
        noc_async_writes_flushed();  // the page's bytes have left L1: the reader may reuse it
        cb_pop_front(cb_tiles, 1);
    }
    MaybeDeviceZoneScope("tg_w_drain");  // the last writes' acks
    noc_async_write_barrier();
}
