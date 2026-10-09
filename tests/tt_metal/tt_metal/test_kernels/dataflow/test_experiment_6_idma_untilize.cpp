// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/device_print.h"
#include "experimental/kernel_args.h"
#include "internal/tt-2xx/quasar/overlay/addrgen_api.hpp"
#include "internal/tt-2xx/quasar/overlay/cmdbuff_api.hpp"

using namespace overlay;

void kernel_main() {
    constexpr std::uint32_t in_addr = get_arg(args::in_addr);
    constexpr std::uint32_t out_addr = get_arg(args::out_addr);
    constexpr std::uint32_t rows = get_arg(args::rows);
    constexpr std::uint32_t cols = get_arg(args::cols);
    constexpr std::uint32_t element_bytes = get_arg(args::element_bytes);

    constexpr std::uint32_t tile_dim = 32;
    constexpr std::uint32_t face_dim = 16;
    constexpr std::uint32_t faces_per_row = tile_dim / face_dim;
    constexpr std::uint32_t piece_bytes = face_dim * element_bytes;
    constexpr std::uint32_t row_bytes = cols * element_bytes;
    constexpr std::uint32_t tile_bytes = tile_dim * tile_dim * element_bytes;
    constexpr std::uint32_t pieces_per_tile = tile_dim * tile_dim / face_dim;
    constexpr std::uint32_t tile_rows = rows / tile_dim;
    constexpr std::uint32_t tile_cols = cols / tile_dim;

    reset_cmdbuf_0();
    idma_setup_as_copy_cmdbuf_0(false);
    setup_vcs_cmdbuf_0(NocVcs::READ);
    setup_trids_cmdbuf_0(0);
    set_len_cmdbuf_0(piece_bytes);

    reset_addrgen_0();
    setup_src_inner_loop_addrgen_0({.stride = piece_bytes, .end = tile_bytes});
    setup_dest_inner_loop_addrgen_0({.stride = row_bytes, .end = face_dim * row_bytes});
    setup_dest_outer_loop_addrgen_0({.stride = piece_bytes, .end = faces_per_row * piece_bytes});
    setup_dest_face_size_addrgen_0(face_dim * row_bytes);

    for (std::uint32_t tile_row = 0; tile_row < tile_rows; ++tile_row) {
        for (std::uint32_t tile_col = 0; tile_col < tile_cols; ++tile_col) {
            // The face step accumulates across tiles, so each tile restarts the counters from its own base.
            reset_counters_addrgen_0();
            setup_src_base_start_addrgen_0(in_addr + (tile_row * tile_cols + tile_col) * tile_bytes);
            setup_dest_base_start_addrgen_0(
                out_addr + tile_row * tile_dim * row_bytes + tile_col * tile_dim * element_bytes);
            for (std::uint32_t piece = 0; piece < pieces_per_tile; ++piece) {
                push_both_addrgen_0();
                issue_cmdbuf_0();
            }
        }
    }

    while (!idma_acked_cmdbuf_0()) {
    }

    DEVICE_PRINT("idma untilize done: {} tiles of {} pieces\n", tile_rows * tile_cols, pieces_per_tile);
}
