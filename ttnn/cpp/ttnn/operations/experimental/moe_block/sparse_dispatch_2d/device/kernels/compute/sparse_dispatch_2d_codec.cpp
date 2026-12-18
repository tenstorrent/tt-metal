// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_layout.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_names.hpp"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"

// Both directions use the native packer. On the owner, BFP8_b conversion
// matches the expert injector's rounding and 16-value exponent groups.
constexpr uint32_t piece_tiles =
    sparse_dispatch_2d_layout::codec::tiles(get_named_compile_time_arg_val(sparse_dispatch_2d_names::kGroupsPerPiece));

inline void convert_piece(uint32_t src, uint32_t index, uint32_t dst) {
    tile_regs_acquire();
    for (uint32_t j = 0; j < piece_tiles; ++j) {
        copy_tile(src, index + j, j);
    }
    tile_regs_commit();
    cb_reserve_back(dst, piece_tiles);
    tile_regs_wait();
    for (uint32_t j = 0; j < piece_tiles; ++j) {
        pack_tile(j, dst);
    }
    tile_regs_release();
    cb_push_back(dst, piece_tiles);
}

void kernel_main() {
    constexpr uint32_t cb_incoming = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kIncomingCb);
    constexpr uint32_t cb_input = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kInputCb);
    constexpr uint32_t cb_queue = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kQueueCb);
    constexpr uint32_t cb_encoded = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kEncodedCb);
    constexpr uint32_t cb_output = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kOutputCb);
    constexpr uint32_t waves = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWaves);
    constexpr uint32_t pieces = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kPieces);
    constexpr uint32_t n = waves * pieces;
    constexpr uint32_t pages = waves * get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMeshRows) *
                               get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMeshColumns);
    compute_kernel_hw_startup(cb_input, cb_encoded);
    copy_init(cb_input);
    for (uint32_t i = 0; i < n; ++i) {
        cb_wait_front(cb_input, piece_tiles);
        convert_piece(cb_input, 0, cb_encoded);
        cb_pop_front(cb_input, piece_tiles);
    }

    // Hold the landing area at a fixed read pointer. Only queued pages are
    // ready to unpack. read_tile_value broadcasts the page index to all TRISCs.
    constexpr uint32_t incoming_tiles = pages * pieces * piece_tiles;
    reconfig_data_format_srca(cb_input, cb_incoming);
    pack_reconfig_data_format(cb_encoded, cb_output);
    copy_init(cb_incoming);
    cb_wait_front(cb_incoming, incoming_tiles);
    for (;;) {
        cb_wait_front(cb_queue, 1);
        auto page = read_tile_value(cb_queue, 0, 0);
        cb_pop_front(cb_queue, 1);
        if (page >= pages) {
            break;
        }
        for (uint32_t part = 0; part < pieces; ++part) {
            convert_piece(cb_incoming, piece_tiles * (page * pieces + part), cb_output);
        }
    }
    cb_pop_front(cb_incoming, incoming_tiles);
}
