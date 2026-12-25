// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of tilize_pieces: row-major sticks -> tiles. With BYTES, the sticks are 8-bit pixels p and the output is
// (p - 127.5) / 127.5, computed in fp32.
// Compile-time args: tiles per row, BYTES. Runtime arg: tile rows.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr bool BYTES = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t cb_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_tiles = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    const uint32_t rows = get_arg_val<uint32_t>(0);
    if constexpr (!BYTES) {
        compute_kernel_hw_startup(cb_in, cb_out);
        compute_kernel_lib::tilize<Wt, cb_in, cb_out>(rows);
    } else {
        constexpr uint32_t half = 0x42ff0000;  // 127.5f
        constexpr uint32_t scale = 0x3c008081;  // 1 / 127.5f
        constexpr uint32_t u8 = static_cast<uint32_t>(DataFormat::UInt8);
        constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
        constexpr uint32_t DST = 4;
        static_assert(Wt % DST == 0);
        compute_kernel_hw_startup(cb_in, cb_tiles);
        for (uint32_t r = 0; r < rows; ++r) {
            compute_kernel_lib::tilize<Wt, cb_in, cb_tiles>(1);
            reconfig_data_format_srca(cb_in, cb_tiles);
            pack_reconfig_data_format(cb_tiles, cb_out);
            copy_init(cb_tiles);
            cb_wait_front(cb_tiles, Wt);
            cb_reserve_back(cb_out, Wt);
            for (uint32_t t = 0; t < Wt; t += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) {
                    copy_tile(cb_tiles, t + i, i);
                }
                typecast_tile_init<u8, f32>();
                for (uint32_t i = 0; i < DST; ++i) {
                    typecast_tile<u8, f32>(i);
                }
                binop_with_scalar_tile_init();
                for (uint32_t i = 0; i < DST; ++i) {
                    sub_unary_tile(i, half);
                    mul_unary_tile(i, scale);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) {
                    pack_tile(i, cb_out);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_tiles, Wt);
            cb_push_back(cb_out, Wt);
        }
    }
}
