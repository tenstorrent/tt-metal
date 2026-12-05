// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// PROVENANCE: derived from qsa_q4/kernels/post_attention_compute.cpp (B2-QSA). Change (B2-QSA P2, NEW file; the
// original stays the default): the tile count per core is the compile-time argument T (2, 4 or 8) instead of the
// constant 8; sigmoid groups of min(T, 4) tiles, products in pairs. Same math, same CBs and same push / pop pattern as
// the original: cb 0 gate (T), cb 3 row-major attention rows (T pages, tilized into cb 1), cb 2 sigmoid, cb 16 out; the
// writer (qsa_gr_read writer, batch T) waits for T output tiles.

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    static_assert(T == 2 || T == 4 || T == 8, "T must be 2, 4 or 8");
    constexpr uint32_t cb_gate = 0, cb_att = 1, cb_sig = 2, cb_rm = 3, cb_out = 16, group_tiles = T < 4 ? T : 4;
    compute_kernel_hw_startup(cb_gate, cb_att, cb_sig);
    compute_kernel_lib::tilize<T, cb_rm, cb_att>(1);  // 32 row-major attention rows -> T tiles
    CircularBuffer(cb_gate).wait_front(T);
    CircularBuffer(cb_att).wait_front(T);

    {
        reconfig_data_format(cb_gate, cb_gate);
        pack_reconfig_data_format(cb_sig);
        sigmoid_tile_init<false>();
        for (uint32_t b = 0; b < T; b += group_tiles) {
            CircularBuffer(cb_sig).reserve_back(group_tiles);
            tile_regs_acquire();
            copy_init(cb_gate);
            for (uint32_t i = 0; i < group_tiles; ++i) {
                copy_tile(cb_gate, b + i, i);
                sigmoid_tile<VectorMode::RC, false, false>(i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < group_tiles; ++i) {
                pack_tile(i, cb_sig);
            }
            tile_regs_release();
            CircularBuffer(cb_sig).push_back(group_tiles);
        }
        CircularBuffer(cb_gate).pop_front(T);
    }

    {
        CircularBuffer(cb_sig).wait_front(T);
        pack_reconfig_data_format(cb_out);
        mul_binary_tile_init();
        for (uint32_t b = 0; b < T; b += 2) {
            CircularBuffer(cb_out).reserve_back(2);
            tile_regs_acquire();
            copy_init(cb_att);
            copy_tile(cb_att, b, 0);
            copy_tile(cb_att, b + 1, 2);
            copy_init(cb_sig);
            copy_tile(cb_sig, b, 1);
            mul_binary_tile<false>(0, 1, 0);
            copy_tile(cb_sig, b + 1, 3);
            mul_binary_tile<false>(2, 3, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(2, cb_out);
            tile_regs_release();
            CircularBuffer(cb_out).push_back(2);
        }
        CircularBuffer(cb_sig).pop_front(T);
        CircularBuffer(cb_att).pop_front(T);
    }
}
