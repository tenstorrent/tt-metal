// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// F-QSA (a), NEW file (post_attention_split_compute.cpp stays the default): compute of the K-split post_attention, T =
// 2 output tiles per core. The reader pushes, per attention row tile r (RT of them), (T + 1) row-major pages = 32 rows
// x (T + 1) * 32 columns [N (T tiles) | D (one tile, all columns equal)].
//   1. tilize each row tile (T + 1 tiles), cb 1 holds RT * (T + 1) tiles;
//   2. sums: for j in 0..T: S_j = sum_r G_r @ A_{r, j} (matmul accumulate in DST, fp32; G_r are 0/1: each lane's k
//   split rows land on the lane's OUTPUT tile row,
//      every other row is 0) -> cb 6 (bf16): T numerator tiles then the denominator tile;
//   3. rec = 1 / (D_sum + dead) (dead = 1 on rows that are not live lanes: keeps 0 * rec finite; every column of D_sum
//   is the denominator, so no broadcast) -> cb 7;
//   4. sigmoid(gate) (as post_attention_split) -> cb 2; out_j = N_j * sigmoid(gate_j) * rec -> cb 16.
// CB protocol: cb 0 gate (T), cb 3 row blocks, cb 4 G (RT), cb 5 dead (1) are the reader's; cb 6, 7, 1, 2 are local to
// this core (produced and consumed here); the writer (qsa_gr_read writer, batch T) waits for T output tiles in cb 16.
// Compile-time args: 0 T (must be 2), 1 RT (1 or 2).

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "../../kernels/source_reciprocal.h"

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), RT = get_compile_time_arg_val(1);
    static_assert(T == 2, "the K-split post_attention runs on 32 cores of 2 tiles");
    static_assert(RT == 1 || RT == 2, "at most 64 virtual rows");
    constexpr uint32_t cb_gate = 0, cb_att = 1, cb_sig = 2, cb_rm = 3, cb_g = 4, cb_dead = 5, cb_sum = 6, cb_rec = 7,
                       cb_out = 16;
    compute_kernel_hw_startup(cb_gate, cb_att, cb_sig);

    for (uint32_t r = 0; r < RT; ++r) {
        compute_kernel_lib::tilize<T + 1, cb_rm, cb_att>(1);  // rows of row tile r -> T + 1 tiles
    }
    CircularBuffer(cb_g).wait_front(RT);
    CircularBuffer(cb_att).wait_front(RT * (T + 1));

    // 2. sums
    for (uint32_t j = 0; j < T + 1; ++j) {
        pack_reconfig_data_format(cb_sum);
        reconfig_data_format<SrcOrder::Reverse>(cb_g, cb_att);
        matmul_init(cb_g, cb_att);
        tile_regs_acquire();
        for (uint32_t r = 0; r < RT; ++r) {
            matmul_tiles(cb_g, cb_att, r, r * (T + 1) + j, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb_sum).reserve_back(1);
        pack_tile(0, cb_sum);
        CircularBuffer(cb_sum).push_back(1);
        tile_regs_release();
    }
    CircularBuffer(cb_att).pop_front(RT * (T + 1));
    CircularBuffer(cb_g).pop_front(RT);

    // 3. rec = 1 / (D_sum + dead)
    CircularBuffer(cb_sum).wait_front(T + 1);
    CircularBuffer(cb_dead).wait_front(1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_sum);
    copy_init(cb_sum);
    copy_tile(cb_sum, T, 0);
    reconfig_data_format_srca(cb_dead);
    copy_init(cb_dead);
    copy_tile(cb_dead, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    qwen38_recip_tile_init();
    qwen38_recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_rec);
    CircularBuffer(cb_rec).reserve_back(1);
    pack_tile(0, cb_rec);
    CircularBuffer(cb_rec).push_back(1);
    tile_regs_release();
    CircularBuffer(cb_dead).pop_front(1);

    // 4a. sigmoid(gate) -> cb 2 (T = 2 tiles, one DST group)
    CircularBuffer(cb_gate).wait_front(T);
    reconfig_data_format(cb_gate, cb_gate);
    pack_reconfig_data_format(cb_sig);
    sigmoid_tile_init<false>();
    CircularBuffer(cb_sig).reserve_back(T);
    tile_regs_acquire();
    copy_init(cb_gate);
    for (uint32_t i = 0; i < T; ++i) {
        copy_tile(cb_gate, i, i);
        sigmoid_tile<VectorMode::RC, false, false>(i);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < T; ++i) {
        pack_tile(i, cb_sig);
    }
    tile_regs_release();
    CircularBuffer(cb_sig).push_back(T);
    CircularBuffer(cb_gate).pop_front(T);

    // 4b. out_j = N_j * sigmoid(gate_j) * rec
    CircularBuffer(cb_sig).wait_front(T);
    CircularBuffer(cb_rec).wait_front(1);
    for (uint32_t j = 0; j < T; ++j) {
        CircularBuffer(cb_out).reserve_back(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_sum);
        copy_init(cb_sum);
        copy_tile(cb_sum, j, 0);
        reconfig_data_format_srca(cb_sig);
        copy_init(cb_sig);
        copy_tile(cb_sig, j, 1);
        mul_binary_tile_init();
        mul_binary_tile<false>(0, 1, 0);
        reconfig_data_format_srca(cb_rec);
        copy_init(cb_rec);
        copy_tile(cb_rec, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile<false>(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();
        CircularBuffer(cb_out).push_back(1);
    }
    CircularBuffer(cb_sig).pop_front(T);
    CircularBuffer(cb_rec).pop_front(1);
    CircularBuffer(cb_sum).pop_front(T + 1);
}
