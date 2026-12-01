// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute for gdn_conv_decode, one tile column of [1, B, C] per work unit. The conv reads the shifted window, which
// is taps 1 .. K-1 of the old window and then x (cb_in tiles 1 .. K):
//
//   out = silu( sum_j  w_j * in[j + 1] )        j = 0 .. K-1
//
// w_j is a [1, 1, C] weight: its row 0 is broadcast over the users' rows. Accumulated and activated in fp32 DST
// on the SFPU, packed to bf16.
//
// Runtime args: 0  num_units
// Compile-time args: 0  K

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = tt::CBIndex::c_0;    // window taps 0 .. K-1, then x
constexpr uint32_t cb_w = tt::CBIndex::c_1;     // weight taps 0 .. K-1
constexpr uint32_t cb_out = tt::CBIndex::c_16;  // silu(conv)

inline void copy_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
}

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    const uint32_t num_units = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_in, cb_w, cb_out);

    for (uint32_t u = 0; u < num_units; u++) {
        CircularBuffer(cb_in).wait_front(K + 1);
        CircularBuffer(cb_w).wait_front(K);
        CircularBuffer(cb_out).reserve_back(1);

        tile_regs_acquire();
        for (uint32_t j = 0; j < K; j++) {
            // dst0 accumulates; the term goes to dst0 (j = 0) or dst1, its weight row to dst2
            const uint32_t term = j == 0 ? 0 : 1;
            copy_init(cb_in);
            copy_tile(cb_in, j + 1, term);
            reconfig_data_format_srca(cb_w);
            unary_bcast_init<BroadcastType::ROW>(cb_w, cb_out);
            unary_bcast<BroadcastType::ROW>(cb_w, j, 2);
            unary_bcast_uninit<BroadcastType::ROW>(cb_w);
            mul_binary_tile_init();
            mul_binary_tile(term, 2, term);
            if (j > 0) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        silu_tile_init();
        silu_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        CircularBuffer(cb_out).push_back(1);
        CircularBuffer(cb_in).pop_front(K + 1);
        CircularBuffer(cb_w).pop_front(K);
    }
}
