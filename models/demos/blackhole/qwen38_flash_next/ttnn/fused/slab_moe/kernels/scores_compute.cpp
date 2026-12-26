// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab routing scores, compute: softmax of a row's top_k logits (sorted, so column 0 is the maximum). It equals the
// softmax over every expert renormalized over the top_k: the full denominator cancels.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_values = 0, cb_ones = 1, cb_exp = 2, cb_recip = 3, cb_scores = 16;
    CircularBuffer values(cb_values), ones(cb_ones), exps(cb_exp), recip(cb_recip), scores(cb_scores);
    compute_kernel_hw_startup(cb_values, cb_values, cb_exp);
    ones.wait_front(1);
    const auto pack = [](uint32_t cb) {
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb).reserve_back(1);
        pack_tile(0, cb);
        tile_regs_release();
        CircularBuffer(cb).push_back(1);
    };
    for (uint32_t t = 0; t < count; ++t) {
        values.wait_front(1);
        reconfig_data_format(cb_values, cb_values);
        pack_reconfig_data_format(cb_exp);
        sub_bcast_cols_init(cb_values, cb_values);
        tile_regs_acquire();
        sub_tiles_bcast_cols(cb_values, cb_values, 0, 0, 0);
        exp_tile_init<false>();
        exp_tile<false>(0);
        pack(cb_exp);
        exps.wait_front(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_exp, cb_ones);
        matmul_init(cb_exp, cb_ones);
        tile_regs_acquire();
        matmul_tiles(cb_exp, cb_ones, 0, 0, 0);
        recip_tile_init();
        recip_tile(0, VectorMode::C);
        pack(cb_recip);
        recip.wait_front(1);
        reconfig_data_format(cb_exp, cb_recip);
        pack_reconfig_data_format(cb_scores);
        mul_bcast_cols_init(cb_exp, cb_recip);
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_exp, cb_recip, 0, 0, 0);
        pack(cb_scores);
        exps.pop_front(1);
        recip.pop_front(1);
        values.pop_front(1);
    }
}
