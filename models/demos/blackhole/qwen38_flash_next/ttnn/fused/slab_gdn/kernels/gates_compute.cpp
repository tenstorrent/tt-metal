// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Gates, compute: beta = sigmoid(b); log decay = scale * softplus(a + bias), fp32.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_in = 0, cb_bias = 1, cb_scale = 2, cb_beta = 16, cb_decay = 17;
    constexpr uint32_t ONE = 0x3F800000u, THRESHOLD = 0x41A00000u;  // ttnn.softplus(beta=1, threshold=20)
    CircularBuffer in(cb_in), bias(cb_bias), scale(cb_scale);
    compute_kernel_hw_startup(cb_in, cb_in, cb_beta);
    bias.wait_front(1);
    scale.wait_front(1);
    const auto pack = [](uint32_t cb) {
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb).reserve_back(1);
        pack_tile(0, cb);
        tile_regs_release();
        CircularBuffer(cb).push_back(1);
    };
    for (uint32_t t = 0; t < count; ++t) {
        in.wait_front(2);
        reconfig_data_format_srca(cb_in);
        copy_init(cb_in);
        tile_regs_acquire();
        copy_tile(cb_in, 0, 0);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::RC, false>(0);
        pack(cb_beta);
        copy_init(cb_in);
        tile_regs_acquire();
        copy_tile(cb_in, 1, 0);
        reconfig_data_format_srca(cb_bias);
        copy_init(cb_bias);
        copy_tile(cb_bias, 0, 1);
        copy_init(cb_scale);
        copy_tile(cb_scale, 0, 2);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        softplus_tile_init();
        softplus_tile(0, ONE, ONE, THRESHOLD);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        pack(cb_decay);
        in.pop_front(2);
    }
}
