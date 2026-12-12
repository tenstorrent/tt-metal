// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 identity kernel for the LLK 2.0 base's end-to-end tests (pattern "eltwise", 1 input):
// unpack -> datacopy -> pack, out = in0. Its 2.0 twin is identity_copy_llk2.cpp.
// Defines: PACK_RELU_ZERO (packer relu, zero mode); PACK_L1_ACC (every block packed twice, the second pass
// accumulating in L1: out = in0 + in0); NEGATIVE_CONTROL (packs tile 0 of the block everywhere).
// Runtime args: [num_blocks, block]; CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
#ifdef PACK_RELU_ZERO
    pack_relu_config(ReluConfig::zero());
#endif

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            copy_tile(cb_in, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < block; ++i) {
#ifdef NEGATIVE_CONTROL
            pack_tile<true>(0, cb_out, i);
#else
            pack_tile<true>(i, cb_out, i);
#endif
        }
#ifdef PACK_L1_ACC
        pack_reconfig_l1_acc(1);
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile<true>(i, cb_out, i);
        }
        pack_reconfig_l1_acc(0);
#endif
        tile_regs_release();
        out.push_back(block);
        in0.pop_front(block);
    }
}
