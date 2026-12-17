// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

// One matmul init on (Bfp8_b in0, Float16_b in1), which drops fidelity phases for those formats, then one 1x2
// matmul_block on the cbs runtime arg 0 names (test_matmul_phase_class_assert.cpp). The tiles' contents are not read
// back.
void kernel_main() {
    constexpr std::uint32_t in0_bfp8 = tt::CBIndex::c_0;
    constexpr std::uint32_t in1 = tt::CBIndex::c_1;
    constexpr std::uint32_t in0_f16 = tt::CBIndex::c_2;
    constexpr std::uint32_t in0_bfp8_other = tt::CBIndex::c_3;
    constexpr std::uint32_t out = tt::CBIndex::c_16;
    constexpr std::uint32_t ct_dim = 2;

    const std::uint32_t call = get_arg_val<std::uint32_t>(0);

    for (const std::uint32_t cb : {in0_bfp8, in1, in0_f16, in0_bfp8_other}) {
        CircularBuffer buffer(cb);
        buffer.reserve_back(ct_dim);
        buffer.push_back(ct_dim);
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_bfp8, in1, out);
    matmul_block_init(in0_bfp8, in1, 0, ct_dim, 1, 1);

    if (call == 3) {
        // Cbs of another format class without an init: the LLK assert of matmul_block trips on math. Only math runs the
        // call, so the unpacker never starts and the tripped core leaves no Tensix state for the next program.
        reconfig_data_format<SrcOrder::Reverse>(in0_f16, in1);
        MATH((matmul_block(in0_f16, in1, 0, 0, 0, false, ct_dim, 1, 1)));
        return;
    }

    tile_regs_acquire();
    if (call == 0) {  // the init's cbs
        matmul_block(in0_bfp8, in1, 0, 0, 0, false, ct_dim, 1, 1);
    } else if (call == 1) {  // other cbs of the init's format class
        matmul_block(in0_bfp8_other, in1, 0, 0, 0, false, ct_dim, 1, 1);
    } else {  // cbs of another format class after their own init
        reconfig_data_format<SrcOrder::Reverse>(in0_f16, in1);
        matmul_block_init(in0_f16, in1, 0, ct_dim, 1, 1);
        matmul_block(in0_f16, in1, 0, 0, 0, false, ct_dim, 1, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
}
