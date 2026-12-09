// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The routed experts' GLU activation (routed_expert_glu.hpp) over fp32 (gate, up) tile pairs, run as the expert kernel
// runs it: the pair in fp32 dest, the SFPU on the pack thread, the result packed to bf16. compile args: num_tiles,
// reps (the activation runs reps times per tile into dest tile 2, for timing; the result is the same).
// Defines GLU_EXP_DEG / GLU_NEWTON (test only) pick the variant; without them, the header's default, as the expert
// kernel runs it.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#include "../../../../../ttnn/cpp/ttnn/operations/experimental/moe_block/per_core_routed_expert/device/kernels/routed_expert_glu.hpp"

void kernel_main() {
    constexpr uint32_t num_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t reps = get_compile_time_arg_val(1);
    constexpr uint32_t cb_gate = tt::CBIndex::c_0, cb_up = tt::CBIndex::c_1, cb_out = tt::CBIndex::c_16;
    CircularBuffer gate_cb(cb_gate), up_cb(cb_up), out_cb(cb_out);

    compute_kernel_hw_startup(cb_gate, cb_out);
    copy_init(cb_gate);
    PACK((ckernel::routed_expert_glu_init<true>()));
    for (uint32_t t = 0; t < num_tiles; ++t) {
        gate_cb.wait_front(1);
        up_cb.wait_front(1);
        out_cb.reserve_back(1);
        tile_regs_acquire();
        copy_tile(cb_gate, 0, 0);
        copy_tile(cb_up, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        for (uint32_t r = 0; r < reps; ++r) {
#if defined(GLU_EXP_DEG) && defined(GLU_NEWTON)
            PACK((ckernel::routed_expert_glu_tile<true, GLU_EXP_DEG, GLU_NEWTON>(0, 1, 2)));
#else
            PACK((ckernel::routed_expert_glu_tile<true>(0, 1, 2)));
#endif
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        pack_tile<true>(2, cb_out, 0);
        tile_regs_release();
        out_cb.push_back(1);
        gate_cb.pop_front(1);
        up_cb.pop_front(1);
    }
}
