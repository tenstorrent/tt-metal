// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 RoPE apply (eltwise_kernel.rope_apply), PartialRope.apply's ttnn ops in one pass:
//     out = round(x * cos + rot * sin)
// all fp32 tiles unpacked to dest exactly; SFPU multiplies and add (as ttnn.multiply / ttnn.add on fp32), then the
// fp32 -> bf16 typecast in dest (ttnn.add(..., dtype=bfloat16)'s post-op typecast). CB_IN per position: x, cos, rot,
// sin. Dest slots (fp32, half sync): 0 = x * cos, 1 = rot * sin, 2 = operand.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t CB_IN = get_compile_time_arg_val(0);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);

FORCE_INLINE void rope_tile() {
    copy_init(CB_IN);
    copy_tile(CB_IN, 0, 0);
    copy_tile(CB_IN, 1, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    copy_init(CB_IN);
    copy_tile(CB_IN, 2, 1);
    copy_tile(CB_IN, 3, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
    typecast_tile_init<f32, bf16>();
    typecast_tile<f32, bf16>(0);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_IN, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t num_pos = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);
    CircularBuffer cbi(CB_IN), cbo(CB_OUT);
    for (uint32_t p = 0; p < num_pos; ++p) {
        cbi.wait_front(4);
        tile_regs_acquire();
        rope_tile();
        tile_regs_commit();
        cbi.pop_front(4);
        tile_regs_wait();
        cbo.reserve_back(1);
        pack_tile(0, CB_OUT);
        cbo.push_back(1);
        tile_regs_release();
    }
}
