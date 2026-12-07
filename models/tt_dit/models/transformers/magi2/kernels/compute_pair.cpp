// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// layer_kernels._pair_op: the SFPU calls of the ttnn chains they replace (binary_ng fp32 SFPU multiply with its input
// activations as unary_op_utils emits them, then the bf16 output typecast), operands copied to dest exactly (bf16
// widened, fp32 unpacked to dest):
//   EW_OP 1 (swiglu7_halves, A = gate tile, B = up tile, both bf16):
//       s   = min(g, 7) * sigmoid(min(g, 7) * 1.702)                  (multiply #1, fp32 result kept in dest)
//       out = bf16(s * (min(max(u, -7), 7) + 1))                      (multiply #2, dtype bf16)
//   EW_OP 2 (attention gate, A = out bf16, B = gate fp32):
//       out = bf16(out * sigmoid(gate))
// Dest (fp32, half sync: 4 tiles): 0, 1, 2.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t CB_A = get_compile_time_arg_val(0);
constexpr uint32_t CB_B = get_compile_time_arg_val(1);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(2);
constexpr uint32_t TC_FP32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t TC_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_A, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t num_pos = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);
    CircularBuffer cba(CB_A), cbb(CB_B), cbo(CB_OUT);
    for (uint32_t p = 0; p < num_pos; ++p) {
        cba.wait_front(1);
        cbb.wait_front(1);
        tile_regs_acquire();
#if EW_OP == 1
        reconfig_data_format_srca(CB_A);
        copy_init(CB_A);
        copy_tile(CB_A, 0, 0);
        copy_tile(CB_A, 0, 1);
        reconfig_data_format_srca(CB_B);
        copy_init(CB_B);
        copy_tile(CB_B, 0, 2);
        // multiply #1: LHS activations [min 7], RHS [min 7, * 1.702, sigmoid]
        unary_min_tile_init();
        unary_min_tile(0, B7);
        unary_min_tile(1, B7);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, B1702);
        sigmoid_tile_init();
        sigmoid_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        // multiply #2: RHS activations [max -7, min 7, + 1]
        unary_max_tile_init();
        unary_max_tile(2, BM7);
        unary_min_tile_init();
        unary_min_tile(2, B7);
        binop_with_scalar_tile_init();
        add_unary_tile(2, B1);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
#else
        reconfig_data_format_srca(CB_A);
        copy_init(CB_A);
        copy_tile(CB_A, 0, 0);
        reconfig_data_format_srca(CB_B);
        copy_init(CB_B);
        copy_tile(CB_B, 0, 1);
        sigmoid_tile_init();
        sigmoid_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
#endif
        typecast_tile_init<TC_FP32, TC_BF16>();
        typecast_tile<TC_FP32, TC_BF16>(0);
        tile_regs_commit();
        cba.pop_front(1);
        cbb.pop_front(1);
        tile_regs_wait();
        cbo.reserve_back(1);
        pack_tile(0, CB_OUT);
        cbo.push_back(1);
        tile_regs_release();
    }
}
