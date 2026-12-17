// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC statistics (mhc_stats.py), one K chunk of one row tile per unit, partial sums packed fp32:
//   tile 0: lanes[t, c] = sum_k x[t, 32k + c]^2 over the chunk (exact squares, fp32 SFPU multiply then addcmul, as
//           compute_sumsq.cpp; the 32 lanes are folded by the finish kernel)
//   tiles 1..WT: sum_k x_k @ phi_k over the chunk (FPU matmul, HiFi4, fp32 dest: ttnn.matmul's arithmetic on the
//           same operands, another K blocking)
// x is bf16 (SrcA for the copies, SrcB for the matmul); phi fp32 (SrcA for the matmul): SrcA's format is switched
// between the two phases.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "work_split.hpp"

namespace {

constexpr uint32_t CB_S = get_compile_time_arg_val(0);
constexpr uint32_t CB_PHI = get_compile_time_arg_val(1);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(2);
constexpr uint32_t KC = get_compile_time_arg_val(3);
constexpr uint32_t WT = get_compile_time_arg_val(4);
// RT: the row tiles, length word 1 (compile-time arg 5 unused)
constexpr uint32_t J = get_compile_time_arg_val(6);
constexpr uint32_t ONE = 0x3F800000u;
constexpr uint32_t D_ACC = 0, D_X = 1;

}  // namespace

void kernel_main() {
    const uint32_t RT = row_tiles();
    compute_kernel_hw_startup(CB_S, CB_S, CB_OUT);
    const uint32_t core_i = core_index();
    const uint32_t j = core_i - (core_i / J) * J;

    CircularBuffer cbs(CB_S), cbphi(CB_PHI), cbo(CB_OUT);
    cbphi.wait_front(KC * WT);
    for (uint32_t r = j; r < RT; r += J) {
        cbs.wait_front(KC);
        cbo.reserve_back(1 + WT);
        // sum of squares, per lane
        tile_regs_acquire();
        for (uint32_t k = 0; k < KC; ++k) {
            copy_init(CB_S);
            copy_tile(CB_S, k, D_X);
            if (k == 0) {
                mul_binary_tile_init();
                mul_binary_tile(D_X, D_X, D_ACC);
            } else {
                addcmul_tile_init();
                addcmul_tile<DataFormat::Float32>(D_ACC, D_X, D_X, D_ACC, ONE);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(D_ACC, CB_OUT, 0);
        tile_regs_release();
        // projection
        reconfig_data_format_srca(CB_S, CB_PHI);
        tile_regs_acquire();
        matmul_init(CB_S, CB_PHI);
        for (uint32_t k = 0; k < KC; ++k) {
            for (uint32_t w = 0; w < WT; ++w) {
                matmul_tiles(CB_S, CB_PHI, k, k * WT + w, w);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t w = 0; w < WT; ++w) {
            pack_tile<true>(w, CB_OUT, 1 + w);
        }
        tile_regs_release();
        reconfig_data_format_srca(CB_PHI, CB_S);
        cbo.push_back(1 + WT);
        cbs.pop_front(KC);
    }
    cbphi.pop_front(KC * WT);
}
