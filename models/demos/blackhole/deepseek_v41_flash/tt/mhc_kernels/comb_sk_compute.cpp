// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Deferred mHC comb Sinkhorn (tt/comb_defer.py), compute: the Sinkhorn section of mhc_post2_compute.cpp, unchanged
// (same unpack / SFPU / pack sequence and compute config: bit-identical comb).

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "mhc_sinkhorn_sfpu.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t iters = get_compile_time_arg_val(0);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(1);
    constexpr uint32_t CB_SKIN = get_compile_time_arg_val(2);
    constexpr uint32_t CB_COMB = get_compile_time_arg_val(3);
    compute_kernel_hw_startup(CB_SKIN, CB_SKIN, CB_COMB);

    DeviceZoneScopedN("CS_C");
    CircularBuffer cb_skin(CB_SKIN), cb_comb(CB_COMB);
    cb_skin.wait_front(1);
    reconfig_data_format_srca(CB_SKIN);
    copy_init(CB_SKIN);
    tile_regs_acquire();
    copy_tile(CB_SKIN, 0, 0);
    unary_min_tile_init();
    unary_min_tile(0, 0x42a00000u);  // min(x, 80.0f)
    exp_tile_init();
    exp_tile(0, VectorMode::R);
    recip_tile_init();
    MATH(
        (_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::mhc_sinkhorn_sfpu, 0, VectorMode::None, iters, eps_bits)));
    tile_regs_commit();
    tile_regs_wait();
    cb_comb.reserve_back(1);
    pack_tile(0, CB_COMB);
    cb_comb.push_back(1);
    tile_regs_release();
    cb_skin.pop_front(1);
}
