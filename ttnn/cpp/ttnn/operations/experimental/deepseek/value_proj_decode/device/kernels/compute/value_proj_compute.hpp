// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/experimental/deepseek_compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

namespace value_proj_decode {

// DST holds 32-bit sums here whatever the kernel was built with (behind flash_mqa_decode it is 16-bit): in 16 bits the
// K = 64 products of o_proj come out ~3% too large.
constexpr bool kFp32 = true;

// out[M, N] = in0[M, K] @ in1[K, N], all of it at once in DST
template <
    uint32_t cb_in0,
    uint32_t cb_in1,
    uint32_t cb_out,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    MathFidelity fidelity = MATH_FIDELITY>
void small_matmul() {
    static_assert(M * N <= 4, "half of DST holds four 32-bit tiles");
    matmul_block_init(cb_in0, cb_in1, false, N, M, K);
    MATH((llk_math_matmul_init<fidelity, MM_THROTTLE>(cb_in0, cb_in1, false, N, M)));
    cb_wait_front(cb_in1, K * N);
    cb_wait_front(cb_in0, M * K);
    cb_reserve_back(cb_out, M * N);
    tile_regs_acquire();
    // matmul_block_k at `fidelity`
    UNPACK(({
        for (uint32_t k = 0; k < K; ++k) {
            llk_unpack_AB_matmul(cb_in0, cb_in1, k, k * N, N, M, K);
        }
    }));
    MATH((llk_math_matmul<fidelity, MM_THROTTLE>(0, N, M, K)));
    tile_regs_commit<kFp32>();
    tile_regs_wait();
    for (uint32_t i = 0; i < M * N; ++i) {
        pack_tile<false, kFp32>(i, cb_out);
    }
    tile_regs_release<kFp32>();
    cb_push_back(cb_out, M * N);
    cb_pop_front(cb_in0, M * K);
}

inline void run_compute() {
    constexpr uint32_t cb_a = get_named_compile_time_arg_val("cb_a");
    constexpr uint32_t cb_w_uv = get_named_compile_time_arg_val("cb_w_uv");
    constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
    constexpr uint32_t cb_v_all = get_named_compile_time_arg_val("cb_v_all");
    constexpr uint32_t cb_w_o = get_named_compile_time_arg_val("cb_w_o");
    constexpr uint32_t cb_o = get_named_compile_time_arg_val("cb_o");
    constexpr uint32_t k_uv = get_named_compile_time_arg_val("k_uv");
    constexpr uint32_t uv_n = get_named_compile_time_arg_val("uv_n");
    constexpr uint32_t k_o = get_named_compile_time_arg_val("k_o");
    constexpr uint32_t o_n = get_named_compile_time_arg_val("o_n");
#ifdef VALUE_PROJ_TOKEN_TILES
    constexpr uint32_t a_rows = get_named_compile_time_arg_val("tokens");  // [heads, 32] tiles, a row a token
#else
    constexpr uint32_t a_rows = 1;
#endif

#ifdef VALUE_PROJ_TOKEN_TILES
    if constexpr (!DST_ACCUM_MODE) {
        enable_fp32_dest_acc();
    }
#endif
    deepseek_compute_kernel_hw_startup<kFp32>(cb_w_uv, cb_a, cb_v);  // matmul: in1 in SrcA, in0 in SrcB
    small_matmul<cb_a, cb_w_uv, cb_v, a_rows, k_uv, uv_n>();
    reconfig_full_operand<SrcOrder::Reverse, kFp32>(cb_v_all, cb_w_o);
    pack_reconfig_data_format<true, kFp32>(cb_o);
    // HiFi2: a third less time than HiFi3; the error of the whole op goes from 0.3% to under 0.8%
    small_matmul<cb_v_all, cb_w_o, cb_o, 1, k_o, o_n, MathFidelity::HiFi2>();

#ifdef REDUCES
    // The chips' groups in ring order, two at a time added into DST: the same order, so the same sum, on every chip.
    constexpr uint32_t cb_parts = get_named_compile_time_arg_val("cb_parts");
    constexpr uint32_t cb_sum = get_named_compile_time_arg_val("cb_sum");
    constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
    static_assert(ring_size % 2 == 0, "the chips' groups are added in pairs");

    reconfig_full_operand<SrcOrder::Regular, kFp32>(cb_parts, cb_parts);
    pack_reconfig_data_format<true, kFp32>(cb_sum);
    add_init(cb_parts, cb_parts, true /* acc_to_dest */);
    cb_wait_front(cb_meta, 1);
    const uint32_t half = read_tile_value(cb_meta, 0, 0);
    cb_pop_front(cb_meta, 1);
    const uint32_t base = half * ring_size * group_tiles;
    cb_wait_front(cb_parts, base + ring_size * group_tiles);
    cb_reserve_back(cb_sum, group_tiles);
    for (uint32_t g = 0; g < group_tiles; ++g) {
        tile_regs_acquire();
        for (uint32_t c = 0; c < ring_size; c += 2) {
            add_tiles<kFp32>(cb_parts, cb_parts, base + c * group_tiles + g, base + (c + 1) * group_tiles + g, 0);
        }
        tile_regs_commit<kFp32>();
        tile_regs_wait();
        pack_tile<false, kFp32>(0, cb_sum);
        tile_regs_release<kFp32>();
    }
    cb_push_back(cb_sum, group_tiles);
    cb_pop_front(cb_parts, base + ring_size * group_tiles);
#endif
}

}  // namespace value_proj_decode
