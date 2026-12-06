// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert gate|up matmul + SwiGLU (TRISC), B2-EXPERTS P2a.
// For each active expert j and each (gate, up) column pair this core owns:
//   g = x . Wg[:, col], u = x . Wu[:, col]   (32-row tile, K = kt tiles, fp32 DEST accumulation)
//   act = score_j[t] * silu(g) * u           (silu * u on the SFPU in DEST, the per-row score by a column broadcast)
// The expert count A comes from the reader through cb_meta.
//
// defines: STREAM_ONLY (weights are popped, no math: the CB traffic and the pipeline only).

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifdef USE_CUSTOM_MM
#include "api/compute/experimental/custom_mm.h"
#endif
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

// custom_mm audit 1 (E1): the stock bcast epilogue below re-inits the STOCK matmul after every pair (:113), so the next
// pair runs custom_mm_block on a stock-programmed unpack/math pipeline (hang from the second pair) and a tiny cb_pre
// breaks the stock bcast (LLK assert).  Only NO_EPI,USE_CUSTOM_MM is consistent; the real epilogue is
// xg_cmm_compute.cpp (pass 2).
#if defined(USE_CUSTOM_MM) && !defined(NO_EPI)
#error \
    "USE_CUSTOM_MM needs NO_EPI in xg_compute.cpp (stock bcast epilogue is not custom_mm safe): use xg_cmm_compute.cpp"
#endif

// NOTE: matmul_block_k<true> (row_mop) HUNG the device in the compute-only experiment (chip needed a board reset): the
// template flag was removed; do not re-add it without the matching matmul_block_init<row_mop>.
void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t cb_score = get_compile_time_arg_val(3);
    constexpr uint32_t cb_pre = get_compile_time_arg_val(4);
    constexpr uint32_t cb_act = get_compile_time_arg_val(5);
    constexpr uint32_t kt = get_compile_time_arg_val(6);
    constexpr uint32_t pairs = get_compile_time_arg_val(7);

#ifdef USE_CUSTOM_MM
    constexpr auto kLayout = CustomMmDestLayout::DefaultSplitAcc;
    custom_mm_block_init<false, kLayout>(cb_x, cb_w, cb_act);
#else
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_pre);
    matmul_block_init(cb_x, cb_w, /*transpose=*/false, /*ct_dim=*/1, /*rt_dim=*/1, /*kt_dim=*/kt);
#endif

    cb_wait_front(cb_meta, 1);
    const uint32_t num_sel = read_tile_value(cb_meta, 0, 0);
    cb_wait_front(cb_x, kt);

    for (uint32_t j = 0; j < num_sel; ++j) {
        for (uint32_t p = 0; p < pairs; ++p) {
            tile_regs_acquire();
            cb_wait_front(cb_w, kt);
#if defined(USE_CUSTOM_MM)
            custom_mm_block<kLayout>(cb_x, cb_w, 0, 0, 0, kt);
#elif !defined(STREAM_ONLY) && !defined(NO_MM)
            matmul_block_k(cb_x, cb_w, 0, 0, /*idst=*/0, false, 1, 1, kt, kt, 1);
#endif
            cb_pop_front(cb_w, kt);
            cb_wait_front(cb_w, kt);
#if defined(USE_CUSTOM_MM)
            custom_mm_block<kLayout>(cb_x, cb_w, 0, 0, 1, kt);
#elif !defined(STREAM_ONLY) && !defined(NO_MM)
            matmul_block_k(cb_x, cb_w, 0, 0, /*idst=*/1, false, 1, 1, kt, kt, 1);
#endif
            cb_pop_front(cb_w, kt);
#if !defined(STREAM_ONLY) && !defined(NO_EPI)
            silu_tile_init();
            silu_tile(0);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
#endif
            tile_regs_commit();
#ifdef NO_EPI
            cb_reserve_back(cb_act, 1);
            tile_regs_wait();
            pack_tile(0, cb_act);
            tile_regs_release();
            cb_push_back(cb_act, 1);
            if (p + 1 == pairs) {
                cb_wait_front(cb_score, 1);
                cb_pop_front(cb_score, 1);
            }
#ifdef USE_CUSTOM_MM
            custom_mm_block_init_short<false, kLayout>(cb_x, cb_w, cb_act);
#endif
#else
            cb_reserve_back(cb_pre, 1);
            tile_regs_wait();
            pack_tile(0, cb_pre);
            tile_regs_release();
            cb_push_back(cb_pre, 1);

            // act = pre * score (column broadcast: the per-row routing weight)
            cb_wait_front(cb_pre, 1);
            cb_wait_front(cb_score, 1);
            reconfig_data_format_srca(cb_w, cb_pre);
            mul_bcast_cols_init(cb_pre, cb_score);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_pre, cb_score, 0, 0, 0);
            tile_regs_commit();
            cb_pop_front(cb_pre, 1);
            if (p + 1 == pairs) {
                cb_pop_front(cb_score, 1);
            }
            cb_reserve_back(cb_act, 1);
            tile_regs_wait();
            pack_tile(0, cb_act);
            tile_regs_release();
            cb_push_back(cb_act, 1);

            reconfig_data_format_srca(cb_pre, cb_w);
            matmul_block_init(cb_x, cb_w, /*transpose=*/false, /*ct_dim=*/1, /*rt_dim=*/1, /*kt_dim=*/kt);
#endif
        }
    }
    cb_pop_front(cb_x, kt);
#ifdef USE_CUSTOM_MM
    custom_mm_block_uninit<kLayout>(cb_act);
#endif
}
