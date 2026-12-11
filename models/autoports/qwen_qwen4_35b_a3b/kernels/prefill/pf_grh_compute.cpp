// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR head (pf_grh.hpp): compute. fp32 DST (full sync), fp32 SFPU math (the RMSNorm of qsa_pf_pro).
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/compat/pin_compute.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_grh.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

using namespace pfgh;

constexpr uint32_t G = 4;                    // tiles per DST group (2 G <= 8 fp32 DST tiles)
constexpr uint32_t F_EPS = 0x358637BDu;      // 1e-6f
constexpr uint32_t F_INV2048 = 0x3A000000u;  // 1 / 2048

ALWI void load(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    const uint32_t nu = pfca::n(ARG_U0);
#if defined(PFGH_K)
    const uint32_t ck = pfca::u0(ARG_U0) % PFGH_K;  // this core's column chunk (one unit per core)
    // chunks of whole G-tile groups (= NT / K for K a power of 2; PFGH_CH allows any K <= NT / G)
    const uint32_t d0 = (ck * (NT / G) / PFGH_K) * G, d1 = ((ck + 1) * (NT / G) / PFGH_K) * G;
    const bool own = ck == 0;
#else
    constexpr uint32_t d0 = 0, d1 = NT;
    constexpr bool own = true;
#endif
#if defined(PFGH_CH)  // own chunk only: CB_R holds tiles d0 .. d1 - 1
    const uint32_t r0 = d0, nr = d1 - d0, i0 = d0, i1 = d1;
    const bool first = ck == 0, last = ck == PFGH_K - 1;
    constexpr bool wr_r = true;
    (void)own;
#else
    constexpr uint32_t r0 = 0, nr = NT, i0 = 0, i1 = NT;
    const bool wr_r = own;
#endif
    compute_kernel_hw_startup(CB_R, CB_N);
    for (uint32_t u = 0; u < nu; u++) {
#if defined(PFGH_INJ)
        // r_b = y * c_b + r_b (pf_inj_compute.cpp's op order) -> CB_R (kept for the passes) and CB_RO (writer)
        cb_wait_front(CB_C, 1);
        for (uint32_t d = i0; d < i1; d += G) {
            cb_wait_front(CB_Y, G);
            cb_wait_front(CB_RI, G);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_Y);
            copy_init(CB_Y);
            for (uint32_t j = 0; j < G; j++) {
                copy_tile(CB_Y, j, j);
            }
            copy_init(CB_C);
            copy_tile(CB_C, 0, G);
            mul_binary_tile_init();
            for (uint32_t j = 0; j < G; j++) {
                mul_binary_tile(j, G, j);
            }
            copy_init(CB_RI);
            for (uint32_t j = 0; j < G; j++) {
                copy_tile(CB_RI, j, G + j);
            }
            add_binary_tile_init();
            for (uint32_t j = 0; j < G; j++) {
                add_binary_tile(j, G + j, j);
            }
            tile_regs_commit();
            cb_pop_front(CB_Y, G);
            cb_pop_front(CB_RI, G);
            cb_reserve_back(CB_R, G);
            if (wr_r) {
                cb_reserve_back(CB_RO, G);
            }
            tile_regs_wait();
            pack_reconfig_data_format(CB_R);
            for (uint32_t j = 0; j < G; j++) {
                pack_tile(j, CB_R);
            }
            if (wr_r) {
                for (uint32_t j = 0; j < G; j++) {
                    pack_tile(j, CB_RO);
                }
            }
            tile_regs_release();
            cb_push_back(CB_R, G);
            if (wr_r) {
                cb_push_back(CB_RO, G);
            }
        }
        cb_pop_front(CB_C, 1);
#endif
        cb_wait_front(CB_R, nr);
        // 1 / rms per row -> CB_F (column 0..31 all equal per row after the row reduce)
#if defined(PFGH_CH)
        if (last) {
            cb_reserve_back(CB_F, 1);
        }
        tile_regs_acquire();
        if (first) {
            fill_tile_init();
            fill_tile(4, 0.0f);
        } else {  // the accumulator of the previous chunks (fp32 bits, unpacked to DST as fp32)
            cb_wait_front(CB_P, 1);
            reconfig_data_format_srca(CB_P);
            copy_init(CB_P);
            copy_tile(CB_P, 0, 4);
            cb_pop_front(CB_P, 1);
        }
#else
        cb_reserve_back(CB_F, 1);
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(4, 0.0f);
#endif
        reconfig_data_format_srca(CB_R);        // CB_R, CB_F, CB_W are all fp32: no reconfig below
        for (uint32_t d = i0; d < i1; d += G) {  // groups of G tiles: one init per op per group (same sum order)
            copy_init(CB_R);
            for (uint32_t j = 0; j < G; j++) {
                copy_tile(CB_R, d - r0 + j, j);
            }
            mul_binary_tile_init();
            for (uint32_t j = 0; j < G; j++) {
                mul_binary_tile(j, j, j, VectorMode::RC);
            }
            add_binary_tile_init();
            for (uint32_t j = 0; j < G; j++) {
                add_binary_tile(4, j, 4, VectorMode::RC);
            }
        }
#if defined(PFGH_CH)
        if (!last) {  // the accumulator to the next chunk's core; 1 / rms comes back from the last one (reader)
            tile_regs_commit();
            cb_reserve_back(CB_PO, 1);
            tile_regs_wait();
            pack_reconfig_data_format(CB_PO);
            pack_tile(4, CB_PO);
            tile_regs_release();
            cb_push_back(CB_PO, 1);
        } else
#endif
        {
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(4);
            binop_with_scalar_tile_init();
            mul_unary_tile(4, F_INV2048, VectorMode::RC);
            add_unary_tile(4, F_EPS, VectorMode::RC);
            rsqrt_tile_init();
            rsqrt_tile(4, VectorMode::RC);
            tile_regs_commit();
#if defined(PFGH_CH)
            cb_reserve_back(CB_FO, 1);
#endif
            tile_regs_wait();
            pack_reconfig_data_format(CB_F);
            pack_tile(4, CB_F);
#if defined(PFGH_CH)
            pack_tile(4, CB_FO);
#endif
            tile_regs_release();
            cb_push_back(CB_F, 1);
#if defined(PFGH_CH)
            cb_push_back(CB_FO, 1);
#endif
        }
        cb_wait_front(CB_F, 1);
        // n = r * (1 / rms) (column broadcast) * scale (row broadcast) -> fp32 CB_N and bf16 CB_N16, G tiles at a
        // time: data in DST 0..G-1, the factor in G, then the scale tiles in G..2G-1
        for (uint32_t d = d0; d < d1; d += G) {
            tile_regs_acquire();
            copy_init(CB_R);
            for (uint32_t j = 0; j < G; j++) {
                copy_tile(CB_R, d - r0 + j, j);
            }
            copy_init(CB_F);
            copy_tile(CB_F, 0, G);
            sfpu_mul_bcast_col_init();
            for (uint32_t j = 0; j < G; j++) {
                sfpu_mul_bcast_col(j, G, VectorMode::RC);
            }
            cb_wait_front(CB_W, G);
            copy_init(CB_W);
            for (uint32_t j = 0; j < G; j++) {
                copy_tile(CB_W, j, G + j);
            }
            sfpu_mul_bcast_row_init();
            for (uint32_t j = 0; j < G; j++) {
                sfpu_mul_bcast_row(j, G + j);
            }
            tile_regs_commit();
            cb_pop_front(CB_W, G);
            cb_reserve_back(CB_N, G);
            cb_reserve_back(CB_N16, G);
            tile_regs_wait();
            pack_reconfig_data_format(CB_N);
            for (uint32_t j = 0; j < G; j++) {
                pack_tile(j, CB_N);
            }
            pack_reconfig_data_format(CB_N16);
            for (uint32_t j = 0; j < G; j++) {
                pack_tile(j, CB_N16);
            }
            tile_regs_release();
            cb_push_back(CB_N, G);
            cb_push_back(CB_N16, G);
        }
        cb_pop_front(CB_F, 1);
        cb_pop_front(CB_R, nr);
    }
}
