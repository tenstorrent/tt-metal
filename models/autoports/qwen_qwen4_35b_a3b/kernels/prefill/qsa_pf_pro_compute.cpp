// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill prologue: compute. See qsa_pf_pro.hpp. RMSNorm / RoPE as the decode prologue (qsa_compute.hpp).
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
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/qsa_pf_pro.hpp"

using namespace qpro;

constexpr uint32_t F_EPS = 0x358637BDu;     // 1e-6f
constexpr uint32_t F_INV256 = 0x3B800000u;  // 1 / 256
constexpr uint32_t F_INV128 = 0x3C000000u;  // 1 / 128

ALWI void load(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}
ALWI void sfmul(uint32_t a, uint32_t b, uint32_t o) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, o, VectorMode::RC);
}
ALWI void sfadd(uint32_t a, uint32_t b, uint32_t o) {
    add_binary_tile_init();
    add_binary_tile(a, b, o, VectorMode::RC);
}
ALWI void sfsub(uint32_t a, uint32_t b, uint32_t o) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, o, VectorMode::RC);
}

void kernel_main() {
    Args a;
    QPRO_ARGS(a)
    compute_kernel_hw_startup(CB_X, CB_W, CB_T);
#if defined(QPRO_ITEMS)  // (tile-row, unit) items, see qsa_pf_pro_dm.cpp
    const uint32_t ni = a.ntr * NUNIT;
#else
    const uint32_t ni = a.ntr;
#endif
    if (a.me < ni) {
        cb_wait_front(CB_W, 20);
    }
    for (uint32_t i = a.me; i < ni; i += a.NC) {
#if defined(QPRO_ITEMS)
        const uint32_t u0 = i % NUNIT, u1 = u0 + 1;
#else
        const uint32_t u0 = 0, u1 = NUNIT;
#endif
        cb_wait_front(CB_R, 2);
        for (uint32_t u = u0; u < u1; u++) {
            const uint32_t nt = unit_nt(u), w0 = unit_w(u);
            const uint32_t out = unit_bf16(u) ? CB_O16 : CB_O32;
            cb_wait_front(CB_X, nt);
            cb_reserve_back(out, nt);
            if (w0 == NO_W) {  // v: fp32 -> bf16
                for (uint32_t d = 0; d < nt; d++) {
                    tile_regs_acquire();
                    load(CB_X, d, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(out);
                    pack_tile(0, out);
                    tile_regs_release();
                }
            } else {
                // 1 / rms per row -> CB_T2
                cb_reserve_back(CB_T2, 1);
                tile_regs_acquire();
                fill_tile_init();
                fill_tile(1, 0.0f);
                for (uint32_t d = 0; d < nt; ++d) {
                    load(CB_X, d, 0);
                    sfmul(0, 0, 0);
                    sfadd(1, 0, 1);
                }
                sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
                sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(1);
                binop_with_scalar_tile_init();
                mul_unary_tile(1, nt == 8 ? F_INV256 : F_INV128, VectorMode::RC);
                add_unary_tile(1, F_EPS, VectorMode::RC);
                rsqrt_tile_init();
                rsqrt_tile(1, VectorMode::RC);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_T2);
                pack_tile(1, CB_T2);
                tile_regs_release();
                cb_push_back(CB_T2, 1);
                cb_wait_front(CB_T2, 1);
                if (a.rk_addr != 0 && u == 4) {  // debug: the k unit's 1 / rms tile -> CB_RK
                    cb_reserve_back(CB_RK, 1);
                    tile_regs_acquire();
                    load(CB_T2, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_RK);
                    pack_tile(0, CB_RK);
                    tile_regs_release();
                    cb_push_back(CB_RK, 1);
                }
                // normalized tiles -> CB_T (fp32)
                cb_reserve_back(CB_T, nt);
                for (uint32_t d = 0; d < nt; ++d) {
                    tile_regs_acquire();
                    load(CB_X, d, 0);
                    load(CB_T2, 0, 1);
                    sfpu_mul_bcast_col_init();
                    sfpu_mul_bcast_col(0, 1, VectorMode::RC);
                    load(CB_W, w0 + d, 2);
                    sfmul(0, 2, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(CB_T);
                    pack_tile(0, CB_T);
                    tile_regs_release();
                }
                cb_push_back(CB_T, nt);
                cb_pop_front(CB_T2, 1);
                cb_wait_front(CB_T, nt);
                // RoPE on tiles 0, 1 (dims 0..63): x0 c - x1 s | x1 c + x0 s
                for (uint32_t d = 0; d < nt; ++d) {
                    tile_regs_acquire();
                    load(CB_T, d, 0);
                    if (d < 2) {
                        load(CB_R, 0, 1);
                        sfmul(0, 1, 0);
                        load(CB_T, 1 - d, 2);
                        load(CB_R, 1, 3);
                        sfmul(2, 3, 2);
                        if (d == 0) {
                            sfsub(0, 2, 0);
                        } else {
                            sfadd(0, 2, 0);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(out);
                    pack_tile(0, out);
                    tile_regs_release();
                }
                cb_pop_front(CB_T, nt);
            }
            cb_push_back(out, nt);
            cb_pop_front(CB_X, nt);
        }
        cb_pop_front(CB_R, 2);
    }
}
