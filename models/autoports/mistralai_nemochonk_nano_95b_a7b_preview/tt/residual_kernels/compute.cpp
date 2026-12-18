// SPDX-License-Identifier: Apache-2.0
// Fused wide residual (resid_common.h): compute. Common args: R, NG, Coef (ret[3], wr[3], c[2][3], 1/D, eps as
// fp32 bits). Per-core args: k, m.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "resid_common.h"
#ifdef TRISC_MATH
#include "resid_sfpu.h"
#endif

using namespace rk;

// copies from an fp32 unpack-to-dest CB / the srcA path: the compute inits do not switch unpacker formats by
// themselves here, so every switch reconfigures srcA explicitly
FORCE_INLINE void cp_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}

void kernel_main() {
    const uint32_t R = get_common_arg_val<uint32_t>(0);
    const uint32_t NG = get_common_arg_val<uint32_t>(1);
    Coef kc;
    {
        uint32_t* w = reinterpret_cast<uint32_t*>(&kc);
        for (uint32_t i = 0; i < sizeof(Coef) / 4; ++i) {
            w[i] = get_common_arg_val<uint32_t>(2 + i);
        }
    }
    const uint32_t m = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(CB_X, CB_X, CB_X);  // pack formats: pack_reconfig before every pack group
    if constexpr (NR > 0) {
        cb_wait_front(CB_G, NR * NCOL);
        cb_wait_front(CB_J, 1);
    }
    for (uint32_t r = m; r < R; r += NG) {
        // ---------------- pass 1
        if constexpr (NR > 0) {
            cb_reserve_back(CB_A, NR * NCOL);
            cb_reserve_back(CB_SQ, NR * NCOL);
        }
        for (uint32_t ch = 0; ch < NCH; ++ch) {
            cb_wait_front(CB_X, 3 * B);
            if constexpr (WR) {
                cb_wait_front(CB_U, B);
                cb_reserve_back(CB_XO, 3 * B);
            }
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t c = ch * B + b;
                tile_regs_acquire();
                cp_init(CB_X);
                for (uint32_t s = 0; s < 3; ++s) {
                    copy_tile(CB_X, 3 * b + s, s);
                }
                if constexpr (WR) {
                    cp_init(CB_U);
                    copy_tile(CB_U, b, 3);
                }
                MATH(({
                    rks::init();
                    rks::pass1<WR, NR>(kc);
                }));
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (WR) {
                    pack_reconfig_data_format(CB_XO);
                    for (uint32_t s = 0; s < 3; ++s) {
                        pack_tile<true>(s, CB_XO, 3 * b + s);
                    }
                }
                for (uint32_t q = 0; q < NR; ++q) {
                    pack_reconfig_data_format(CB_A);
                    pack_tile<true>(4 + q, CB_A, q * NCOL + c);
                    pack_reconfig_data_format(CB_SQ);
                    pack_tile<true>(6 + q, CB_SQ, q * NCOL + c);
                }
                tile_regs_release();
            }
            cb_pop_front(CB_X, 3 * B);
            if constexpr (WR) {
                cb_pop_front(CB_U, B);
                cb_push_back(CB_XO, 3 * B);
            }
        }
        if constexpr (NR > 0) {
            cb_push_back(CB_A, NR * NCOL);
            cb_push_back(CB_SQ, NR * NCOL);
            // ---------------- stats: this core's row sums of squares -> the group (writer), then rsqrt
            cb_wait_front(CB_SQ, NR * NCOL);
            cb_reserve_back(CB_PART, NR);
            for (uint32_t q = 0; q < NR; ++q) {
                reconfig_data_format(CB_J, CB_SQ);  // srcA <- in1 (J), srcB <- in0 (sq)
                matmul_init(CB_SQ, CB_J);
                tile_regs_acquire();
                for (uint32_t c = 0; c < NCOL; ++c) {
                    matmul_tiles(CB_SQ, CB_J, q * NCOL + c, 0, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_PART);
                pack_tile<true>(0, CB_PART, q);
                tile_regs_release();
            }
            cb_push_back(CB_PART, NR);
            cb_pop_front(CB_SQ, NR * NCOL);
            cb_wait_front(CB_LAND, NR * G);
            cb_reserve_back(CB_RS, NR);
            for (uint32_t q = 0; q < NR; ++q) {
                tile_regs_acquire();
                cp_init(CB_LAND);
                for (uint32_t s = 0; s < G; ++s) {
                    copy_tile(CB_LAND, q * G + s, s);
                }
                MATH(({
                    rks::init();
                    rks::stats<G>(kc.inv_n, kc.eps);
                }));
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_RS);
                pack_tile<true>(0, CB_RS, q);
                tile_regs_release();
            }
            cb_push_back(CB_RS, NR);
            cb_pop_front(CB_LAND, NR * G);
            // ---------------- pass 2: h = bf16(a * rs * gamma)
            cb_wait_front(CB_A, NR * NCOL);
            cb_wait_front(CB_RS, NR);
            for (uint32_t q = 0; q < NR; ++q) {
                for (uint32_t ch = 0; ch < NCH; ++ch) {
                    cb_reserve_back(CB_H, B);
                    for (uint32_t b = 0; b < B; ++b) {
                        const uint32_t c = ch * B + b;
                        tile_regs_acquire();
                        cp_init(CB_A);
                        copy_tile(CB_A, q * NCOL + c, 0);
                        copy_tile(CB_RS, q, 1);
                        copy_tile(CB_G, q * NCOL + c, 2);
                        MATH(({
                            rks::init();
                            rks::pass2();
                        }));
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_reconfig_data_format(CB_H);
                        pack_tile<true>(0, CB_H, b);
                        tile_regs_release();
                    }
                    cb_push_back(CB_H, B);
                }
            }
            cb_pop_front(CB_A, NR * NCOL);
            cb_pop_front(CB_RS, NR);
        }
    }
}
