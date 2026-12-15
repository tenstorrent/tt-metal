// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fast compute for ct2_conv0_dw0:
// Hoists matmul_init and mul_init out of inner loops and skips pack_reconfig when format unchanged.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void ct2_fast_silu_init() {
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut8si(0.3828125f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut8si(0.1015625f, 0.28125f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut8si(0.0f, 0.4921875f);
}

template <int ITERATIONS = 8>
inline void calculate_ct2_fast_silu() {
    sfpi::vLut8si si0 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut8si si1 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut8si si2 = sfpi::l_reg[sfpi::LRegs::LReg2];
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::vFloat v0 = x0 * 0.5f;
        sfpi::vFloat v1 = x1 * 0.5f;
        sfpi::vFloat l0 = sfpi::lut(v0, si0, si1, si2);
        sfpi::dst_reg[0] = x0 * l0 + v0;
        sfpi::vFloat l1 = sfpi::lut(v1, si0, si1, si2);
        sfpi::dst_reg[1] = x1 * l1 + v1;
        sfpi::dst_reg += 2;
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = si0;
    sfpi::l_reg[sfpi::LRegs::LReg1] = si1;
    sfpi::l_reg[sfpi::LRegs::LReg2] = si2;
}
}  // namespace ckernel::sfpu
#endif

FORCE_INLINE void ct2_fast_silu_tile_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::sigmoid>(sfpu::ct2_fast_silu_init));
}

FORCE_INLINE void ct2_fast_silu_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        false,
        calculate_ct2_fast_silu,
        (8),
        idst,
        VectorMode::RC));
}

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t H1       = get_compile_time_arg_val(0);
    constexpr uint32_t Ct       = get_compile_time_arg_val(1);  // 8
    constexpr uint32_t OUT_BFP8   = get_compile_time_arg_val(2);
    constexpr uint32_t FUSE_PW       = get_compile_time_arg_val(3);
    constexpr uint32_t WP_IS_BFP8    = get_compile_time_arg_val(4);
    constexpr uint32_t BP_MATCHES_WP = get_compile_time_arg_val(5);

    constexpr uint32_t cb_in  = 0;
    constexpr uint32_t cb_w0  = 1;
    constexpr uint32_t cb_wd0 = 2;
    constexpr uint32_t cb_bd0 = 3;
    constexpr uint32_t cb_S   = 4;
    constexpr uint32_t cb_one = 5;
    constexpr uint32_t cb_r0  = 6;
    constexpr uint32_t cb_r1  = 7;
    constexpr uint32_t cb_r2  = 8;
    constexpr uint32_t cb_dw0 = 10;
    constexpr uint32_t cb_wp0 = 11;
    constexpr uint32_t cb_bp0 = 12;
    constexpr uint32_t cb_r3  = 13;
    constexpr uint32_t cb_r4  = 14;
    constexpr uint32_t cb_out = 16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in, cb_w0, cb_r0);
    ct2_fast_silu_tile_init();

    // Wait once for resident weights, S_down1 shift matrix, and 1.0f tile (never popped)
    cb_wait_front(cb_one, 2);
    cb_wait_front(cb_w0, Ct);
    cb_wait_front(cb_wd0, 9 * Ct);
    cb_wait_front(cb_bd0, Ct);
    cb_wait_front(cb_S, 1);
    if constexpr (FUSE_PW != 0u) {
        cb_wait_front(cb_wp0, Ct * Ct);
        cb_wait_front(cb_bp0, Ct);
    }

    auto compute_conv0_and_select = [&](uint32_t r_dst_cb, bool need_pack_reconfig) {
        cb_wait_front(cb_in, 2);
        cb_reserve_back(r_dst_cb, 2 * Ct);
        if constexpr (OUT_BFP8 != 0) {
            if (need_pack_reconfig) {
                pack_reconfig_data_format(r_dst_cb);
            }
        }
        matmul_block_init(cb_in, cb_w0, 0, Ct, 1, 1);
        for (uint32_t w0_t = 0; w0_t < 2; ++w0_t) {
            tile_regs_acquire();
            matmul_block(cb_in, cb_w0, w0_t, 0, 0, 0, Ct, 1, 1);
            for (uint32_t c = 0; c < Ct; ++c) {
                ct2_fast_silu_tile(c);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < Ct; ++c) {
                pack_tile(c, r_dst_cb);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_in, 2);
        cb_push_back(r_dst_cb, 2 * Ct);

        cb_wait_front(r_dst_cb, 2 * Ct);
        cb_reserve_back(r_dst_cb, Ct);
        matmul_block_init(cb_S, r_dst_cb, 0, Ct, 1, 1);
        tile_regs_acquire();
        matmul_block(cb_S, r_dst_cb, 0, Ct, 0, 0, Ct, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < Ct; ++c) {
            pack_tile(c, r_dst_cb);
        }
        tile_regs_release();
        cb_push_back(r_dst_cb, Ct);
    };

    auto compute_conv0_n = [&](const uint32_t* dst_cbs, uint32_t n_rows, bool need_pack_reconfig) {
        // Batches 2 or 4 h0 rows under ONE matmul_init(cb_in, cb_w0) and ONE matmul_init(cb_S, r_a)!
        if constexpr (OUT_BFP8 != 0) {
            if (need_pack_reconfig) {
                pack_reconfig_data_format(dst_cbs[0]);
            }
        }
        matmul_block_init(cb_in, cb_w0, 0, Ct, 1, 1);
        for (uint32_t p = 0; p < n_rows; ++p) {
            const uint32_t r_dst_cb = dst_cbs[p];
            cb_wait_front(cb_in, 2);
            cb_reserve_back(r_dst_cb, 2 * Ct);
            for (uint32_t w0_t = 0; w0_t < 2; ++w0_t) {
                tile_regs_acquire();
                matmul_block(cb_in, cb_w0, w0_t, 0, 0, 0, Ct, 1, 1);
                for (uint32_t c = 0; c < Ct; ++c) {
                    ct2_fast_silu_tile(c);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < Ct; ++c) {
                    pack_tile(c, r_dst_cb);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_in, 2);
            cb_push_back(r_dst_cb, 2 * Ct);
        }

        matmul_block_init(cb_S, dst_cbs[0], 0, Ct, 1, 1);
        for (uint32_t p = 0; p < n_rows; ++p) {
            const uint32_t r_dst_cb = dst_cbs[p];
            cb_wait_front(r_dst_cb, 2 * Ct);
            cb_reserve_back(r_dst_cb, Ct);
            tile_regs_acquire();
            matmul_block(cb_S, r_dst_cb, 0, Ct, 0, 0, Ct, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < Ct; ++c) {
                pack_tile(c, r_dst_cb);
            }
            tile_regs_release();
            cb_push_back(r_dst_cb, Ct);
        }
    };

    auto compute_sub_dw0_n = [&](const uint32_t* r_seq, uint32_t n_units) {
        // r_seq has (2 * n_units + 1) CBs: unit p uses (r_seq[2p], r_seq[2p+1], r_seq[2p+2]).
        // ONE mul_init(r_seq[0], cb_wd0) for ALL units, with ZERO copy_init(cb_bd0) via cb_one!
        for (uint32_t k = 0; k < 2u * n_units + 1u; ++k) {
            cb_wait_front(r_seq[k], 3 * Ct);
        }

        constexpr uint32_t dw_dst_cb = (FUSE_PW != 0u) ? cb_dw0 : cb_out;
        constexpr uint32_t kw_slot[3] = {2 * Ct, 0, Ct};
        if constexpr (FUSE_PW == 0u && OUT_BFP8 != 0u) {
            pack_reconfig_data_format(cb_out);
        }
        mul_init(r_seq[0], cb_wd0);
        for (uint32_t p = 0; p < n_units; ++p) {
            cb_reserve_back(dw_dst_cb, Ct);
            tile_regs_acquire();
            for (uint32_t c = 0; c < Ct; ++c) {
                mul_tiles(cb_bd0, cb_one, c, 0, c);
            }
            for (uint32_t kh = 0; kh < 3; ++kh) {
                uint32_t r_cb = r_seq[2u * p + kh];
                for (uint32_t kw = 0; kw < 3; ++kw) {
                    uint32_t tap_off = (kh * 3 + kw) * Ct;
                    uint32_t kw_off = kw_slot[kw];
                    for (uint32_t c = 0; c < Ct; ++c) {
                        mul_tiles(r_cb, cb_wd0, kw_off + c, tap_off + c, c);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < Ct; ++c) {
                pack_tile(c, dw_dst_cb);
            }
            tile_regs_release();
            cb_push_back(dw_dst_cb, Ct);
        }

        if constexpr (FUSE_PW != 0u) {
            if constexpr (OUT_BFP8 != 0u) {
                pack_reconfig_data_format(cb_out);
            }
            if constexpr (BP_MATCHES_WP != 0u) {
                // Zero-copy_init, 1-reconfig PW0: bias added via matmul_tiles(cb_one[1], cb_bp0) under same matmul_init!
                if constexpr (WP_IS_BFP8 != 0u) {
                    reconfig_data_format(cb_wp0, cb_dw0);
                }
                matmul_block_init(cb_dw0, cb_wp0, 0, Ct, 1, 1);
                for (uint32_t p = 0; p < n_units; ++p) {
                    cb_wait_front(cb_dw0, Ct);
                    cb_reserve_back(cb_out, Ct);
                    tile_regs_acquire();
                    matmul_block(cb_one, cb_bp0, 1, 0, 0, 0, Ct, 1, 1);
                    for (uint32_t k = 0; k < Ct; ++k) {
                        matmul_block(cb_dw0, cb_wp0, k, k * Ct, 0, 0, Ct, 1, 1);
                    }
                    for (uint32_t c = 0; c < Ct; ++c) {
                        ct2_fast_silu_tile(c);
                    }
                    tile_regs_commit();
                    cb_pop_front(cb_dw0, Ct);
                    tile_regs_wait();
                    for (uint32_t c = 0; c < Ct; ++c) {
                        pack_tile(c, cb_out);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out, Ct);
                }
                if constexpr (WP_IS_BFP8 != 0u) {
                    reconfig_data_format_srca(cb_w0);
                }
            } else {
                for (uint32_t p = 0; p < n_units; ++p) {
                    cb_wait_front(cb_dw0, Ct);
                    cb_reserve_back(cb_out, Ct);
                    tile_regs_acquire();
                    if constexpr (WP_IS_BFP8 != 0u) {
                        if (p > 0u) {
                            reconfig_data_format_srca(cb_bp0);
                        }
                    }
                    copy_init(cb_bp0);
                    for (uint32_t c = 0; c < Ct; ++c) {
                        copy_tile(cb_bp0, c, c);
                    }
                    if constexpr (WP_IS_BFP8 != 0u) {
                        reconfig_data_format_srca(cb_wp0);
                    }
                    matmul_block_init(cb_dw0, cb_wp0, 0, Ct, 1, 1);
                    for (uint32_t k = 0; k < Ct; ++k) {
                        matmul_block(cb_dw0, cb_wp0, k, k * Ct, 0, 0, Ct, 1, 1);
                    }
                    for (uint32_t c = 0; c < Ct; ++c) {
                        ct2_fast_silu_tile(c);
                    }
                    tile_regs_commit();
                    cb_pop_front(cb_dw0, Ct);
                    tile_regs_wait();
                    for (uint32_t c = 0; c < Ct; ++c) {
                        pack_tile(c, cb_out);
                    }
                    tile_regs_release();
                    cb_push_back(cb_out, Ct);
                }
                if constexpr (WP_IS_BFP8 != 0u) {
                    reconfig_data_format_srca(cb_w0);
                }
            }
        }
    };

    uint32_t r0 = cb_r0, r1 = cb_r1, r2 = cb_r2, r3 = cb_r3, r4 = cb_r4;
    bool pack_is_out = false;
    uint32_t i = 0;
    while (i < unit_count) {
        uint32_t u = unit_start + i;
        uint32_t h1 = u % H1;
        if (i == 0 || h1 == 0) {
            compute_conv0_and_select(r0, pack_is_out);
            pack_is_out = false;
        }
        if (i + 1u < unit_count && h1 + 1u < H1) {
            const uint32_t q_cbs[4] = {r1, r2, r3, r4};
            compute_conv0_n(q_cbs, 4u, pack_is_out);
            pack_is_out = false;
            const uint32_t r_seq[5] = {r0, r1, r2, r3, r4};
            compute_sub_dw0_n(r_seq, 2u);
            pack_is_out = true;

            cb_pop_front(r0, 3 * Ct);
            cb_pop_front(r1, 3 * Ct);
            cb_pop_front(r2, 3 * Ct);
            cb_pop_front(r3, 3 * Ct);
            if (i + 2u < unit_count && h1 + 2u < H1) {
                uint32_t tmp = r0;
                r0 = r4;
                r4 = tmp;
            } else {
                cb_pop_front(r4, 3 * Ct);
            }
            i += 2u;
        } else {
            const uint32_t p_cbs[2] = {r1, r2};
            compute_conv0_n(p_cbs, 2u, pack_is_out);
            pack_is_out = false;
            const uint32_t r_seq[3] = {r0, r1, r2};
            compute_sub_dw0_n(r_seq, 1u);
            pack_is_out = true;

            cb_pop_front(r0, 3 * Ct);
            cb_pop_front(r1, 3 * Ct);
            cb_pop_front(r2, 3 * Ct);
            i += 1u;
        }
    }
}
