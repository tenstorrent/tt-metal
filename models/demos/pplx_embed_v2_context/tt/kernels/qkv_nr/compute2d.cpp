// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// qkv_nr 2D, compute. One head (Dt tiles wide, weight column resident) for every owned row: per row the
// matmul runs as two pw-wide halves (one K-loop in fp32 DST each, the 1D kernel's mm_k with the in1 tiles read from
// the resident [Kt][Dt] column), then for a q/k head the epilogue of tt/kernels/qkv_nr/compute.cpp (RMSNorm with
// zero-centred gamma + rotate-half RoPE, same op order, so the result is bit-identical to the 1D kernel); v heads are
// packed straight to the out CB. cos / sin arrive per row (Dt tiles each) and are popped on every core.
// CTAs: Kt, pw, Dt, inv_w (fp32 bits), eps (fp32 bits), MMF, FMA. RTAs: nrows, epi

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/circular_buffer.h"

constexpr ckernel::MathFidelity MMF = static_cast<ckernel::MathFidelity>(get_compile_time_arg_val(5));

ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct, 1, kt)));
    MATH((llk_math_matmul_init<MMF, MM_THROTTLE, true>(in0, in1, 0, ct, 1)));
}

// in1 tile (k, c) of the resident column = k * dt + c0 + c
ALWI void mm_k(uint32_t in0, uint32_t in1, uint32_t c0, uint32_t ct, uint32_t kt, uint32_t dt) {
    UNPACK(({
        for (uint32_t k = 0; k < kt; k++) {
            llk_unpack_AB_matmul(in0, in1, k, k * dt + c0, ct, 1, kt);
        }
    }));
    MATH((llk_math_matmul<MMF, MM_THROTTLE, true>(0, ct, 1, kt)));
}

#include "q2_prof.hpp"

void kernel_main() {
    Q2INIT();
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr uint32_t Dt = get_compile_time_arg_val(2);
    constexpr uint32_t inv_w = get_compile_time_arg_val(3);
    constexpr uint32_t eps = get_compile_time_arg_val(4);
    constexpr bool FMA = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t blk = 4;  // fp32 DST half
    constexpr uint32_t half = Dt / 2;
    constexpr bool NOMM = get_compile_time_arg_val(8) != 0;  // probe only: skip the matmul (pack DST as is)
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    const bool epi = get_arg_val<uint32_t>(1) != 0;

    constexpr uint32_t in0 = tt::CBIndex::c_0;
    constexpr uint32_t in1 = tt::CBIndex::c_1;
    constexpr uint32_t cos_cb = tt::CBIndex::c_2;
    constexpr uint32_t sin_cb = tt::CBIndex::c_3;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_4;
    constexpr uint32_t g_cb = tt::CBIndex::c_5;
    constexpr uint32_t x_cb = tt::CBIndex::c_7;  // the row's head (matmul output), Dt tiles bf16
    constexpr uint32_t o_cb = tt::CBIndex::c_16;
    constexpr uint32_t sq_cb = tt::CBIndex::c_24;
    constexpr uint32_t rstd_cb = tt::CBIndex::c_25;
    constexpr uint32_t y_cb = tt::CBIndex::c_26;
    CircularBuffer cb_in0(in0);
    CircularBuffer cb_w(in1);
    CircularBuffer cb_cos(cos_cb);
    CircularBuffer cb_sin(sin_cb);
    CircularBuffer cb_scaler(scaler_cb);
    CircularBuffer cb_g(g_cb);
    CircularBuffer cb_x(x_cb);
    CircularBuffer cb_o(o_cb);
    CircularBuffer cb_sq(sq_cb);
    CircularBuffer cb_rstd(rstd_cb);
    CircularBuffer cb_y(y_cb);

    compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, o_cb);
    cb_scaler.wait_front(1);
    cb_w.wait_front(Kt * Dt);
    if (epi) {
        cb_g.wait_front(Dt);
    }

    Q2S(q2_tot);
    for (uint32_t r = 0; r < nrows; ++r) {
        Q2S(q2_a);
        cb_in0.wait_front(Kt);
        Q2A(0, q2_a);
        if (epi) {
            cb_x.reserve_back(Dt);
        }
        Q2S(q2_m);
        for (uint32_t hp = 0; hp < Dt / pw; ++hp) {
            reconfig_data_format(in1, in0);
            mm_init(in0, in1, pw, Kt);
            tile_regs_acquire();
            if constexpr (!NOMM) {
                mm_k(in0, in1, hp * pw, pw, Kt, Dt);
            }
            tile_regs_commit();
            if (epi) {
                pack_reconfig_data_format(x_cb);
                tile_regs_wait();
                for (uint32_t c = 0; c < pw; ++c) {
                    pack_tile<true>(c, x_cb, hp * pw + c);
                }
                tile_regs_release();
            } else {
                cb_o.reserve_back(pw);
                pack_reconfig_data_format(o_cb);
                tile_regs_wait();
                for (uint32_t c = 0; c < pw; ++c) {
                    pack_tile(c, o_cb);
                }
                tile_regs_release();
                cb_o.push_back(pw);
            }
        }
        cb_in0.pop_front(Kt);
        Q2A(1, q2_m);
        Q2S(q2_c);
        cb_cos.wait_front(Dt);
        cb_sin.wait_front(Dt);
        Q2A(2, q2_c);
        if (!epi) {
            cb_cos.pop_front(Dt);
            cb_sin.pop_front(Dt);
            continue;
        }
        Q2S(q2_e);
        cb_x.push_back(Dt);
        cb_x.wait_front(Dt);
        // x^2 (fp32)
        reconfig_data_format(x_cb, x_cb);
        pack_reconfig_data_format(sq_cb);
        mul_init(x_cb, x_cb);
        for (uint32_t j0 = 0; j0 < Dt; j0 += blk) {
            cb_sq.reserve_back(blk);
            tile_regs_acquire();
            for (uint32_t d = 0; d < blk; ++d) {
                mul_tiles(x_cb, x_cb, j0 + d, j0 + d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < blk; ++d) {
                pack_tile(d, sq_cb);
            }
            tile_regs_release();
            cb_sq.push_back(blk);
        }
        // rstd = rsqrt(sum(x^2) / W + eps) in column 0
        cb_sq.wait_front(Dt);
        reconfig_data_format(scaler_cb, sq_cb);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, scaler_cb, rstd_cb);
        tile_regs_acquire();
        for (uint32_t j = 0; j < Dt; ++j) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, scaler_cb, j, 0, 0);
        }
        reduce_uninit();
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_w);
        add_unary_tile(0, eps);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        cb_sq.pop_front(Dt);
        cb_rstd.reserve_back(1);
        pack_reconfig_data_format(rstd_cb);
        tile_regs_wait();
        pack_tile(0, rstd_cb);
        tile_regs_release();
        cb_rstd.push_back(1);
        // y = (x * rstd) * gamma (bf16)
        cb_rstd.wait_front(1);
        pack_reconfig_data_format(y_cb);
        for (uint32_t j0 = 0; j0 < Dt; j0 += blk) {
            cb_y.reserve_back(blk);
            tile_regs_acquire();
            reconfig_data_format(x_cb, rstd_cb);
            mul_bcast_cols_init(x_cb, rstd_cb);
            for (uint32_t d = 0; d < blk; ++d) {
                mul_tiles_bcast_cols(x_cb, rstd_cb, j0 + d, 0, d);
            }
            reconfig_data_format_srcb(g_cb);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(g_cb);
            for (uint32_t d = 0; d < blk; ++d) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(g_cb, j0 + d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < blk; ++d) {
                pack_tile(d, y_cb);
            }
            tile_regs_release();
            cb_y.push_back(blk);
        }
        cb_rstd.pop_front(1);
        cb_x.pop_front(Dt);
        // out[t] = y[t] * cos[t] + y[(t + half) % Dt] * sin_signed[t] (accumulating ELWMULs, as the 1D kernel)
        cb_y.wait_front(Dt);
        pack_reconfig_data_format(o_cb);
        for (uint32_t t0 = 0; t0 < Dt; t0 += blk) {
            cb_o.reserve_back(blk);
            tile_regs_acquire();
            if constexpr (FMA) {
                reconfig_data_format(y_cb, cos_cb);
                mul_init(y_cb, cos_cb);
                for (uint32_t d = 0; d < blk; ++d) {
                    mul_tiles(y_cb, cos_cb, t0 + d, t0 + d, d);
                }
                reconfig_data_format(y_cb, sin_cb);
                mul_init(y_cb, sin_cb);
                for (uint32_t d = 0; d < blk; ++d) {
                    mul_tiles(y_cb, sin_cb, (t0 + d + half) % Dt, t0 + d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < blk; ++d) {
                    pack_tile(d, o_cb);
                }
                tile_regs_release();
            } else {
                for (uint32_t d2 = 0; d2 < blk; d2 += 2) {
                    reconfig_data_format(y_cb, cos_cb);
                    mul_init(y_cb, cos_cb);
                    for (uint32_t d = 0; d < 2; ++d) {
                        mul_tiles(y_cb, cos_cb, t0 + d2 + d, t0 + d2 + d, 2 * d);
                    }
                    reconfig_data_format(y_cb, sin_cb);
                    mul_init(y_cb, sin_cb);
                    for (uint32_t d = 0; d < 2; ++d) {
                        mul_tiles(y_cb, sin_cb, (t0 + d2 + d + half) % Dt, t0 + d2 + d, 2 * d + 1);
                    }
                    add_binary_tile_init();
                    for (uint32_t d = 0; d < 2; ++d) {
                        add_binary_tile(2 * d, 2 * d + 1, 2 * d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, o_cb);
                    pack_tile(2, o_cb);
                    tile_regs_release();
                    if (d2 + 2 < blk) {
                        tile_regs_acquire();
                    }
                }
            }
            cb_o.push_back(blk);
        }
        cb_y.pop_front(Dt);
        cb_cos.pop_front(Dt);
        cb_sin.pop_front(Dt);
        Q2A(3, q2_e);
    }
    Q2A(6, q2_tot);
    Q2DUMP();
}
