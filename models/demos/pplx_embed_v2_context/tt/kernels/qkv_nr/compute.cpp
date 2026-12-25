// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// qkv projection + qk_norm_rope fused, compute.
// Matmul part follows the row-owning matmul (tt/kernels/mm_row/compute.cpp): per full-K weight panel
// (Kt x pw tiles) and owned row, one K-loop accumulation in DST; here at the explicit fidelity MMF (LLK calls with a
// template fidelity, so the epilogue's eltwise ops keep the kernel's MATH_FIDELITY).
// Head h = two consecutive panels (pw = Dt / 2). q/k heads: the matmul tiles of all owned rows are packed into the
// head buffer (bf16), then per row the epilogue of tt/kernels/qk_norm_rope/compute.cpp: RMSNorm (fp32 x^2 / row sum,
// rsqrt, zero-centered gamma) + full-width rotate-half RoPE (tile swap t <-> t + Dt/2, signed sin) -> out CB.
// v heads: matmul tiles packed straight to the out CB (output format).
// CTAs: Kt, pw, Dt, NQ, NKV, inv_w (fp32 bits), eps (fp32 bits), MMF, RMAX, DBG, FMA. RTAs: nrows, h_first, h_last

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
#include "../qk_norm_rope/norm_rope.h"

constexpr ckernel::MathFidelity MMF = static_cast<ckernel::MathFidelity>(get_compile_time_arg_val(7));

ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct, 1, kt)));
    MATH((llk_math_matmul_init<MMF, MM_THROTTLE, true>(in0, in1, 0, ct, 1)));
}

ALWI void mm_k(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t ct, uint32_t kt) {
    UNPACK(({
        for (uint32_t k = 0; k < kt; k++) {
            llk_unpack_AB_matmul(in0, in1, i0 + k, k * ct, ct, 1, kt);
        }
    }));
    MATH((llk_math_matmul<MMF, MM_THROTTLE, true>(0, ct, 1, kt)));
}

#ifndef HEADS
#define HEADS 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
#endif
constexpr uint8_t kHead[] = {HEADS};  // place in the order of work -> head (the q heads, then the k, then the v heads)

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr uint32_t Dt = get_compile_time_arg_val(2);
    constexpr uint32_t NQ = get_compile_time_arg_val(3);
    constexpr uint32_t NKV = get_compile_time_arg_val(4);
    constexpr uint32_t inv_w = get_compile_time_arg_val(5);
    constexpr uint32_t eps = get_compile_time_arg_val(6);
    constexpr uint32_t RMAX = get_compile_time_arg_val(8);  // head buffer = RMAX * Dt tiles on every core
    constexpr uint32_t DBG = get_compile_time_arg_val(9);   // probe only: 1 = no epilogue math (raw copy), 2 = no matmul
    constexpr bool FMA = get_compile_time_arg_val(10) != 0;  // RoPE as two accumulating ELWMULs (else SFPU add)
    constexpr uint32_t H0 = get_compile_time_arg_val(11);  // places of this group of cores: kHead[H0 .. H1)
    constexpr uint32_t H1 = get_compile_time_arg_val(12);
    constexpr bool TABLES = get_compile_time_arg_val(13) != 0;  // norm + RoPE as in ../qk_norm_rope/norm_rope.h
    constexpr uint32_t t_cb = tt::CBIndex::c_28;                // its tables [RMAX][2 Dt], of the q or of the k heads
    uint32_t table_of = 0;                                      // the gamma buffer they were built from
    constexpr uint32_t PT = Kt * pw;
    constexpr uint32_t blk = 4;  // fp32 DST half
    constexpr uint32_t half = Dt / 2;
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    // balanced ownership: the core owns units (row, head) from (row 0, h_first) to (row nrows-1, h_last)
    const uint32_t h_first = get_arg_val<uint32_t>(1);
    const uint32_t h_last = get_arg_val<uint32_t>(2);
    uint32_t x_waited = 0;

    constexpr uint32_t in0 = tt::CBIndex::c_0;
    constexpr uint32_t in1 = tt::CBIndex::c_1;
    constexpr uint32_t cos_cb = tt::CBIndex::c_2;
    constexpr uint32_t sin_cb = tt::CBIndex::c_3;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_4;
    constexpr uint32_t gq_cb = tt::CBIndex::c_5;
    constexpr uint32_t gk_cb = tt::CBIndex::c_6;
    constexpr uint32_t x_cb = tt::CBIndex::c_7;  // head buffer: matmul output of the owned rows, nrows * Dt tiles
    constexpr uint32_t o_cb = tt::CBIndex::c_16;
    constexpr uint32_t sq_cb = tt::CBIndex::c_24;
    constexpr uint32_t rstd_cb = tt::CBIndex::c_25;
    constexpr uint32_t y_cb = tt::CBIndex::c_26;
    CircularBuffer cb_in0(in0);
    CircularBuffer cb_w(in1);
    CircularBuffer cb_cos(cos_cb);
    CircularBuffer cb_sin(sin_cb);
    CircularBuffer cb_scaler(scaler_cb);
    CircularBuffer cb_gq(gq_cb);
    CircularBuffer cb_gk(gk_cb);
    CircularBuffer cb_x(x_cb);
    CircularBuffer cb_o(o_cb);
    CircularBuffer cb_sq(sq_cb);
    CircularBuffer cb_rstd(rstd_cb);
    CircularBuffer cb_y(y_cb);

    compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, o_cb);
    cb_scaler.wait_front(1);
    bool epi_ready = false;  // gammas / cos / sin arrive after weight panel 0 (reader); waited before the 1st epilogue

    for (uint32_t at = H0; at < H1; ++at) {
        const uint32_t h = kHead[at];
        const bool qk = h < NQ + NKV;
        const uint32_t rb = (nrows == 0 || at >= h_first) ? 0 : 1;
        const uint32_t re = (nrows == 0 || at <= h_last) ? nrows : nrows - 1;
        // the head buffer cycles its whole capacity per head (cores own nrows <= RMAX rows: pushing nrows * Dt
        // would leave the next reservation wrapping past the CB end)
        if (qk && nrows > 0) {
            cb_x.reserve_back(RMAX * Dt);
        }
        for (uint32_t hp = 0; hp < Dt / pw; ++hp) {
            cb_w.wait_front(PT);
            reconfig_data_format(in1, in0);
            mm_init(in0, in1, pw, Kt);
            for (uint32_t r = rb; r < re; ++r) {
                if (r + 1 > x_waited) {
                    x_waited = r + 1;
                    cb_in0.wait_front(x_waited * Kt);  // x rows are pushed one at a time
                }
                tile_regs_acquire();
                if constexpr (DBG != 2) {
                    mm_k(in0, in1, r * Kt, pw, Kt);
                }
                tile_regs_commit();
                if (qk) {
                    pack_reconfig_data_format(x_cb);
                    tile_regs_wait();
                    for (uint32_t c = 0; c < pw; ++c) {
                        pack_tile<true>(c, x_cb, r * Dt + hp * pw + c);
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
            cb_w.pop_front(PT);
        }
        if (!qk || nrows == 0) {
            continue;
        }
        // (the head buffer is pushed / popped whole even when rb == re: reserve happened above)
        cb_x.push_back(RMAX * Dt);
        cb_x.wait_front(RMAX * Dt);
        if (!epi_ready) {
            cb_gq.wait_front(Dt);
            cb_gk.wait_front(Dt);
            cb_cos.wait_front(nrows * Dt);
            cb_sin.wait_front(nrows * Dt);
            epi_ready = true;
        }
        const uint32_t g_cb = h < NQ ? gq_cb : gk_cb;
        if constexpr (TABLES) {
            CircularBuffer cb_t(t_cb);
            if (table_of != g_cb) {
                if (table_of != 0) {
                    cb_t.pop_front(RMAX * 2 * Dt);
                }
                cb_t.reserve_back(RMAX * 2 * Dt);
                for (uint32_t r = 0; r < nrows; ++r) {
                    norm_rope::tables<Dt>(cos_cb, sin_cb, g_cb, r * Dt, t_cb, r * 2 * Dt);
                }
                cb_t.push_back(RMAX * 2 * Dt);
                cb_t.wait_front(RMAX * 2 * Dt);
                table_of = g_cb;
            }
            for (uint32_t r = rb; r < re; ++r) {
                norm_rope::apply<Dt>(x_cb, r * Dt, t_cb, r * 2 * Dt, scaler_cb, sq_cb, rstd_cb, y_cb, o_cb, inv_w, eps);
            }
            cb_x.pop_front(RMAX * Dt);
            continue;
        }
        if constexpr (DBG == 1) {
            reconfig_data_format_srca(x_cb);
            pack_reconfig_data_format(o_cb);
            copy_init(x_cb);
            for (uint32_t r = rb; r < re; ++r) {
                for (uint32_t j0 = 0; j0 < Dt; j0 += blk) {
                    cb_o.reserve_back(blk);
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < blk; ++d) {
                        copy_tile(x_cb, r * Dt + j0 + d, d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t d = 0; d < blk; ++d) {
                        pack_tile(d, o_cb);
                    }
                    tile_regs_release();
                    cb_o.push_back(blk);
                }
            }
            cb_x.pop_front(RMAX * Dt);
            continue;
        }
        for (uint32_t r = rb; r < re; ++r) {
            const uint32_t xb = r * Dt;
            // x^2 (fp32)
            reconfig_data_format(x_cb, x_cb);
            pack_reconfig_data_format(sq_cb);
            mul_init(x_cb, x_cb);
            for (uint32_t j0 = 0; j0 < Dt; j0 += blk) {
                cb_sq.reserve_back(blk);
                tile_regs_acquire();
                for (uint32_t d = 0; d < blk; ++d) {
                    mul_tiles(x_cb, x_cb, xb + j0 + d, xb + j0 + d, d);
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
                    mul_tiles_bcast_cols(x_cb, rstd_cb, xb + j0 + d, 0, d);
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
            // out[t] = y[t] * cos[t] + y[(t + half) % Dt] * sin_signed[t]: ELWMUL accumulates (Dst += SrcA * SrcB,
            // Dst zeroed by the previous pack), so the two products land in the same DST tile (no SFPU add)
            cb_y.wait_front(Dt);
            pack_reconfig_data_format(o_cb);
            for (uint32_t t0 = 0; t0 < Dt; t0 += blk) {
                cb_o.reserve_back(blk);
                tile_regs_acquire();
                if constexpr (FMA) {
                    reconfig_data_format(y_cb, cos_cb);
                    mul_init(y_cb, cos_cb);
                    for (uint32_t d = 0; d < blk; ++d) {
                        mul_tiles(y_cb, cos_cb, t0 + d, xb + t0 + d, d);
                    }
                    reconfig_data_format(y_cb, sin_cb);
                    mul_init(y_cb, sin_cb);
                    for (uint32_t d = 0; d < blk; ++d) {
                        mul_tiles(y_cb, sin_cb, (t0 + d + half) % Dt, xb + t0 + d, d);
                    }
                } else {
                    for (uint32_t d2 = 0; d2 < blk; d2 += 2) {
                        reconfig_data_format(y_cb, cos_cb);
                        mul_init(y_cb, cos_cb);
                        for (uint32_t d = 0; d < 2; ++d) {
                            mul_tiles(y_cb, cos_cb, t0 + d2 + d, xb + t0 + d2 + d, 2 * d);
                        }
                        reconfig_data_format(y_cb, sin_cb);
                        mul_init(y_cb, sin_cb);
                        for (uint32_t d = 0; d < 2; ++d) {
                            mul_tiles(y_cb, sin_cb, (t0 + d2 + d + half) % Dt, xb + t0 + d2 + d, 2 * d + 1);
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
                if constexpr (FMA) {
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t d = 0; d < blk; ++d) {
                        pack_tile(d, o_cb);
                    }
                    tile_regs_release();
                }
                cb_o.push_back(blk);
            }
            cb_y.pop_front(Dt);
        }
        cb_x.pop_front(RMAX * Dt);
    }
}
