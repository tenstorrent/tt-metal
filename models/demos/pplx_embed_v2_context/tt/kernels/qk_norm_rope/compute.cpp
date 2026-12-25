// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV post-processing, per tile row (32 tokens):
//   q/k head h:  n = x * rsqrt(mean(x^2) + eps) * gamma        (zero-centered gamma = 1 + w, fp32, rows replicated)
//                out[t] = n[t] * cos[t] + n[(t + Dt/2) % Dt] * sin_signed[t]     (t = tile of the head, 0..Dt-1)
//   v head:      copy (re-packed in the v output format, e.g. bfp8)
// The tile-swap rotation is the full-width rotate-half of the permuted head channels (tt/rope.py
// wide_rope_permutation); sin_signed carries the -1 of the first half. The norm part follows
// tt/kernels/add_rms_norm/compute.cpp (x^2 fp32, row sum in DST, *1/W, +eps, rsqrt).
// Compile-time args: Dt, NQ, NKV, inv_w (fp32 bits), eps (fp32 bits), dbg, FMA
// Runtime args: num_units, start_unit (unit = row * (NQ + 2 NKV) + head; cos/sin once per row visit)

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/circular_buffer.h"
#include "norm_rope.h"

void kernel_main() {
    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t NQ = get_compile_time_arg_val(1);
    constexpr uint32_t NKV = get_compile_time_arg_val(2);
    constexpr uint32_t inv_w = get_compile_time_arg_val(3);
    constexpr uint32_t eps = get_compile_time_arg_val(4);
    constexpr uint32_t dbg = get_compile_time_arg_val(5);  // 0 normal; 1 out = y; 2 out = x * rstd; 3 out = x
    constexpr bool FMA = get_compile_time_arg_val(6) != 0;  // rope by accumulating multiplies
    constexpr bool TABLES = get_compile_time_arg_val(7) != 0;  // norm + RoPE as in norm_rope.h
    constexpr uint32_t t_cb = tt::CBIndex::c_28;              // its tables of the current row
    uint32_t table_of = 0;                                    // the gamma buffer they were built from, 0: none yet for this row
    constexpr uint32_t blk = 4;  // fp32 DST half
    constexpr uint32_t half = Dt / 2;
    const uint32_t num_units = get_arg_val<uint32_t>(0);
    const uint32_t start_unit = get_arg_val<uint32_t>(1);
    constexpr uint32_t HPR = NQ + 2 * NKV;

    constexpr uint32_t x_cb = tt::CBIndex::c_0;
    constexpr uint32_t v_cb = tt::CBIndex::c_1;
    constexpr uint32_t cos_cb = tt::CBIndex::c_2;
    constexpr uint32_t sin_cb = tt::CBIndex::c_3;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_4;
    constexpr uint32_t gq_cb = tt::CBIndex::c_5;
    constexpr uint32_t gk_cb = tt::CBIndex::c_6;
    constexpr uint32_t qo_cb = tt::CBIndex::c_16;
    constexpr uint32_t ko_cb = tt::CBIndex::c_17;
    constexpr uint32_t vo_cb = tt::CBIndex::c_18;
    constexpr uint32_t sq_cb = tt::CBIndex::c_24;
    constexpr uint32_t rstd_cb = tt::CBIndex::c_25;
    constexpr uint32_t y_cb = tt::CBIndex::c_26;

    CircularBuffer cb_x(x_cb);
    CircularBuffer cb_v(v_cb);
    CircularBuffer cb_cos(cos_cb);
    CircularBuffer cb_sin(sin_cb);
    CircularBuffer cb_scaler(scaler_cb);
    CircularBuffer cb_gq(gq_cb);
    CircularBuffer cb_gk(gk_cb);
    CircularBuffer cb_qo(qo_cb);
    CircularBuffer cb_ko(ko_cb);
    CircularBuffer cb_vo(vo_cb);
    CircularBuffer cb_sq(sq_cb);
    CircularBuffer cb_rstd(rstd_cb);
    CircularBuffer cb_y(y_cb);

    compute_kernel_hw_startup(x_cb, x_cb, sq_cb);
    cb_scaler.wait_front(1);
    cb_gq.wait_front(Dt);
    cb_gk.wait_front(Dt);

    const uint32_t end_unit = start_unit + num_units;
    for (uint32_t u = start_unit; u < end_unit; ++u) {
        const uint32_t h = u % HPR;
        if (u == start_unit || h == 0) {
            cb_cos.wait_front(Dt);
            cb_sin.wait_front(Dt);
        }
        if (h < NQ + NKV) {
            const bool is_q = h < NQ;
            const uint32_t g_cb = is_q ? gq_cb : gk_cb;
            const uint32_t o_cb = is_q ? qo_cb : ko_cb;
            CircularBuffer& cb_o = is_q ? cb_qo : cb_ko;

            if constexpr (TABLES) {
                if (table_of != g_cb) {
                    CircularBuffer cb_t(t_cb);
                    cb_t.reserve_back(2 * Dt);
                    norm_rope::tables<Dt>(cos_cb, sin_cb, g_cb, 0, t_cb, 0);
                    cb_t.push_back(2 * Dt);
                    cb_t.wait_front(2 * Dt);
                    table_of = g_cb;
                }
                cb_x.wait_front(Dt);
                norm_rope::apply<Dt>(x_cb, 0, t_cb, 0, scaler_cb, sq_cb, rstd_cb, y_cb, o_cb, inv_w, eps);
                cb_x.pop_front(Dt);
                if (u + 1 == end_unit || h + 1 == NQ || h + 1 == NQ + NKV) {  // the next unit needs others
                    CircularBuffer(t_cb).pop_front(2 * Dt);
                    table_of = 0;
                }
            } else {
            // x^2 (fp32)
            cb_x.wait_front(Dt);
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
            reconfig_data_format(scaler_cb, sq_cb);  // REDUCE_ROW swaps operands: scaler -> SrcA (as tt/kernels/add_rms_norm)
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

            // y = (x * rstd) * gamma  (bf16)
            cb_rstd.wait_front(1);
            pack_reconfig_data_format(y_cb);
            for (uint32_t j0 = 0; j0 < Dt; j0 += blk) {
                cb_y.reserve_back(blk);
                tile_regs_acquire();
                reconfig_data_format(x_cb, rstd_cb);
                mul_bcast_cols_init(x_cb, rstd_cb);
                if constexpr (dbg == 3) {
                    reconfig_data_format_srca(x_cb);
                    copy_init(x_cb);
                    for (uint32_t d = 0; d < blk; ++d) {
                        copy_tile(x_cb, j0 + d, d);
                    }
                } else {
                    for (uint32_t d = 0; d < blk; ++d) {
                        mul_tiles_bcast_cols(x_cb, rstd_cb, j0 + d, 0, d);
                    }
                    if constexpr (dbg != 2) {
                        reconfig_data_format_srcb(g_cb);
                        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(g_cb);
                        for (uint32_t d = 0; d < blk; ++d) {
                            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(g_cb, j0 + d, d);
                        }
                    }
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

            // out[t] = y[t] * cos[t] + y[(t + half) % Dt] * sin_signed[t]
            cb_y.wait_front(Dt);
            pack_reconfig_data_format(o_cb);
            if constexpr (FMA) {
                // accumulating ELWMULs into the same DST tile (tt/kernels/qkv_nr/compute2d.cpp): no SFPU add, half the inits
                for (uint32_t t0 = 0; t0 < Dt; t0 += blk) {
                    cb_o.reserve_back(blk);
                    tile_regs_acquire();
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
                    cb_o.push_back(blk);
                }
            } else {
            for (uint32_t t0 = 0; t0 < Dt; t0 += 2) {
                cb_o.reserve_back(2);
                tile_regs_acquire();
                if constexpr (dbg != 0) {
                    reconfig_data_format_srca(y_cb);
                    copy_init(y_cb);
                    copy_tile(y_cb, t0, 0);
                    copy_tile(y_cb, t0 + 1, 2);
                } else {
                reconfig_data_format(y_cb, cos_cb);
                mul_init(y_cb, cos_cb);
                for (uint32_t d = 0; d < 2; ++d) {
                    const uint32_t t = t0 + d;
                    mul_tiles(y_cb, cos_cb, t, t, 2 * d);
                }
                reconfig_data_format(y_cb, sin_cb);
                mul_init(y_cb, sin_cb);
                for (uint32_t d = 0; d < 2; ++d) {
                    const uint32_t t = t0 + d;
                    mul_tiles(y_cb, sin_cb, (t + half) % Dt, t, 2 * d + 1);
                }
                add_binary_tile_init();
                for (uint32_t d = 0; d < 2; ++d) {
                    add_binary_tile(2 * d, 2 * d + 1, 2 * d);
                }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, o_cb);
                pack_tile(2, o_cb);
                tile_regs_release();
                cb_o.push_back(2);
            }
            }
            cb_y.pop_front(Dt);
            }
        } else {  // v head: copy, re-packed in the v output format
            cb_v.wait_front(Dt);
            reconfig_data_format_srca(v_cb);
            pack_reconfig_data_format(vo_cb);
            copy_init(v_cb);
            for (uint32_t j0 = 0; j0 < Dt; j0 += blk) {
                cb_vo.reserve_back(blk);
                tile_regs_acquire();
                for (uint32_t d = 0; d < blk; ++d) {
                    copy_tile(v_cb, j0 + d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < blk; ++d) {
                    pack_tile(d, vo_cb);
                }
                tile_regs_release();
                cb_vo.push_back(blk);
            }
            cb_v.pop_front(Dt);
        }
        if (u + 1 == end_unit || h == HPR - 1) {
            cb_cos.pop_front(Dt);
            cb_sin.pop_front(Dt);
        }
    }
}
