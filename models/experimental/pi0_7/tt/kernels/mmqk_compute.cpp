// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Expert qkv matmul + head split + q/k RMSNorm + split-half RoPE: compute. Each core owns tiles (j, j + Ht/2) of one
// head (the weight columns are permuted on the host), Mt = 2 tile rows: 4 output tiles, DST order r * 2 + c.
//   v heads (mode 2): pack the matmul result in the K/V dtype.
//   q / k (mode 0 / 1): pack x (bf16), partial row sums of x^2 over the 2 tiles -> cb_part (the writer sends them to
//   the head's 4 cores); meanwhile y = RoPE(x * w) (a per-row scale commutes with both); then the 4 partials ->
//   rstd = (sum / d + eps)^-1/2 (column 0) and out = y * rstd. RoPE: y_c = xw_c * cos_c + xw_{1-c} * sin'_c (sin' has
//   its first half negated on the host).
// Compile-time args: Mt, Kt, KC, inv_d bits, eps bits. Runtime args: mode
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
// dst <- (dst * inv_d + eps)^-1/2 on one face (called for faces 0 and 2: column 0 is all that is used): bit-trick
// estimate + 3 Newton steps (fp32-accurate)
inline void rstd_face(float inv_d, float eps) {
#pragma GCC unroll 2
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0] * inv_d + eps;
        sfpi::vUInt b = sfpi::reinterpret<sfpi::vUInt>(x);
        sfpi::vFloat y = sfpi::reinterpret<sfpi::vFloat>(sfpi::vUInt(0x5f3759df) - (b >> 1));
        sfpi::vFloat hx = x * 0.5f;
        y = y * (1.5f - hx * y * y);
        y = y * (1.5f - hx * y * y);
        y = y * (1.5f - hx * y * y);
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

template <EltwiseBinaryType op>
FORCE_INLINE void row_bcast_reuse_init(uint32_t cb) {
    UNPACK((llk_unpack_A_init<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, cb)));
    MATH((llk_math_eltwise_binary_init<op, BroadcastType::ROW, MATH_FIDELITY, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
        cb, cb, false)));
}

template <EltwiseBinaryType op>
FORCE_INLINE void row_bcast_reuse_tile(uint32_t cb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb, itile)));
    MATH((llk_math_eltwise_binary<
          op,
          BroadcastType::ROW,
          DST_ACCUM_MODE,
          MATH_FIDELITY,
          EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb, cb, idst, true)));
}

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t KC = get_compile_time_arg_val(2);
    constexpr uint32_t inv_d_bits = get_compile_time_arg_val(3);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(4);
    constexpr uint32_t NC = 2, T = Mt * NC, NPEER = 4;
    static_assert(T <= 4, "epilogue blocks assume <= 4 fp32 DST tiles");
    const uint32_t mode = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_h = 0, cb_w = 1, cb_x = 2, cb_cos = 3, cb_scaler = 4, cb_sin = 5, cb_nw = 6;
    constexpr uint32_t cb_sq = 8, cb_part = 9, cb_all = 10, cb_rstd = 11, cb_xn = 12, cb_q = 16, cb_kv = 17;
    const uint32_t cb_mm = mode == 2 ? cb_kv : cb_x;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_h, cb_w, cb_mm);
    matmul_block_init(cb_h, cb_w, 0, NC, Mt, 1);
    cb_wait_front(cb_w, Kt * NC);
    tile_regs_acquire();
    for (uint32_t c = 0; c < Kt / KC; ++c) {
        cb_wait_front(cb_h, (c + 1) * KC * Mt);
        for (uint32_t k = c * KC; k < (c + 1) * KC; ++k) {
            matmul_block(cb_h, cb_w, k * Mt, k * NC, 0, 0, NC, Mt, 1);
        }
    }
    tile_regs_commit();
    cb_reserve_back(cb_mm, T);
    tile_regs_wait();
    for (uint32_t t = 0; t < T; ++t) {
        pack_tile(t, cb_mm);
    }
    tile_regs_release();
    cb_push_back(cb_mm, T);
    cb_pop_front(cb_h, Mt * Kt);
    cb_pop_front(cb_w, Kt * NC);
    if (mode == 2) {
        return;
    }

    // x^2
    cb_wait_front(cb_x, T);
    reconfig_data_format(cb_x, cb_x);
    pack_reconfig_data_format(cb_sq);
    mul_tiles_init(cb_x, cb_x);
    tile_regs_acquire();
    for (uint32_t t = 0; t < T; ++t) {
        mul_tiles(cb_x, cb_x, t, t, t);
    }
    tile_regs_commit();
    cb_reserve_back(cb_sq, T);
    tile_regs_wait();
    for (uint32_t t = 0; t < T; ++t) {
        pack_tile(t, cb_sq);
    }
    tile_regs_release();
    cb_push_back(cb_sq, T);

    // this core's row sums (column 0 of one tile per row)
    cb_wait_front(cb_sq, T);
    cb_wait_front(cb_scaler, 1);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_part);
    for (uint32_t r = 0; r < Mt; ++r) {
        for (uint32_t c = 0; c < NC; ++c) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, r * NC + c, 0, r);
        }
    }
    reduce_uninit();
    tile_regs_commit();
    cb_pop_front(cb_sq, T);
    cb_reserve_back(cb_part, Mt);
    tile_regs_wait();
    for (uint32_t r = 0; r < Mt; ++r) {
        pack_tile(r, cb_part);
    }
    tile_regs_release();
    cb_push_back(cb_part, Mt);

    // xw = x * w (row broadcast), y = RoPE(xw): neither needs rstd (a per-row scale commutes with both), so this
    // overlaps the partial exchange
    cb_wait_front(cb_nw, NC);
    mul_bcast_rows_init_short(cb_x, cb_nw);
    tile_regs_acquire();
    for (uint32_t r = 0; r < Mt; ++r) {
        for (uint32_t c = 0; c < NC; ++c) {
            mul_tiles_bcast_rows(cb_x, cb_nw, r * NC + c, c, r * NC + c);
        }
    }
    tile_regs_commit();
    cb_reserve_back(cb_xn, T);
    tile_regs_wait();
    for (uint32_t t = 0; t < T; ++t) {
        pack_tile(t, cb_xn);
    }
    tile_regs_release();
    cb_push_back(cb_xn, T);
    cb_pop_front(cb_x, T);
    cb_pop_front(cb_nw, NC);

    // RoPE, one tile row per DST block: 0..1 = xw * cos, 2..3 = swapped xw * sin'
    constexpr uint32_t cb_y = cb_sq;  // free again
    cb_wait_front(cb_xn, T);
    cb_wait_front(cb_cos, T);
    cb_wait_front(cb_sin, T);
    cb_reserve_back(cb_y, T);
    for (uint32_t r = 0; r < Mt; ++r) {
        tile_regs_acquire();
        mul_tiles_init(cb_xn, cb_cos);
        for (uint32_t c = 0; c < NC; ++c) {
            mul_tiles(cb_xn, cb_cos, r * NC + c, r * NC + c, c);
        }
        mul_tiles_init(cb_xn, cb_sin);
        for (uint32_t c = 0; c < NC; ++c) {
            mul_tiles(cb_xn, cb_sin, r * NC + (1 - c), r * NC + c, NC + c);
        }
        add_binary_tile_init();
        for (uint32_t c = 0; c < NC; ++c) {
            add_binary_tile(c, NC + c, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < NC; ++c) {
            pack_tile(c, cb_y);
        }
        tile_regs_release();
    }
    cb_push_back(cb_y, T);
    cb_pop_front(cb_xn, T);
    cb_pop_front(cb_cos, T);
    cb_pop_front(cb_sin, T);

    // the head's 4 partials (slot s: tiles s * Mt + r) -> rstd; only column 0 is meaningful and used
    cb_wait_front(cb_all, NPEER * Mt);
    tile_regs_acquire();
    add_tiles_init(cb_all, cb_all);
    for (uint32_t r = 0; r < Mt; ++r) {
        add_tiles(cb_all, cb_all, r, Mt + r, r);
    }
    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_all);
    for (uint32_t s = 2; s < NPEER; ++s) {
        for (uint32_t r = 0; r < Mt; ++r) {
            binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                cb_all, s * Mt + r, r);
        }
    }
    rsqrt_tile_init();  // SFPU setup
    for (uint32_t r = 0; r < Mt; ++r) {
        MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            rstd_face,
            r,
            VectorMode::C,
            __builtin_bit_cast(float, inv_d_bits),
            __builtin_bit_cast(float, eps_bits)));
    }
    tile_regs_commit();
    cb_pop_front(cb_all, NPEER * Mt);
    cb_reserve_back(cb_rstd, Mt);
    tile_regs_wait();
    for (uint32_t r = 0; r < Mt; ++r) {
        pack_tile(r, cb_rstd);
    }
    tile_regs_release();
    cb_push_back(cb_rstd, Mt);

    // out = y * rstd (column broadcast)
    cb_wait_front(cb_rstd, Mt);
    cb_wait_front(cb_y, T);
    const uint32_t cb_out = mode == 0 ? cb_q : cb_kv;
    pack_reconfig_data_format(cb_out);
    mul_bcast_cols_init_short(cb_y, cb_rstd);
    for (uint32_t r = 0; r < Mt; ++r) {
        tile_regs_acquire();
        for (uint32_t c = 0; c < NC; ++c) {
            mul_tiles_bcast_cols(cb_y, cb_rstd, r * NC + c, r, c);
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, NC);
        tile_regs_wait();
        for (uint32_t c = 0; c < NC; ++c) {
            pack_tile(c, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, NC);
    }
    cb_pop_front(cb_y, T);
    cb_pop_front(cb_rstd, Mt);
}
