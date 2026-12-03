// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E2: the combine accumulator's weighted accumulate (a stripped accumulator_compute.cpp inner loop), with and
// without the per-route RMS norm. One core, R rows streamed through cb_row (NT flat tiles a row), row r -> token
// r % MAXT, fp32 sums in cb_acc (packer L1 accumulation, as the accumulator).
//
//   VARIANT 0 (A)  DEST = row x gate                                     (bf16: FPU bcast scalar; int8: copy + SFPU)
//   VARIANT 1 (B)  pass 1: sum(row^2) over NT1 tiles (mul_reduce_scalar, all products into dest[0]) -> rsqrt(sum/H+eps)
//                  x gate (SFPU) -> s packed to cb_s; pass 2: DEST = row x s
//   VARIANT 2 (C)  B, then DEST *= g[e] (mul_reuse_dest DEST_TO_SRCA, g tile from cb_g)
//   PASS2 0: row x s on the FPU (bcast scalar from cb_s, fp32 CB); 1: copy the row to DEST, x s on the SFPU (exact)
//   ROW_FMT 0: bf16 rows; 2: int8 rows = Bfp8_b tiles (the quantize branch's Int8 wire format), PASS2 must be 1
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/experimental/mul_reduce_scalar.h"
#include "api/compute/experimental/add_rsqrt.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
inline void lab_e2_scale_face(uint32_t factor_bits) {
    const sfpi::vFloat factor = __builtin_bit_cast(float, factor_bits);
#pragma GCC unroll 8
    for (int r = 0; r < 8; r++) {
        sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[0]) * factor;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

// mul_reduce_scalar_tile<SUM, fp32, accumulate_in_one_tile> (api/compute/experimental/mul_reduce_scalar.h), with the
// option to switch the math's srcA ALU format to the fp32 CB's (Tf32) for the reduce phase: the products move
// DEST -> srcA there, and with a bf16 srcA they are truncated to bf16 (a ~ -0.5% bias on sum(y^2), measured)
template <bool tf32>
ALWI void lab_sumsq(uint32_t icb, uint32_t ocb, uint32_t fp32_cb, uint32_t num_tiles) {
    for (uint32_t i = 0; i < num_tiles; i++) {
        UNPACK((llk_unpack_AB(icb, icb, i, i)));
        MATH((llk_math_eltwise_mul_reduce_scalar<DST_ACCUM_MODE, MATH_FIDELITY>(0, icb)));
    }
    if constexpr (tf32) {
        reconfig_data_format_srca(fp32_cb);  // (Blackhole: srcA's ALU format is the unpacker's config)
    }
    UNPACK((llk_unpack_mul_reduce_scalar_switch_to_reduce()));
    MATH((llk_math_mul_reduce_scalar_reduce_init<DST_ACCUM_MODE, MATH_FIDELITY>()));
    MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(0)));
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_fill_, (APPROX, 2), 0, VectorMode::RC_custom, 1.0f));
    MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(0)));
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_fill_, (APPROX, 2), 0, VectorMode::RC_custom, 0.0f));
    PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_SCALAR, PackMode::Default>(ocb)));
    MATH((llk_math_mul_reduce_column<MATH_FIDELITY>(0, icb)));
    MATH((llk_math_mul_reduce_scalar<MATH_FIDELITY>()));
    MATH((llk_math_mul_reduce_scalar_clear_dvalid()));
}

constexpr uint32_t DH = 4;

void kernel_main() {
    constexpr uint32_t cb_row = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(2);
    constexpr uint32_t cb_s = get_compile_time_arg_val(3);
    constexpr uint32_t cb_g = get_compile_time_arg_val(4);
    constexpr uint32_t NT = get_compile_time_arg_val(5);
    constexpr uint32_t MAXT = get_compile_time_arg_val(6);
    constexpr uint32_t R = get_compile_time_arg_val(7);
    constexpr uint32_t VARIANT = get_compile_time_arg_val(8);
    constexpr uint32_t NT1 = get_compile_time_arg_val(9);
    constexpr uint32_t E = get_compile_time_arg_val(10);
    constexpr uint32_t G_STREAM = get_compile_time_arg_val(11);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(12);
    constexpr uint32_t ROW_FMT = get_compile_time_arg_val(13);
    constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(14);
    constexpr uint32_t PASS2 = get_compile_time_arg_val(15);
    constexpr bool TF32 = get_compile_time_arg_val(16) != 0;
    constexpr uint32_t DBG = get_compile_time_arg_val(17);  // 1: s = sum(row^2); 2: s = rsqrt(..) (no gate)
    constexpr bool sfpu_scale = ROW_FMT != 0 || PASS2 == 1;

    compute_kernel_hw_startup(cb_row, cb_w, cb_acc);
    cb_reserve_back(cb_acc, MAXT * NT);
    if constexpr (VARIANT == 2 && !G_STREAM) {
        cb_wait_front(cb_g, E * NT);
    }
    if constexpr (VARIANT == 0 && !sfpu_scale) {
        mul_bcast_scalar_init(cb_row, cb_w);
    }

    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t t = r % MAXT;
        const uint32_t seen = r >= MAXT ? 1 : 0;
        cb_wait_front(cb_row, NT);
        cb_wait_front(cb_w, 1);
        uint32_t factor_bits = 0;
        if constexpr (VARIANT == 0) {
            if constexpr (sfpu_scale) {
                factor_bits = read_tile_value(cb_w, 0, 0) << 16;  // (bf16 element 0)
            }
        } else {
            // ---- pass 1: s = gate x rsqrt(sum(row^2) / H + eps) ----
            const uint32_t gate_bits = read_tile_value(cb_w, 0, 0) << 16;
            reconfig_data_format(cb_row, cb_row);
            mul_reduce_scalar_init(cb_row, cb_row);
            tile_regs_acquire();
            lab_sumsq<TF32>(cb_row, cb_s, cb_s, NT1);
            mul_reduce_scalar_uninit();
            if constexpr (DBG != 1) {
                add_rsqrt_tile_init();
                add_rsqrt_tile<false, VectorMode::RC_custom, 1, false, INV_H_BITS>(0, EPS_BITS);
            }
            if constexpr (DBG == 0) {
                MATH((SFPU_UNARY_INIT(unused)));
                MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                    DST_SYNC_MODE, DST_ACCUM_MODE, lab_e2_scale_face, 0, VectorMode::R, gate_bits)));
            }
            tile_regs_commit();
            cb_reserve_back(cb_s, 1);
            tile_regs_wait();
            pack_reconfig_l1_acc(0);
            pack_tile(0, cb_s);
            tile_regs_release();
            cb_push_back(cb_s, 1);
            cb_wait_front(cb_s, 1);
            if constexpr (sfpu_scale) {
                factor_bits = read_tile_value(cb_s, 0, 0);
            }
        }
        // ---- pass 2 (A: the only pass): DEST = row x scalar (x g), packed onto the token's sum ----
        constexpr uint32_t cb_scalar = VARIANT == 0 ? cb_w : cb_s;
        uint32_t gbase = 0;
        if constexpr (VARIANT == 2) {
            if constexpr (G_STREAM) {
                cb_wait_front(cb_g, NT);
            } else {
                gbase = (r % E) * NT;
            }
        }
        pack_reconfig_l1_acc(seen);
        for (uint32_t j0 = 0; j0 < NT; j0 += DH) {
            const uint32_t nj = NT - j0 < DH ? NT - j0 : DH;
            tile_regs_acquire();
            if constexpr (sfpu_scale) {
                reconfig_data_format_srca(cb_row);
                copy_init(cb_row);
                for (uint32_t j = 0; j < nj; ++j) {
                    copy_tile(cb_row, j0 + j, j);
                }
                MATH((SFPU_UNARY_INIT(unused)));
                for (uint32_t j = 0; j < nj; ++j) {
                    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                        DST_SYNC_MODE, DST_ACCUM_MODE, lab_e2_scale_face, j, VectorMode::RC, factor_bits)));
                }
            } else {
                if constexpr (VARIANT != 0) {
                    reconfig_data_format(cb_row, cb_scalar);
                    mul_bcast_scalar_init(cb_row, cb_scalar);
                }
                for (uint32_t j = 0; j < nj; ++j) {
                    mul_tiles_bcast_scalar(cb_row, cb_scalar, j0 + j, 0, j);
                }
            }
            if constexpr (VARIANT == 2) {
                reconfig_data_format_srcb(cb_g);
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g);
                for (uint32_t j = 0; j < nj; ++j) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g, gbase + j0 + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nj; ++j) {
                pack_tile<true>(j, cb_acc, t * NT + j0 + j);
            }
            tile_regs_release();
        }
        if constexpr (VARIANT == 2 && G_STREAM) {
            cb_pop_front(cb_g, NT);
        }
        if constexpr (VARIANT != 0) {
            cb_pop_front(cb_s, 1);
        }
        cb_pop_front(cb_row, NT);
        cb_pop_front(cb_w, 1);
    }
    pack_reconfig_l1_acc(0);
    cb_push_back(cb_acc, MAXT * NT);
}
