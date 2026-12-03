// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E2c: the combine accumulator's weighted accumulate with metal's api/compute/experimental/rmsnorm.h (one core).
// One landed row = H 8192 = NT 8 flat 32x32 tiles, R rows streamed through cb_row, row r -> token r % MAXT, fp32 sums
// in cb_acc (packer L1 accumulation, as accumulator_compute.cpp). Same harness as E2b (e2b_combine_compute.cpp).
//
//   VARIANT 0 (A)   today: DEST = row x w (FPU bcast scalar from cb_w).
//   VARIANT 1 (R1)  one DEST section holds the row (fp32 full sync, or bf16 DEST half sync): sum(row^2) into a DEST
//                   slot S (SUM_MODE 0: mul_reduce_scalar_chunked_tile<NT, SUMCAP> -> S = SUMCAP-1;
//                   SUM_MODE 1: mul_reduce_scalar_tile accumulate_in_one_tile -> S = 0) -> add_rsqrt (fp32 input
//                   scale 1/H, eps) -> x w (SFPU, one vector) -> rmsnorm_mul_bcast_scalar_reuse_tiles<NT, clear>(row,
//                   src S, dst 0): the scalar goes DEST -> srcB (MOVD2B), never through L1.
//   VARIANT 2 (R1h) fp32 half sync (4 slots): section 1 = sum -> scalar in S, 3 output tiles in the other slots
//                   (product slots cleared first), the scalar also packed to cb_s; sections 2, 3 = the scalar copied
//                   back from cb_s into S, 3 and 2 output tiles.
//   VARIANT 3 (R2s) the row's sum of squares given (fp32, from the down cores' trailer): per chunk, the sum is filled
//                   into DST[0] (SFPU), add_rsqrt (1/H, eps), x w, rmsnorm bcast over the chunk.
//   VARIANT 4 (R2t) the row's scale w x rsqrt given (batched elsewhere, E2b P0): filled into DST[0], rmsnorm bcast.
//   VARIANT 5 (R2s1) R2s with one tile a rmsnorm call (the scalar kept in slot DCAP-1): works on Bfp8_b rows.
//   VARIANT 6 (R2p) the 32 down-core partials arrive (fp32 row of a trailer tile): FPU sum in DEST, then R2s.
//   G 1: then DEST *= g[e] (mul_reuse_dest DEST_TO_SRCA, g from an L1 table of E experts), as E2/E2b.
//   TF32A: the reduce's DEST -> srcA product moves in the fp32 CB's format (tf32) instead of the row CB's bf16.
//   TF32B: the DEST -> srcB scalar move (MOVD2B) in the fp32 CB's format.
//   ISCALE 1: 1/H applied by add_rsqrt's fp32 input_scale (#57943); 0: as before it, the reduce scaler 1/sqrt(H)
//   (filled into srcB, applied twice).
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/experimental/mul_reduce_scalar.h"
#include "api/compute/experimental/add_rsqrt.h"
#include "api/compute/experimental/rmsnorm.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
// first vector of the tile (holds element [0][0], which the scalar bcast reads) := value
inline void lab_e2c_set(uint32_t bits) { sfpi::dst_reg[0] = sfpi::vFloat(__builtin_bit_cast(float, bits)); }
// first vector *= factor
inline void lab_e2c_mul(uint32_t bits) {
    sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[0]) * sfpi::vFloat(__builtin_bit_cast(float, bits));
}
}  // namespace ckernel::sfpu
#define LAB_SFPU(fn, dst, ...) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, fn, dst, VectorMode::RC_custom, __VA_ARGS__)))
#else
#define LAB_SFPU(fn, dst, ...)
#endif

// mul_reduce_scalar_tile<SUM, fp32, accumulate_in_one_tile=true> with E2's tf32 option (products' sum -> srcA).
template <bool tf32>
ALWI void lab_sum_one(uint32_t icb, uint32_t ocb, uint32_t fp32_cb, uint32_t num_tiles, float scaler) {
    for (uint32_t i = 0; i < num_tiles; i++) {
        UNPACK((llk_unpack_AB(icb, icb, i, i)));
        MATH((llk_math_eltwise_mul_reduce_scalar<DST_ACCUM_MODE, MATH_FIDELITY>(0, icb)));
    }
    if constexpr (tf32) {
        reconfig_data_format_srca(fp32_cb);
    }
    UNPACK((llk_unpack_mul_reduce_scalar_switch_to_reduce()));
    MATH((llk_math_mul_reduce_scalar_reduce_init<DST_ACCUM_MODE, MATH_FIDELITY>()));
    MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(0)));
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_fill_, (APPROX, 2), 0, VectorMode::RC_custom, scaler));
    MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(0)));
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_fill_, (APPROX, 2), 0, VectorMode::RC_custom, 0.0f));
    PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_SCALAR, PackMode::Default>(ocb)));
    MATH((llk_math_mul_reduce_column<MATH_FIDELITY>(0, icb)));
    MATH((llk_math_mul_reduce_scalar<MATH_FIDELITY>()));
    MATH((llk_math_mul_reduce_scalar_clear_dvalid()));
    if constexpr (tf32) {
        reconfig_data_format_srca(icb);
    }
}

// rmsnorm.h's mul_reduce_scalar_chunked_tile<num_tiles, cap>, line for line, plus the tf32 option: srcA switched to
// the fp32 CB's format for each chunk's reduce phase and back to the row's for the next chunk's multiply.
template <uint32_t num_tiles, uint32_t dst_capacity, bool tf32>
ALWI void lab_sum_chunked(uint32_t icb0, uint32_t icb1, uint32_t ocb, uint32_t fp32_cb, float scaler) {
    if constexpr (!tf32) {
        mul_reduce_scalar_chunked_tile<num_tiles, dst_capacity>(icb0, icb1, ocb, scaler);
    } else {
        constexpr uint32_t batch_size = dst_capacity - 1;
        constexpr uint32_t accumulator = batch_size;
        constexpr uint32_t num_batches = (num_tiles + batch_size - 1) / batch_size;
        constexpr uint32_t last_batch_size = num_tiles - (num_batches - 1) * batch_size;
        fill_tile(accumulator, 0.0f);
        for (uint32_t batch = 0; batch < num_batches; ++batch) {
            const uint32_t input_start = batch * batch_size;
            const uint32_t count = batch + 1 < num_batches ? batch_size : last_batch_size;
            if (batch > 0) {
                reconfig_data_format_srca(icb0);
                mul_reduce_scalar_init(icb0, icb1);
            }
            for (uint32_t j = 0; j < count; ++j) {
                MATH((llk_math_rmsnorm_clear_product_tile<dst_capacity, DST_ACCUM_MODE>(j)));
                UNPACK((llk_unpack_AB(icb0, icb1, input_start + j, input_start + j)));
                MATH((llk_math_eltwise_mul_reduce_scalar<DST_ACCUM_MODE, MATH_FIDELITY>(j, icb0)));
            }
            reconfig_data_format_srca(fp32_cb);
            UNPACK((llk_unpack_mul_reduce_scalar_switch_to_reduce()));
            MATH((llk_math_mul_reduce_scalar_reduce_init<DST_ACCUM_MODE, MATH_FIDELITY>()));
            MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(0)));
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_fill_, (APPROX, 2), 0, VectorMode::RC_custom, scaler));
            MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(0)));
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_fill_, (APPROX, 2), 0, VectorMode::RC_custom, 0.0f));
            if (batch == 0) {
                PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_SCALAR, ckernel::PackMode::Default>(ocb)));
            }
            MATH((llk_math_mul_reduce_column<MATH_FIDELITY>(0, icb0)));
            for (uint32_t j = 1; j < count; ++j) {
                MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(j)));
                MATH((llk_math_mul_reduce_column<MATH_FIDELITY>(0, icb0)));
            }
            MATH((llk_math_mul_reduce_scalar<MATH_FIDELITY>()));
            MATH((llk_math_mul_reduce_scalar_clear_dvalid()));
            add_binary_tile<DstRoundingMode::Default, DST_ACCUM_MODE>(accumulator, 0, accumulator);
        }
        reconfig_data_format_srca(icb0);
    }
}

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
    constexpr uint32_t E = get_compile_time_arg_val(9);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(10);
    constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(11);
    constexpr uint32_t G = get_compile_time_arg_val(12);
    constexpr uint32_t DCAP = get_compile_time_arg_val(13);  // tiles a DEST section holds (4 fp32 half, 8 else)
    constexpr uint32_t cb_sc = get_compile_time_arg_val(14);
    constexpr uint32_t SC_ROWS = get_compile_time_arg_val(15);
    constexpr bool TF32B = get_compile_time_arg_val(16) != 0;
    constexpr bool TF32A = get_compile_time_arg_val(17) != 0;
    constexpr uint32_t SUM_MODE = get_compile_time_arg_val(18);  // 0 chunked, 1 one-tile
    constexpr uint32_t SUMCAP = get_compile_time_arg_val(19);
    constexpr bool ISCALE = get_compile_time_arg_val(20) != 0;
    constexpr uint32_t SCALER_BITS = get_compile_time_arg_val(21);  // reduce scaler (1.0, or 1/sqrt(H) if !ISCALE)
    constexpr uint32_t RS_SCALE = ISCALE ? INV_H_BITS : 0x3f800000u;
    constexpr uint32_t CH = NT < DCAP ? NT : DCAP;
    constexpr uint32_t S = SUM_MODE == 0 ? SUMCAP - 1 : 0;  // the scalar's DEST slot (R1)
    constexpr uint32_t O = S == 0 ? 1 : 0;                  // R1h: first output slot (3 outputs next to S)
    const float scaler = __builtin_bit_cast(float, SCALER_BITS);

    compute_kernel_hw_startup(cb_row, cb_w, cb_acc);
    cb_reserve_back(cb_acc, MAXT * NT);
    if constexpr (G) {
        cb_wait_front(cb_g, E * NT);
    }
    if constexpr (VARIANT >= 3) {
        cb_reserve_back(cb_sc, 1);  // (L1-backed: holds the sums / scales already)
        cb_push_back(cb_sc, 1);
        cb_wait_front(cb_sc, 1);
    }
    if constexpr (VARIANT == 6) {
        cb_reserve_back(cb_s, 1);  // (L1-backed: a ones tile)
        cb_push_back(cb_s, 1);
        cb_wait_front(cb_s, 1);
    }

    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t t = r % MAXT;
        const uint32_t seen = r >= MAXT ? 1 : 0;
        const uint32_t gbase = (r % E) * NT;
        cb_wait_front(cb_row, NT);
        cb_wait_front(cb_w, 1);

        const auto g_mul = [&](uint32_t j0, uint32_t nj, uint32_t d0) __attribute__((always_inline)) {
            if constexpr (G) {
                reconfig_data_format_srcb(cb_g);
                if constexpr (TF32B) {
                    reconfig_data_format_srca(cb_acc);
                }
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g);
                for (uint32_t j = 0; j < nj; ++j) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g, gbase + j0 + j, d0 + j);
                }
                reconfig_data_format(cb_row, cb_row);
            }
        };
        const auto pack_out = [&](uint32_t j0, uint32_t nj, uint32_t d0) __attribute__((always_inline)) {
            pack_reconfig_l1_acc(seen);
            for (uint32_t j = 0; j < nj; ++j) {
                pack_tile<true>(d0 + j, cb_acc, t * NT + j0 + j);
            }
        };
        const auto sum_to_scalar = [&](uint32_t w_bits) __attribute__((always_inline)) {
            mul_reduce_scalar_init(cb_row, cb_row);
            if constexpr (SUM_MODE == 0) {
                fill_tile_init();
                add_binary_tile_init();
            }
            tile_regs_acquire();
            if constexpr (SUM_MODE == 0) {
                lab_sum_chunked<NT, SUMCAP, TF32A>(cb_row, cb_row, cb_acc, cb_acc, scaler);
            } else {
                lab_sum_one<TF32A>(cb_row, cb_acc, cb_acc, NT, scaler);
            }
            mul_reduce_scalar_uninit();
            add_rsqrt_tile_init();
            add_rsqrt_tile<false, VectorMode::RC_custom, 1, false, RS_SCALE>(S, EPS_BITS);
            LAB_SFPU(lab_e2c_mul, S, w_bits);
        };

        if constexpr (VARIANT == 0) {
            for (uint32_t j0 = 0; j0 < NT; j0 += CH) {
                if (G || j0 == 0) {
                    reconfig_data_format(cb_row, cb_w);
                    mul_bcast_scalar_init(cb_row, cb_w);
                }
                tile_regs_acquire();
                for (uint32_t j = 0; j < CH; ++j) {
                    mul_tiles_bcast_scalar(cb_row, cb_w, j0 + j, 0, j);
                }
                g_mul(j0, CH, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_out(j0, CH, 0);
                tile_regs_release();
            }
        } else if constexpr (VARIANT == 1) {
            const uint32_t w_bits = read_tile_value(cb_w, 0, 0) << 16;  // (bf16 element 0)
            reconfig_data_format(cb_row, cb_row);
            sum_to_scalar(w_bits);
            if constexpr (TF32B) {
                reconfig_data_format_srcb(cb_acc);
            }
            rmsnorm_mul_bcast_scalar_reuse_tiles_init<NT>(cb_row);
            rmsnorm_mul_bcast_scalar_reuse_tiles<NT, true>(cb_row, 0, S, 0);
            g_mul(0, NT, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_out(0, NT, 0);
            tile_regs_release();
        } else if constexpr (VARIANT == 2) {
            // (R1h: fp32 half sync, DCAP 4, NT 8 = 3 + 3 + 2)
            const uint32_t w_bits = read_tile_value(cb_w, 0, 0) << 16;
            reconfig_data_format(cb_row, cb_row);
            // section 1: sum, scalar in S, outputs 0..2 in slots O..O+2, scalar packed to cb_s
            sum_to_scalar(w_bits);
            if constexpr (TF32B) {
                reconfig_data_format_srcb(cb_acc);
            }
            rmsnorm_mul_bcast_scalar_reuse_tiles_init<3>(cb_row);
            for (uint32_t j = 0; j < 3; ++j) {
                MATH((_llk_math_rmsnorm_clear_product_tile_<4, DST_ACCUM_MODE>(O + j)));
            }
            rmsnorm_mul_bcast_scalar_reuse_tiles<3, false>(cb_row, 0, S, O);
            g_mul(0, 3, O);
            tile_regs_commit();
            cb_reserve_back(cb_s, 1);
            tile_regs_wait();
            pack_reconfig_l1_acc(0);
            pack_tile(S, cb_s);
            pack_out(0, 3, O);
            tile_regs_release();
            cb_push_back(cb_s, 1);
            // sections 2, 3: the scalar back from cb_s into S
            cb_wait_front(cb_s, 1);
            for (uint32_t j0 = 3; j0 < NT; j0 += 3) {
                const uint32_t nj = NT - j0 < 3 ? NT - j0 : 3;
                reconfig_data_format_srca(cb_s);
                copy_init(cb_s);
                tile_regs_acquire();
                copy_tile(cb_s, 0, S);
                reconfig_data_format_srca(cb_row);
                if constexpr (TF32B) {
                    reconfig_data_format_srcb(cb_acc);
                }
                if (nj == 3) {
                    rmsnorm_mul_bcast_scalar_reuse_tiles_init<3>(cb_row);
                    rmsnorm_mul_bcast_scalar_reuse_tiles<3, false>(cb_row, j0, S, O);
                } else {
                    rmsnorm_mul_bcast_scalar_reuse_tiles_init<2>(cb_row);
                    rmsnorm_mul_bcast_scalar_reuse_tiles<2, false>(cb_row, j0, S, O);
                }
                g_mul(j0, nj, O);
                tile_regs_commit();
                tile_regs_wait();
                pack_out(j0, nj, O);
                tile_regs_release();
            }
            cb_pop_front(cb_s, 1);
        } else if constexpr (VARIANT == 3 || VARIANT == 4) {
            const uint32_t w_bits = read_tile_value(cb_w, 0, 0) << 16;
            const uint32_t q = r % SC_ROWS;  // row q's value: tile q / 32, row q % 32, column 0 (fp32 words)
            const uint32_t qr = q % 32;
            const uint32_t v_bits = read_tile_value(cb_sc, q / 32, (qr >= 16 ? 512 : 0) + (qr % 16) * 16);
            reconfig_data_format(cb_row, cb_row);
            add_rsqrt_tile_init();  // (also the SFPU setup for the lab fill in VARIANT 4)
            for (uint32_t j0 = 0; j0 < NT; j0 += CH) {
                tile_regs_acquire();
                LAB_SFPU(lab_e2c_set, 0, v_bits);
                if constexpr (VARIANT == 3) {
                    add_rsqrt_tile<false, VectorMode::RC_custom, 1, false, RS_SCALE>(0, EPS_BITS);
                    LAB_SFPU(lab_e2c_mul, 0, w_bits);
                }
                if constexpr (TF32B) {
                    reconfig_data_format_srcb(cb_acc);
                }
                if (G || j0 == 0) {
                    rmsnorm_mul_bcast_scalar_reuse_tiles_init<CH>(cb_row);
                }
                rmsnorm_mul_bcast_scalar_reuse_tiles<CH, true>(cb_row, j0, 0, 0);
                g_mul(j0, CH, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_out(j0, CH, 0);
                tile_regs_release();
            }
        } else if constexpr (VARIANT == 6) {
            // R2p: the trailer's 32 down-core partials (fp32, row 0 of tile q of cb_sc) summed on the FPU in DEST
            // (mul_reduce_scalar of the partials tile x a ones tile, cb_s holds ones), then as R2s. Per chunk.
            const uint32_t w_bits = read_tile_value(cb_w, 0, 0) << 16;
            const uint32_t q = r % SC_ROWS;
            for (uint32_t j0 = 0; j0 < NT; j0 += CH) {
                reconfig_data_format(cb_sc, cb_s);
                mul_reduce_scalar_init(cb_sc, cb_s);
                tile_regs_acquire();
                UNPACK((llk_unpack_AB(cb_sc, cb_s, q, 0)));
                MATH((llk_math_eltwise_mul_reduce_scalar<DST_ACCUM_MODE, MATH_FIDELITY>(0, cb_sc)));
                UNPACK((llk_unpack_mul_reduce_scalar_switch_to_reduce()));
                MATH((llk_math_mul_reduce_scalar_reduce_init<DST_ACCUM_MODE, MATH_FIDELITY>()));
                MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(0)));
                MATH(SFPU_UNARY_CALL(
                    DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_fill_, (APPROX, 2), 0, VectorMode::RC_custom, 1.0f));
                MATH((llk_math_mul_reduce_scalar_move_dest_to_src<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(0)));
                MATH(SFPU_UNARY_CALL(
                    DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_fill_, (APPROX, 2), 0, VectorMode::RC_custom, 0.0f));
                PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_SCALAR, PackMode::Default>(cb_acc)));
                MATH((llk_math_mul_reduce_column<MATH_FIDELITY>(0, cb_sc)));
                MATH((llk_math_mul_reduce_scalar<MATH_FIDELITY>()));
                MATH((llk_math_mul_reduce_scalar_clear_dvalid()));
                mul_reduce_scalar_uninit();
                add_rsqrt_tile_init();
                add_rsqrt_tile<false, VectorMode::RC_custom, 1, false, RS_SCALE>(0, EPS_BITS);
                LAB_SFPU(lab_e2c_mul, 0, w_bits);
                reconfig_data_format(cb_row, TF32B ? cb_acc : cb_row);
                rmsnorm_mul_bcast_scalar_reuse_tiles_init<CH>(cb_row);
                rmsnorm_mul_bcast_scalar_reuse_tiles<CH, true>(cb_row, j0, 0, 0);
                g_mul(j0, CH, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_out(j0, CH, 0);
                tile_regs_release();
            }
        } else if constexpr (VARIANT == 5) {
            // R2s with one tile a rmsnorm call: the scalar stays in slot DCAP-1, DCAP-1 outputs a section
            constexpr uint32_t SL = DCAP - 1;
            const uint32_t w_bits = read_tile_value(cb_w, 0, 0) << 16;
            const uint32_t q = r % SC_ROWS;
            const uint32_t qr = q % 32;
            const uint32_t v_bits = read_tile_value(cb_sc, q / 32, (qr >= 16 ? 512 : 0) + (qr % 16) * 16);
            reconfig_data_format(cb_row, cb_row);
            add_rsqrt_tile_init();
            for (uint32_t j0 = 0; j0 < NT; j0 += SL) {
                const uint32_t nj = NT - j0 < SL ? NT - j0 : SL;
                tile_regs_acquire();
                LAB_SFPU(lab_e2c_set, SL, v_bits);
                add_rsqrt_tile<false, VectorMode::RC_custom, 1, false, RS_SCALE>(SL, EPS_BITS);
                LAB_SFPU(lab_e2c_mul, SL, w_bits);
                if constexpr (TF32B) {
                    reconfig_data_format_srcb(cb_acc);
                }
                if (G || j0 == 0) {
                    rmsnorm_mul_bcast_scalar_reuse_tiles_init<1>(cb_row);
                }
                for (uint32_t j = 0; j < nj; ++j) {
                    rmsnorm_mul_bcast_scalar_reuse_tiles<1, false>(cb_row, j0 + j, SL, j);
                }
                g_mul(j0, nj, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_out(j0, nj, 0);
                tile_regs_release();
            }
        }
        cb_pop_front(cb_row, NT);
        cb_pop_front(cb_w, 1);
    }
    pack_reconfig_l1_acc(0);
    cb_push_back(cb_acc, MAXT * NT);
}
