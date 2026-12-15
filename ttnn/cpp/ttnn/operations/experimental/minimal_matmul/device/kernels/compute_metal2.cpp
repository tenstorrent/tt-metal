// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 fork of compute.cpp. Bound by MinimalMatmulDeviceOperation::ProgramFactory; the legacy
// original beside it still serves the fused-CCL emitter (minimal_matmul_factory_helper_common).

#include "api/compute/compute_kernel_api.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/dfb_binding_token.h"
#include "experimental/kernel_args.h"

#ifdef FUSE_SILU_LUT
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void silu_lut_init() {
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.94287109f, 0.59912109f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.17419434f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.28710938f, 0.11773682f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.48193359f, 0.73193359f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.03102112f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.90576172f, 1.0f);
}

template <int ITERATIONS = 8, bool is_fp32_dest_acc_en = false>
inline void calculate_sfpu_silu_lut() {
    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat hx = sfpi::dst_reg[0] * 0.5f;
        sfpi::vFloat t = sfpi::lut(hx, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain);
        sfpi::vFloat res = (t + 1.0f) * hx;
        if constexpr (!is_fp32_dest_acc_en) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = res;
        sfpi::dst_reg++;
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
    sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
    sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
    sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
    sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
    sfpi::l_reg[sfpi::LRegs::LReg6] = i45;
}
}  // namespace ckernel::sfpu
#endif
#endif

void copy_and_pack_block(
    DFBBindingToken in_dfb, DFBBindingToken out_dfb, uint32_t M_block_tiles, uint32_t N_block_tiles) {
    DataflowBuffer dfb_out(out_dfb);
    reconfig_data_format_srca(in_dfb);
    pack_reconfig_data_format(out_dfb);
    copy_init(in_dfb);
    constexpr uint32_t MAX_TILES = DST_ACCUM_MODE ? 4 : 8;

    for (uint32_t m = 0; m < M_block_tiles; m++) {
        const uint32_t row_base = m * N_block_tiles;
        for (uint32_t n = 0; n < N_block_tiles; n += MAX_TILES) {
            const uint32_t cnt = (n + MAX_TILES <= N_block_tiles) ? MAX_TILES : (N_block_tiles - n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < cnt; j++) {
                uint32_t fused_act_dst_id = j;
                copy_tile(in_dfb, row_base + n + j, fused_act_dst_id);
#ifdef FUSE_SILU_LUT
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ::ckernel::sfpu::calculate_sfpu_silu_lut<8, DST_ACCUM_MODE>, fused_act_dst_id, VectorMode::RC)));
#elif defined(SFPU_OP_INIT_ACTIVATION)
                SFPU_OP_FUNC_ACTIVATION
#endif
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; j++) {
                pack_tile(j, out_dfb);
            }
            tile_regs_release();
        }
        dfb_out.push_back(N_block_tiles);
    }
}

#ifdef FUSE_SWIGLU
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void swiglu_lut_init() {
    // 6-entry SFPLUTFP32 FP16 minimax table for tanh(u) on TABLE1 breakpoints |u| = 0.5, 1.0, 1.5, 2.0, 3.0.
    // With u = 0.5*g, breakpoints are |g| = 1, 2, 3, 4, 6 and silu(g) = u * (tanh(u) + 1.0f).
    // Max sigmoid error = 0.00585 across (-inf, +inf).
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.94287109f, 0.59912109f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.17419434f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.28710938f, 0.11773682f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.48193359f, 0.73193359f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.03102112f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.90576172f, 1.0f);
}

template <int ITERATIONS = 8, bool is_fp32_dest_acc_en = false>
inline void calculate_sfpu_swiglu(
    const std::uint32_t dst_gate, const std::uint32_t dst_up, const std::uint32_t dst_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat hx = sfpi::dst_reg[dst_gate * dst_tile_size_sfpi] * 0.5f;
        sfpi::vFloat t = sfpi::lut(hx, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain);
        t = (t + 1.0f) * hx;
        sfpi::vFloat u = sfpi::dst_reg[dst_up * dst_tile_size_sfpi];
        sfpi::vFloat res = t * u;
        if constexpr (!is_fp32_dest_acc_en) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[dst_out * dst_tile_size_sfpi] = res;
        sfpi::dst_reg++;
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
    sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
    sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
    sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
    sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
    sfpi::l_reg[sfpi::LRegs::LReg6] = i45;
}
}  // namespace ckernel::sfpu
#endif

// Fused SwiGLU output stage: single-pass 1-cycle SFPLUTFP32 swiglu(gate, up) = (0.5*g)*(tanh(0.5*g)+1)*up
void swiglu_block(
    DFBBindingToken in_dfb,
#ifdef FUSE_BIAS
    DFBBindingToken bias_dfb,
#endif
    DFBBindingToken out_dfb,
    uint32_t M_block_tiles,
    uint32_t N_block_tiles) {
    DataflowBuffer dfb_out(out_dfb);
#ifdef FUSE_BIAS
    reconfig_data_format(in_dfb, bias_dfb);
    add_bcast_rows_init(in_dfb, bias_dfb);
#else
    reconfig_data_format_srca(in_dfb);
    copy_init(in_dfb);
#endif
    pack_reconfig_data_format(out_dfb);
    mul_binary_tile_init();
    MATH((::ckernel::sfpu::swiglu_lut_init()));

    constexpr uint32_t MAX_PAIRS = DST_ACCUM_MODE ? 2 : 4;
    const uint32_t out_N_block_tiles = N_block_tiles >> 1;

    for (uint32_t m = 0; m < M_block_tiles; m++) {
        const uint32_t row_base = m * N_block_tiles;
        for (uint32_t p = 0; p < out_N_block_tiles; p += MAX_PAIRS) {
            const uint32_t cnt = (p + MAX_PAIRS <= out_N_block_tiles) ? MAX_PAIRS : (out_N_block_tiles - p);

            tile_regs_acquire();
#ifdef FUSE_BIAS
            for (uint32_t j = 0; j < cnt; j++) {
                const uint32_t gate_n = (p + j) << 1;
                const uint32_t gate_tile_id = row_base + gate_n;
                add_tiles_bcast<BroadcastType::ROW>(in_dfb, bias_dfb, gate_tile_id, gate_n, j);
                add_tiles_bcast<BroadcastType::ROW>(in_dfb, bias_dfb, gate_tile_id + 1, gate_n + 1, cnt + j);
            }
#else
            for (uint32_t j = 0; j < cnt; j++) {
                const uint32_t gate_tile_id = row_base + ((p + j) << 1);
                copy_tile(in_dfb, gate_tile_id, j);
                copy_tile(in_dfb, gate_tile_id + 1, cnt + j);
            }
#endif
            for (uint32_t j = 0; j < cnt; j++) {
                MATH((_llk_math_eltwise_binary_sfpu_params_(
                    ::ckernel::sfpu::calculate_sfpu_swiglu<8, DST_ACCUM_MODE>,
                    j,
                    cnt + j,
                    j,
                    VectorMode::RC)));
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; j++) {
                pack_tile(j, out_dfb);
            }
            tile_regs_release();
        }
        dfb_out.push_back(out_N_block_tiles);
    }
}
#endif  // FUSE_SWIGLU

void add_bias_block(
    DFBBindingToken in_dfb,
    DFBBindingToken bias_dfb,
    DFBBindingToken out_dfb,
    uint32_t M_block_tiles,
    uint32_t N_block_tiles) {
    DataflowBuffer dfb_out(out_dfb);
    reconfig_data_format(in_dfb, bias_dfb);
    pack_reconfig_data_format(out_dfb);
    add_bcast_rows_init(in_dfb, bias_dfb);
    constexpr uint32_t MAX_TILES = DST_ACCUM_MODE ? 4 : 8;

    if (N_block_tiles == 1) {
        for (uint32_t m = 0; m < M_block_tiles; m += MAX_TILES) {
            const uint32_t cnt = (m + MAX_TILES <= M_block_tiles) ? MAX_TILES : (M_block_tiles - m);
            tile_regs_acquire();
            for (uint32_t j = 0; j < cnt; j++) {
                uint32_t fused_act_dst_id = j;
                add_tiles_bcast<BroadcastType::ROW>(in_dfb, bias_dfb, m + j, 0, fused_act_dst_id);
#ifdef FUSE_SILU_LUT
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ::ckernel::sfpu::calculate_sfpu_silu_lut<8, DST_ACCUM_MODE>, fused_act_dst_id, VectorMode::RC)));
#elif defined(SFPU_OP_INIT_ACTIVATION)
                SFPU_OP_FUNC_ACTIVATION
#endif
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; j++) {
                pack_tile(j, out_dfb);
            }
            tile_regs_release();
            dfb_out.push_back(cnt);
        }
        return;
    }

    for (uint32_t m = 0; m < M_block_tiles; m++) {
        const uint32_t row_base = m * N_block_tiles;
        for (uint32_t n = 0; n < N_block_tiles; n += MAX_TILES) {
            const uint32_t cnt = (n + MAX_TILES <= N_block_tiles) ? MAX_TILES : (N_block_tiles - n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < cnt; j++) {
                uint32_t fused_act_dst_id = j;
                add_tiles_bcast<BroadcastType::ROW>(in_dfb, bias_dfb, row_base + n + j, n + j, fused_act_dst_id);
#ifdef FUSE_SILU_LUT
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ::ckernel::sfpu::calculate_sfpu_silu_lut<8, DST_ACCUM_MODE>, fused_act_dst_id, VectorMode::RC)));
#elif defined(SFPU_OP_INIT_ACTIVATION)
                SFPU_OP_FUNC_ACTIVATION
#endif
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; j++) {
                pack_tile(j, out_dfb);
            }
            tile_regs_release();
        }
        dfb_out.push_back(N_block_tiles);
    }
}

#ifdef FUSE_RMSNORM
ALWI void mul_init_hifi2(uint32_t icb0, uint32_t icb1, bool acc_to_dest = true) {
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(
        icb0, icb1, acc_to_dest)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(icb0, icb1, Transpose::None)));
}
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mul_tiles_hifi2(uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst) {
    UNPACK((llk_unpack_AB(icb0, icb1, itile0, itile1)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          is_fp32_dest_acc_en,
          MathFidelity::HiFi2,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
}
template <EltwiseBinaryReuseDestType reuse_dest>
ALWI void mul_reuse_dest_init_hifi2(uint32_t icb0) {
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, reuse_dest>(false, false, icb0)));
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2, reuse_dest>(
        icb0, icb0, false /* acc_to_dest */)));
}
template <EltwiseBinaryReuseDestType reuse_dest, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mul_reuse_dest_tiles_hifi2(uint32_t in_cb_id, uint32_t in_tile_index, uint32_t dst_tile_index) {
    UNPACK((llk_unpack_A<BroadcastType::NONE, true, reuse_dest>(in_cb_id, in_tile_index)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          is_fp32_dest_acc_en,
          MathFidelity::HiFi2,
          reuse_dest>(in_cb_id, in_cb_id, dst_tile_index, true /* clear_fp32_dst_acc */)));
}

void fused_epilogue_rmsnorm_block(
    DFBBindingToken intermediate_dfb,
#ifdef FUSE_BIAS
    DFBBindingToken bias_dfb,
#endif
#ifdef FUSE_RESIDUAL
    DFBBindingToken residual_dfb,
#endif
    DFBBindingToken out_dfb,
    DFBBindingToken norm_w_dfb,
    DFBBindingToken ones_dfb,
    DFBBindingToken sq_dfb,
    DFBBindingToken psq_dfb,
    DFBBindingToken psq_gather_dfb,
    DFBBindingToken inv_tx_dfb,
    DFBBindingToken inv_dfb,
    DFBBindingToken h_out_dfb,
    uint32_t M_block_tiles,
    uint32_t N_block_tiles,
    uint32_t rms_col_idx,
    uint32_t rms_col_cores,
    uint32_t rms_inv_d_u32,
    uint32_t rms_eps_u32) {
    const uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;
    constexpr uint32_t MAX_DST = DST_ACCUM_MODE ? 4u : 8u;
    DataflowBuffer dfb_intermediate(intermediate_dfb);
#ifdef FUSE_BIAS
    DataflowBuffer dfb_bias(bias_dfb);
    dfb_bias.wait_front(N_block_tiles);
#endif
#ifdef FUSE_RESIDUAL
    DataflowBuffer dfb_residual(residual_dfb);
#endif
    DataflowBuffer dfb_out(out_dfb);
    DataflowBuffer dfb_sq(sq_dfb);
    DataflowBuffer dfb_psq(psq_dfb);
    DataflowBuffer dfb_psq_gather(psq_gather_dfb);
    DataflowBuffer dfb_inv_tx(inv_tx_dfb);
    DataflowBuffer dfb_inv(inv_dfb);
    DataflowBuffer dfb_h_out(h_out_dfb);

    dfb_intermediate.wait_front(out_block_num_tiles);
    dfb_out.reserve_back(out_block_num_tiles);
    pack_reconfig_data_format(out_dfb);

    // Phase 1: compute x_new = intermediate [+ bias] [+ residual] -> BOTH out_dfb and intermediate_dfb (in-place FIFO).
    for (uint32_t m = 0; m < M_block_tiles; m++) {
#ifdef FUSE_RESIDUAL
        dfb_residual.wait_front(N_block_tiles);
#endif
        tile_regs_acquire();
#if defined(FUSE_BIAS) && defined(FUSE_RESIDUAL)
        reconfig_data_format(intermediate_dfb, bias_dfb);
        add_bcast_rows_init(intermediate_dfb, bias_dfb);
        for (uint32_t j = 0; j < N_block_tiles; j++) {
            add_tiles_bcast<BroadcastType::ROW>(intermediate_dfb, bias_dfb, j, j, j);
        }
        reconfig_data_format_srca(residual_dfb);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(residual_dfb);
        for (uint32_t j = 0; j < N_block_tiles; j++) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(residual_dfb, j, j);
        }
#elif defined(FUSE_BIAS)
        reconfig_data_format(intermediate_dfb, bias_dfb);
        add_bcast_rows_init(intermediate_dfb, bias_dfb);
        for (uint32_t j = 0; j < N_block_tiles; j++) {
            add_tiles_bcast<BroadcastType::ROW>(intermediate_dfb, bias_dfb, j, j, j);
        }
#elif defined(FUSE_RESIDUAL)
        reconfig_data_format(intermediate_dfb, residual_dfb);
        add_init(intermediate_dfb, residual_dfb);
        for (uint32_t j = 0; j < N_block_tiles; j++) {
            add_tiles(intermediate_dfb, residual_dfb, j, j, j);
        }
#else
        reconfig_data_format_srca(intermediate_dfb);
        copy_init(intermediate_dfb);
        for (uint32_t j = 0; j < N_block_tiles; j++) {
            copy_tile(intermediate_dfb, j, j);
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        dfb_intermediate.pop_front(N_block_tiles);
        dfb_intermediate.reserve_back(N_block_tiles);
        for (uint32_t j = 0; j < N_block_tiles; j++) {
            pack_tile(j, out_dfb);
            pack_tile(j, intermediate_dfb);
        }
        tile_regs_release();
        dfb_intermediate.push_back(N_block_tiles);
#ifdef FUSE_RESIDUAL
        dfb_residual.pop_front(N_block_tiles);
#endif
    }
    dfb_out.push_back(out_block_num_tiles);
#ifdef FUSE_BIAS
    dfb_bias.pop_front(N_block_tiles);
#endif

    // Phase 2: partial sum-of-squares across our N_block_tiles -> dfb_psq[M_block_tiles] (batched MAX_DST rows!)
    dfb_intermediate.wait_front(out_block_num_tiles);
    dfb_psq.reserve_back(M_block_tiles);
    reconfig_data_format(intermediate_dfb, intermediate_dfb);
    mul_init_hifi2(intermediate_dfb, intermediate_dfb, true);
    for (uint32_t m0 = 0; m0 < M_block_tiles; m0 += MAX_DST) {
        const uint32_t cnt = (m0 + MAX_DST <= M_block_tiles) ? MAX_DST : (M_block_tiles - m0);
        tile_regs_acquire();
        for (uint32_t r = 0; r < cnt; r++) {
            const uint32_t row_base = (m0 + r) * N_block_tiles;
            for (uint32_t j = 0; j < N_block_tiles; j++) {
                mul_tiles_hifi2(intermediate_dfb, intermediate_dfb, row_base + j, row_base + j, r);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t r = 0; r < cnt; r++) {
            pack_tile(r, psq_dfb);
        }
        tile_regs_release();
    }
    dfb_psq.push_back(M_block_tiles);

    // Phase 3 (root core_y==0 only): sum all col_cores partial_sq -> exact inv_rms[M_block_tiles] -> dfb_inv_tx
    if (rms_col_idx == 0u) {
        dfb_psq_gather.wait_front(rms_col_cores * M_block_tiles);
        dfb_inv_tx.reserve_back(M_block_tiles);
        for (uint32_t m0 = 0; m0 < M_block_tiles; m0 += MAX_DST) {
            const uint32_t cnt = (m0 + MAX_DST <= M_block_tiles) ? MAX_DST : (M_block_tiles - m0);
            dfb_sq.reserve_back(cnt);
            reconfig_data_format(psq_gather_dfb, ones_dfb);
            mul_init(psq_gather_dfb, ones_dfb, true);
            tile_regs_acquire();
            for (uint32_t r = 0; r < cnt; r++) {
                const uint32_t m = m0 + r;
                for (uint32_t cy = 0; cy < rms_col_cores; cy++) {
                    mul_tiles(psq_gather_dfb, ones_dfb, cy * M_block_tiles + m, 0, r);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t r = 0; r < cnt; r++) {
                pack_tile(r, sq_dfb);
            }
            tile_regs_release();
            dfb_sq.push_back(cnt);

            dfb_sq.wait_front(cnt);
            reconfig_data_format(sq_dfb, ones_dfb);
            matmul_init(sq_dfb, ones_dfb);
            tile_regs_acquire();
            for (uint32_t r = 0; r < cnt; r++) {
                matmul_tiles(sq_dfb, ones_dfb, r, 0, r);
            }
            binop_with_scalar_tile_init();
            for (uint32_t r = 0; r < cnt; r++) {
                mul_unary_tile(r, rms_inv_d_u32);
                add_unary_tile(r, rms_eps_u32);
            }
            rsqrt_tile_init<false>();
            for (uint32_t r = 0; r < cnt; r++) {
                rsqrt_tile<false>(r);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t r = 0; r < cnt; r++) {
                pack_tile(r, inv_tx_dfb);
            }
            tile_regs_release();
            dfb_sq.pop_front(cnt);
        }
        dfb_psq_gather.pop_front(rms_col_cores * M_block_tiles);
        dfb_inv_tx.push_back(M_block_tiles);
    }

    // Phase 4 (ALL cores): wait for broadcast inv_rms -> h_norm = (x_new * inv_rms) * norm_w -> BFP8 h_out!
    dfb_inv.wait_front(M_block_tiles);
    dfb_h_out.reserve_back(out_block_num_tiles);
    pack_reconfig_data_format(h_out_dfb);
    const uint32_t rows_per_acq = (MAX_DST >= 2u * N_block_tiles) ? (MAX_DST / N_block_tiles) : 1u;
    for (uint32_t m0 = 0; m0 < M_block_tiles; m0 += rows_per_acq) {
        const uint32_t rcnt = (m0 + rows_per_acq <= M_block_tiles) ? rows_per_acq : (M_block_tiles - m0);
        tile_regs_acquire();
        reconfig_data_format(intermediate_dfb, inv_dfb);
        mul_init_hifi2(intermediate_dfb, inv_dfb);
        for (uint32_t r = 0; r < rcnt; r++) {
            const uint32_t m = m0 + r;
            const uint32_t row_base = m * N_block_tiles;
            const uint32_t dst_base = r * N_block_tiles;
            for (uint32_t j = 0; j < N_block_tiles; j++) {
                mul_tiles_hifi2(intermediate_dfb, inv_dfb, row_base + j, m, dst_base + j);
            }
        }
        mul_reuse_dest_init_hifi2<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(norm_w_dfb);
        for (uint32_t r = 0; r < rcnt; r++) {
            const uint32_t dst_base = r * N_block_tiles;
            for (uint32_t j = 0; j < N_block_tiles; j++) {
                mul_reuse_dest_tiles_hifi2<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(norm_w_dfb, j, dst_base + j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < rcnt * N_block_tiles; t++) {
            pack_tile(t, h_out_dfb);
        }
        tile_regs_release();
    }
    dfb_h_out.push_back(out_block_num_tiles);
    dfb_inv.pop_front(M_block_tiles);
    dfb_intermediate.pop_front(out_block_num_tiles);
}
#endif  // FUSE_RMSNORM

#ifdef FUSE_RESIDUAL
void add_bias_and_residual_block(
    DFBBindingToken intermediate_dfb,
#ifdef FUSE_BIAS
    DFBBindingToken bias_dfb,
#endif
    DFBBindingToken residual_dfb,
    DFBBindingToken out_dfb,
    uint32_t M_block_tiles,
    uint32_t N_block_tiles) {
    const uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;
    DataflowBuffer dfb_intermediate(intermediate_dfb);
#ifdef FUSE_BIAS
    DataflowBuffer dfb_bias(bias_dfb);
    dfb_bias.wait_front(N_block_tiles);
#endif
    DataflowBuffer dfb_residual(residual_dfb);
    DataflowBuffer dfb_out(out_dfb);

    dfb_intermediate.wait_front(out_block_num_tiles);
    pack_reconfig_data_format(out_dfb);

#ifdef FUSE_BIAS
    // Pure FPU bias + residual addition (batched up to 2 rows = 8 tiles/acquire via RES_ROWS_PER_BATCH, zero SFPU!)
    constexpr uint32_t MAX_TILES = DST_ACCUM_MODE ? 4 : 8;
#ifdef RES_ROWS_PER_BATCH
    constexpr uint32_t RPB = RES_ROWS_PER_BATCH;
    for (uint32_t m = 0; m < M_block_tiles; m += RPB) {
        const uint32_t rcnt = (m + RPB <= M_block_tiles) ? RPB : (M_block_tiles - m);
        const uint32_t batch_tiles = rcnt * N_block_tiles;
        dfb_residual.wait_front(batch_tiles);
        tile_regs_acquire();
        reconfig_data_format(intermediate_dfb, bias_dfb);
        add_bcast_rows_init(intermediate_dfb, bias_dfb);
        for (uint32_t r = 0; r < rcnt; ++r) {
            const uint32_t row_base = (m + r) * N_block_tiles;
            const uint32_t dst_base = r * N_block_tiles;
            for (uint32_t j = 0; j < N_block_tiles; ++j) {
                add_tiles_bcast<BroadcastType::ROW>(intermediate_dfb, bias_dfb, row_base + j, j, dst_base + j);
            }
        }
        reconfig_data_format(residual_dfb, residual_dfb);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(residual_dfb);
        for (uint32_t t = 0; t < batch_tiles; ++t) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(residual_dfb, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < batch_tiles; ++t) {
            pack_tile(t, out_dfb);
        }
        tile_regs_release();
        dfb_residual.pop_front(batch_tiles);
        dfb_out.push_back(batch_tiles);
    }
#else
    for (uint32_t m = 0; m < M_block_tiles; m++) {
        dfb_residual.wait_front(N_block_tiles);
        const uint32_t row_base = m * N_block_tiles;
        for (uint32_t n = 0; n < N_block_tiles; n += MAX_TILES) {
            const uint32_t cnt = (n + MAX_TILES <= N_block_tiles) ? MAX_TILES : (N_block_tiles - n);
            tile_regs_acquire();
            reconfig_data_format(intermediate_dfb, bias_dfb);
            add_bcast_rows_init(intermediate_dfb, bias_dfb);
            for (uint32_t j = 0; j < cnt; j++) {
                add_tiles_bcast<BroadcastType::ROW>(intermediate_dfb, bias_dfb, row_base + n + j, n + j, j);
            }
            reconfig_data_format(residual_dfb, residual_dfb);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(residual_dfb);
            for (uint32_t j = 0; j < cnt; j++) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(residual_dfb, n + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; j++) {
                pack_tile(j, out_dfb);
            }
            tile_regs_release();
        }
        dfb_residual.pop_front(N_block_tiles);
        dfb_out.push_back(N_block_tiles);
    }
#endif
    dfb_bias.pop_front(N_block_tiles);
#else
    constexpr uint32_t MAX_TILES = DST_ACCUM_MODE ? 4 : 8;
    reconfig_data_format(intermediate_dfb, residual_dfb);
    add_init(intermediate_dfb, residual_dfb);
#ifdef RES_ROWS_PER_BATCH
    constexpr uint32_t RPB = RES_ROWS_PER_BATCH;
    for (uint32_t m = 0; m < M_block_tiles; m += RPB) {
        const uint32_t rcnt = (m + RPB <= M_block_tiles) ? RPB : (M_block_tiles - m);
        const uint32_t batch_tiles = rcnt * N_block_tiles;
        dfb_residual.wait_front(batch_tiles);
        const uint32_t base = m * N_block_tiles;
        tile_regs_acquire();
        for (uint32_t t = 0; t < batch_tiles; ++t) {
            add_tiles(intermediate_dfb, residual_dfb, base + t, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < batch_tiles; ++t) {
            pack_tile(t, out_dfb);
        }
        tile_regs_release();
        dfb_residual.pop_front(batch_tiles);
        dfb_out.push_back(batch_tiles);
    }
#else
    for (uint32_t m = 0; m < M_block_tiles; m++) {
        dfb_residual.wait_front(N_block_tiles);
        const uint32_t row_base = m * N_block_tiles;
        for (uint32_t n = 0; n < N_block_tiles; n += MAX_TILES) {
            const uint32_t cnt = (n + MAX_TILES <= N_block_tiles) ? MAX_TILES : (N_block_tiles - n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < cnt; j++) {
                add_tiles(intermediate_dfb, residual_dfb, row_base + n + j, n + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cnt; j++) {
                pack_tile(j, out_dfb);
            }
            tile_regs_release();
        }
        dfb_residual.pop_front(N_block_tiles);
        dfb_out.push_back(N_block_tiles);
    }
#endif
#endif
    dfb_intermediate.pop_front(out_block_num_tiles);
}
#endif  // FUSE_RESIDUAL

void add_bias_and_addcmul_block(
    DFBBindingToken intermediate_dfb,
#ifdef FUSE_BIAS
    DFBBindingToken bias_dfb,
#endif
    DFBBindingToken ternary_a_dfb,
    DFBBindingToken ternary_b_dfb,
    uint32_t scalar_value,
    DFBBindingToken out_dfb,
    uint32_t M_block_tiles,
    uint32_t N_block_tiles,
    uint32_t broadcast_ternary_b) {
    // Note: unary_bcast_tile does not work with fp32_acc_to_dest=True.
    // As a workaround, we perform addcmul through multiple LLKs calls (mul_tiles, mul_unary_tile, add_tiles_bcast).

    const uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;

    DataflowBuffer dfb_intermediate(intermediate_dfb);
#ifdef FUSE_BIAS
    DataflowBuffer dfb_bias(bias_dfb);
#endif
    DataflowBuffer dfb_ternary_a(ternary_a_dfb);
    DataflowBuffer dfb_ternary_b(ternary_b_dfb);
    DataflowBuffer dfb_out(out_dfb);

    constexpr uint32_t DST_ID = 0;
#ifdef FUSE_BIAS
    // ============================================
    // STEP 1: Add bias block
    // Read from intermediate_dfb and write back to intermediate_dfb
    // ============================================

    reconfig_data_format(intermediate_dfb, bias_dfb);
    pack_reconfig_data_format(intermediate_dfb);
    add_bcast_rows_init(intermediate_dfb, bias_dfb);

    // Wait for ALL input data ONCE at the beginning
    dfb_bias.wait_front(N_block_tiles);

    // Unpacker waits for intermediate_dfb to be ready
    dfb_intermediate.wait_front(out_block_num_tiles);

    for (uint32_t m = 0; m < M_block_tiles; m++) {
        for (uint32_t n = 0; n < N_block_tiles; n++) {
            uint32_t tile_id = m * N_block_tiles + n;

            tile_regs_acquire();
            add_tiles_bcast<BroadcastType::ROW>(intermediate_dfb, bias_dfb, tile_id, n, DST_ID);

            tile_regs_commit();
            tile_regs_wait();
            pack_tile(DST_ID, intermediate_dfb);
            tile_regs_release();
        }
    }

    // Pop input and push output ONCE at the end
    dfb_bias.pop_front(N_block_tiles);

    dfb_intermediate.pop_front(out_block_num_tiles);

    // Restore intermediate_dfb to ready (+ sync packer/unpacker)
    dfb_intermediate.reserve_back(out_block_num_tiles);
    dfb_intermediate.push_back(out_block_num_tiles);
#endif  // FUSE_BIAS

    // ============================================
    // STEP 2: Multiply by ternary_b and scalar
    // Read from intermediate_dfb and write back to intermediate_dfb
    // broadcast_ternary_b: 1 = single row broadcast, 0 = row-by-row streaming
    // ============================================

    dfb_intermediate.wait_front(out_block_num_tiles);

    uint32_t tile_id = 0;

    if (broadcast_ternary_b) {
        // === BROADCAST: single row, wait/pop once ===
        dfb_ternary_b.wait_front(N_block_tiles);

        reconfig_data_format(intermediate_dfb, ternary_b_dfb);
        pack_reconfig_data_format(intermediate_dfb);
#ifndef TERNARY_B_IS_FLOAT32
        mul_bcast_rows_init(intermediate_dfb, ternary_b_dfb);
#else
        // Full re-arm (hw_configure + pack_dest/math_pack_sync), matching the pre-cleanup
        // 2-arg unary_bcast_init(ternary_b_dfb, intermediate_dfb); this runs after matmul_blocks
        // regardless of FUSE_BIAS, so a plain reconfig would drop the MATH<->PACK DST re-arm.
        // TODO(#52395): compute_kernel_hw_startup is a call-once API; this mid-kernel re-init (preserving the
        // pre-cleanup full-init behaviour) should become a targeted DST re-arm.
        compute_kernel_hw_startup(ternary_b_dfb, intermediate_dfb);
        unary_bcast_init<BroadcastType::ROW>(ternary_b_dfb);
#endif  // TERNARY_B_IS_FLOAT32

        binop_with_scalar_tile_init();

        tile_id = 0;
        for (uint32_t m = 0; m < M_block_tiles; m++) {
            for (uint32_t n = 0; n < N_block_tiles; n++) {
                tile_regs_acquire();

#ifndef TERNARY_B_IS_FLOAT32
                mul_tiles_bcast<BroadcastType::ROW>(intermediate_dfb, ternary_b_dfb, tile_id, n, DST_ID);
#else
                constexpr uint32_t TERNARY_B_DST_ID = 1;
                // TODO(#52395): compute_kernel_hw_startup is a call-once API; this mid-kernel re-init (preserving the
                // pre-cleanup full-init behaviour) should become a targeted DST re-arm.
                compute_kernel_hw_startup(ternary_b_dfb, intermediate_dfb);
                unary_bcast_init<BroadcastType::ROW>(ternary_b_dfb);
                unary_bcast<BroadcastType::ROW>(ternary_b_dfb, n, TERNARY_B_DST_ID);

                reconfig_data_format_srca(intermediate_dfb);
                copy_init(intermediate_dfb);
                copy_tile(intermediate_dfb, tile_id, DST_ID);

                mul_binary_tile_init();
                mul_binary_tile(DST_ID, TERNARY_B_DST_ID, DST_ID);
#endif  // TERNARY_B_IS_FLOAT32

                mul_unary_tile(DST_ID, scalar_value);

                tile_regs_commit();
                tile_regs_wait();
                pack_tile(DST_ID, intermediate_dfb);
                tile_regs_release();
                tile_id++;
            }
        }

        dfb_ternary_b.pop_front(N_block_tiles);
    } else {
        // === NO BROADCAST: row-by-row, wait/pop per M row ===
        reconfig_data_format(intermediate_dfb, ternary_b_dfb);
        pack_reconfig_data_format(intermediate_dfb);
#ifndef TERNARY_B_IS_FLOAT32
        mul_init(intermediate_dfb, ternary_b_dfb);
#endif
        binop_with_scalar_tile_init();

        tile_id = 0;
        for (uint32_t m = 0; m < M_block_tiles; m++) {
            dfb_ternary_b.wait_front(N_block_tiles);
            for (uint32_t n = 0; n < N_block_tiles; n++) {
                tile_regs_acquire();

#ifndef TERNARY_B_IS_FLOAT32
                mul_tiles(intermediate_dfb, ternary_b_dfb, tile_id, n, DST_ID);
#else
                constexpr uint32_t TERNARY_B_DST_ID = 1;
                reconfig_data_format_srca(ternary_b_dfb);
                copy_init(ternary_b_dfb);
                copy_tile(ternary_b_dfb, n, TERNARY_B_DST_ID);

                reconfig_data_format_srca(intermediate_dfb);
                copy_init(intermediate_dfb);
                copy_tile(intermediate_dfb, tile_id, DST_ID);

                mul_binary_tile_init();
                mul_binary_tile(DST_ID, TERNARY_B_DST_ID, DST_ID);
#endif  // TERNARY_B_IS_FLOAT32

                mul_unary_tile(DST_ID, scalar_value);

                tile_regs_commit();
                tile_regs_wait();
                pack_tile(DST_ID, intermediate_dfb);
                tile_regs_release();
                tile_id++;
            }
            dfb_ternary_b.pop_front(N_block_tiles);
        }
    }

    dfb_intermediate.pop_front(out_block_num_tiles);

    // 'refill' intermediate_dfb (also synchronize packer/unpacker)
    dfb_intermediate.reserve_back(out_block_num_tiles);
    dfb_intermediate.push_back(out_block_num_tiles);

    dfb_intermediate.wait_front(out_block_num_tiles);

    reconfig_data_format(intermediate_dfb, ternary_a_dfb);
    pack_reconfig_data_format(out_dfb);
    add_init(intermediate_dfb, ternary_a_dfb);

    tile_id = 0;
    for (uint32_t m = 0; m < M_block_tiles; m++) {
        // Wait for one row of ternary_a tiles
        dfb_ternary_a.wait_front(N_block_tiles);

        for (uint32_t n = 0; n < N_block_tiles; n++) {
            tile_regs_acquire();

            // ternary_a_dfb is pushed one row at a time, so use column index n
            add_tiles(intermediate_dfb, ternary_a_dfb, tile_id, n, DST_ID);

            tile_regs_commit();
            tile_regs_wait();
            pack_tile(DST_ID, out_dfb);
            tile_regs_release();
            tile_id++;
        }

        dfb_ternary_a.pop_front(N_block_tiles);
        dfb_out.push_back(N_block_tiles);
    }

    dfb_intermediate.pop_front(out_block_num_tiles);
}

#if defined(DIRECT_DST) && defined(FUSE_BIAS)
ALWI void add_bcast_rows_reuse_dest_init(uint32_t icb0) {
    UNPACK((llk_unpack_A_init<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, icb0)));
    MATH((llk_math_eltwise_binary_init<
          EltwiseBinaryType::ELWADD,
          BroadcastType::ROW,
          MATH_FIDELITY,
          EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb0, icb0, false /* acc_to_dest */)));
}
ALWI void add_bcast_rows_reuse_dest_tiles(uint32_t in_cb_id, uint32_t in_tile_index, uint32_t dst_tile_index) {
    UNPACK((llk_unpack_A<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(in_cb_id, in_tile_index)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWADD,
          BroadcastType::ROW,
          DST_ACCUM_MODE,
          MATH_FIDELITY,
          EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
        in_cb_id, in_cb_id, dst_tile_index, true /* clear_fp32_dst_acc */)));
}
#endif

// Slightly modified from compute_common.hpp
void matmul_blocks(
    const DFBBindingToken in0_dfb,
    const DFBBindingToken in1_dfb,
    const DFBBindingToken out_dfb,
    const uint32_t M_block_tiles,
    const uint32_t N_block_tiles,
    const uint32_t full_N_block_tiles,
    const uint32_t K_block_tiles,
    const uint32_t subblock_h,
    const uint32_t subblock_w) {
    uint32_t in0_index_offset = 0;

    for (uint32_t M_start = 0; M_start < M_block_tiles; M_start += subblock_h) {
        uint32_t in1_index_offset = 0;
        for (uint32_t N_start = 0; N_start < N_block_tiles; N_start += subblock_w) {
            tile_regs_acquire();

            uint32_t dst_index = 0;
            uint32_t in0_index = in0_index_offset;
            uint32_t in1_index = in1_index_offset;

            for (uint32_t inner_dim = 0; inner_dim < K_block_tiles; inner_dim++) {
                matmul_block(
                    in0_dfb,
                    in1_dfb,
                    in0_index,
                    in1_index,
                    dst_index,
                    false /*transpose*/,
                    subblock_w,
                    subblock_h,
                    K_block_tiles);
                in0_index++;
                in1_index += full_N_block_tiles;
            }
            tile_regs_commit();
            tile_regs_wait();
            uint32_t write_dst_index = 0;
            for (uint32_t h = 0; h < subblock_h; h++) {
                uint32_t h_tile_id = M_start + h;
                for (uint32_t w = 0; w < subblock_w; w++) {
                    uint32_t w_tile_id = N_start + w;
                    uint32_t out_tile_id = h_tile_id * full_N_block_tiles + w_tile_id;
                    pack_tile<true>(write_dst_index, out_dfb, out_tile_id);
                    write_dst_index++;
                    dst_index++;
                }
            }
            tile_regs_release();

            in1_index_offset += subblock_w;
        }
        in0_index_offset += subblock_h * K_block_tiles;
    }
}

void kernel_main() {
    constexpr auto K_num_blocks = get_arg(args::K_num_blocks);
    constexpr auto M_block_tiles = get_arg(args::M_block_tiles);
    constexpr auto K_block_tiles = get_arg(args::K_block_tiles);
    constexpr auto N_block_tiles = get_arg(args::N_block_tiles);
    constexpr auto M_blocks_per_core = get_arg(args::M_blocks_per_core);
    constexpr auto N_blocks_per_core = get_arg(args::N_blocks_per_core);
    constexpr auto subblock_h = get_arg(args::subblock_h);
    constexpr auto subblock_w = get_arg(args::subblock_w);
#ifdef FUSE_RMSNORM
    constexpr auto rms_col_cores = get_arg(args::rms_col_cores);
    constexpr auto rms_inv_d_u32 = get_arg(args::rms_inv_d_u32);
    constexpr auto rms_eps_u32 = get_arg(args::rms_eps_u32);
    const auto rms_col_idx = get_arg(args::rms_col_idx);
#endif

    const auto M_start_tile = get_arg(args::M_start_tile);
    const auto M_end_tile = get_arg(args::M_end_tile);
    const auto N_start_tile = get_arg(args::N_start_tile);
    const auto N_end_tile = get_arg(args::N_end_tile);

#ifdef FUSE_TERNARY
    const auto fused_ternary_scalar_uint = get_arg(args::fused_ternary_scalar);
    const auto broadcast_ternary_b = get_arg(args::broadcast_ternary_b);
#else
    // Default value when ternary is not fused (not used, helps compiler optimize)
    constexpr uint32_t fused_ternary_scalar_uint = 0;
    constexpr uint32_t broadcast_ternary_b = 1;
#endif

    // in0 / in1 / out are bound on every compute instance; intermediate is omitted in DIRECT_DST mode.
    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);
#ifndef DIRECT_DST
    DataflowBuffer dfb_intermediate(dfb::intermediate);
#endif
#ifdef FUSE_BIAS
    DataflowBuffer dfb_in2(dfb::in2);
#endif

#ifdef DIRECT_DST
    DataflowBuffer dfb_residual_unused_guard = dfb_out;  // unused sentinel
    (void)dfb_residual_unused_guard;
#ifdef FUSE_RESIDUAL
    DataflowBuffer dfb_residual(dfb::ternary_a);
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
#ifdef FUSE_SWIGLU
    mul_binary_tile_init();
    MATH((::ckernel::sfpu::swiglu_lut_init()));
#elif defined(FUSE_SILU_LUT)
    MATH((::ckernel::sfpu::silu_lut_init()));
#elif defined(SFPU_OP_INIT_ACTIVATION)
    SFPU_OP_INIT_ACTIVATION
#endif
    matmul_init(dfb::in0, dfb::in1);

    constexpr uint32_t in0_block_num_tiles = M_block_tiles * K_block_tiles;
    constexpr uint32_t in1_block_num_tiles = K_block_tiles * N_block_tiles;
#ifdef FUSE_SWIGLU
    constexpr uint32_t out_N_block_tiles = N_block_tiles >> 1;
#else
    constexpr uint32_t out_N_block_tiles = N_block_tiles;
#endif
    uint32_t active_sub_h = 0u;

    for (uint32_t m_block_iter = 0; m_block_iter < M_blocks_per_core; m_block_iter++) {
        const uint32_t m_tile = M_start_tile + m_block_iter * M_block_tiles;
        const uint32_t m_tile_end = std::min(m_tile + M_block_tiles, M_end_tile);
        const uint32_t current_M_block_tiles = m_tile_end - m_tile;

        for (uint32_t n_block_iter = 0; n_block_iter < N_blocks_per_core; n_block_iter++) {
            if (n_block_iter == 0) {
                dfb_in0.wait_front(in0_block_num_tiles);
            }
#ifdef REUSE_IN1_ACROSS_M
            if (m_block_iter == 0) {
                dfb_in1.wait_front(in1_block_num_tiles);
            }
#else
            dfb_in1.wait_front(in1_block_num_tiles);
#endif
#ifdef FUSE_BIAS
            dfb_in2.wait_front(N_block_tiles);
#endif

            for (uint32_t M_start = 0; M_start < current_M_block_tiles;) {
                const uint32_t sub_h =
                    (M_start + subblock_h <= current_M_block_tiles) ? subblock_h : (current_M_block_tiles - M_start);
#ifdef FUSE_RESIDUAL
                dfb_residual.wait_front(sub_h * N_block_tiles);
#endif
                dfb_out.reserve_back(sub_h * out_N_block_tiles);

                tile_regs_acquire();
#if defined(FUSE_BIAS) || defined(FUSE_RESIDUAL)
                reconfig_data_format(dfb::in1, dfb::in0);
                matmul_block_init(dfb::in0, dfb::in1, false, N_block_tiles, sub_h, K_block_tiles);
#else
                if (active_sub_h != sub_h) {
                    reconfig_data_format(dfb::in1, dfb::in0);
                    matmul_block_init(dfb::in0, dfb::in1, false, N_block_tiles, sub_h, K_block_tiles);
                    active_sub_h = sub_h;
                }
#endif
                uint32_t in0_idx = M_start * K_block_tiles;
                uint32_t in1_idx = 0;
                for (uint32_t k = 0; k < K_block_tiles; ++k) {
                    matmul_block(
                        dfb::in0, dfb::in1, in0_idx, in1_idx, 0, false, N_block_tiles, sub_h, K_block_tiles);
                    in0_idx++;
                    in1_idx += N_block_tiles;
                }
#ifdef FUSE_BIAS
                reconfig_data_format(dfb::in2, dfb::in2);
                add_bcast_rows_reuse_dest_init(dfb::in2);
                for (uint32_t r = 0; r < sub_h; ++r) {
                    const uint32_t dst_row = r * N_block_tiles;
                    for (uint32_t j = 0; j < N_block_tiles; ++j) {
                        add_bcast_rows_reuse_dest_tiles(dfb::in2, j, dst_row + j);
                    }
                }
#endif
#ifdef FUSE_RESIDUAL
                reconfig_data_format(dfb::ternary_a, dfb::ternary_a);
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb::ternary_a);
                for (uint32_t t = 0; t < sub_h * N_block_tiles; ++t) {
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb::ternary_a, t, t);
                }
#endif
#ifdef FUSE_SWIGLU
                for (uint32_t r = 0; r < sub_h; ++r) {
                    const uint32_t in_row = r * N_block_tiles;
                    const uint32_t out_row = r * out_N_block_tiles;
                    for (uint32_t p = 0; p < out_N_block_tiles; ++p) {
                        MATH((_llk_math_eltwise_binary_sfpu_params_(
                            ::ckernel::sfpu::calculate_sfpu_swiglu<8, DST_ACCUM_MODE>,
                            in_row + (p << 1),
                            in_row + (p << 1) + 1,
                            out_row + p,
                            VectorMode::RC)));
                    }
                }
#elif defined(FUSE_SILU_LUT)
                for (uint32_t t = 0; t < sub_h * N_block_tiles; ++t) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ::ckernel::sfpu::calculate_sfpu_silu_lut<8, DST_ACCUM_MODE>, t, VectorMode::RC)));
                }
#elif defined(SFPU_OP_INIT_ACTIVATION)
                for (uint32_t fused_act_dst_id = 0; fused_act_dst_id < sub_h * N_block_tiles; ++fused_act_dst_id) {
                    SFPU_OP_FUNC_ACTIVATION
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < sub_h * out_N_block_tiles; ++t) {
                    pack_tile(t, dfb::out);
                }
                tile_regs_release();
#ifdef FUSE_RESIDUAL
                dfb_residual.pop_front(sub_h * N_block_tiles);
#endif
                dfb_out.push_back(sub_h * out_N_block_tiles);
                M_start += sub_h;
            }

            // Drain any padded tail rows so DM residual/output DFB counts match M_block_tiles exactly.
            for (uint32_t m = current_M_block_tiles; m < M_block_tiles; ++m) {
#ifdef FUSE_RESIDUAL
                dfb_residual.wait_front(N_block_tiles);
                dfb_residual.pop_front(N_block_tiles);
#endif
                dfb_out.reserve_back(out_N_block_tiles);
                dfb_out.push_back(out_N_block_tiles);
            }

#ifdef FUSE_BIAS
            dfb_in2.pop_front(N_block_tiles);
#endif
            if (n_block_iter == N_blocks_per_core - 1) {
                dfb_in0.pop_front(in0_block_num_tiles);
            }
#ifdef REUSE_IN1_ACROSS_M
            if (m_block_iter == M_blocks_per_core - 1) {
                dfb_in1.pop_front(in1_block_num_tiles);
            }
#else
            dfb_in1.pop_front(in1_block_num_tiles);
#endif
        }
    }
    return;
#else
    // compute_kernel_hw_startup must be the first compute API call (before SFPU/op inits).
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::intermediate);

#ifdef FUSE_SILU_LUT
    MATH((::ckernel::sfpu::silu_lut_init()));
#elif defined(SFPU_OP_INIT_ACTIVATION)
    SFPU_OP_INIT_ACTIVATION
#endif

    matmul_init(dfb::in0, dfb::in1);

#ifdef FUSE_RMSNORM
    DataflowBuffer dfb_norm_w(dfb::norm_w);
    DataflowBuffer dfb_ones(dfb::ones);
    dfb_norm_w.wait_front(N_block_tiles);
    dfb_ones.wait_front(1);
#endif

    constexpr uint32_t in0_block_num_tiles = M_block_tiles * K_block_tiles;
    constexpr uint32_t in1_block_num_tiles = K_block_tiles * N_block_tiles;
    constexpr uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;

    constexpr uint32_t M_num_subblocks = M_block_tiles / subblock_h;
    constexpr uint32_t N_num_subblocks = N_block_tiles / subblock_w;

    bool reuse_in0_block = false;

    uint32_t current_M_block_tiles = M_block_tiles;
    uint32_t current_N_block_tiles = N_block_tiles;
    uint32_t current_subblock_h = subblock_h;
    uint32_t current_subblock_w = subblock_w;

    for (uint32_t m_block_iter = 0; m_block_iter < M_blocks_per_core; m_block_iter++) {
        uint32_t m_tile = M_start_tile + m_block_iter * M_block_tiles;
        uint32_t m_tile_end = std::min(m_tile + M_block_tiles, M_end_tile);
        current_M_block_tiles = m_tile_end - m_tile;
        current_subblock_h = std::min(current_M_block_tiles, subblock_h);

        for (uint32_t n_block_iter = 0; n_block_iter < N_blocks_per_core; n_block_iter++) {
            uint32_t n_tile = N_start_tile + n_block_iter * N_block_tiles;
            uint32_t n_tile_end = std::min(n_tile + N_block_tiles, N_end_tile);
            current_N_block_tiles = n_tile_end - n_tile;
            current_subblock_w = std::min(current_N_block_tiles, subblock_w);

            // Reconfig before init: on all but the first block the unpackers are still
            // configured for the previous output stage's operands (see #55052).
            reconfig_data_format(dfb::in1, dfb::in0);
            pack_reconfig_data_format(dfb::intermediate);
            matmul_block_init(
                dfb::in0,
                dfb::in1,
                false /*transpose*/,
                current_subblock_w /*ct_dim*/,
                current_subblock_h /*rt_dim*/,
                K_block_tiles /*kt_dim*/);
            // Accumulation buffer
            dfb_intermediate.reserve_back(out_block_num_tiles);
            for (uint32_t k_block = 0; k_block < K_num_blocks; k_block++) {
                dfb_in0.wait_front(in0_block_num_tiles);
                dfb_in1.wait_front(in1_block_num_tiles);

                matmul_blocks(
                    dfb::in0,
                    dfb::in1,
                    dfb::intermediate,
                    current_M_block_tiles,
                    current_N_block_tiles,
                    N_block_tiles,
                    K_block_tiles,
                    current_subblock_h,
                    current_subblock_w);

                if (k_block == K_num_blocks - 1) {
                    /**
                     * On next iteration we might get reuse on in0
                     *
                     */
                    if (n_block_iter < N_blocks_per_core - 1) {
                        // going to stride on N, so reuse in0
                        reuse_in0_block = true;
                    }
                }
                if (!reuse_in0_block) {
                    dfb_in0.pop_front(in0_block_num_tiles);
                }
                dfb_in1.pop_front(in1_block_num_tiles);
                reuse_in0_block = false;
                if (k_block == 0) {
                    pack_reconfig_l1_acc(1);
                }
            }

            dfb_intermediate.push_back(out_block_num_tiles);
            pack_reconfig_l1_acc(0);

#ifdef FUSE_SWIGLU
            // SwiGLU collapses the interleaved gate/up block to half its N width.
            dfb_out.reserve_back(out_block_num_tiles >> 1);
            dfb_intermediate.wait_front(out_block_num_tiles);
#ifdef FUSE_BIAS
            dfb_in2.wait_front(N_block_tiles);
#endif
            swiglu_block(
                dfb::intermediate,
#ifdef FUSE_BIAS
                dfb::in2,
#endif
                dfb::out,
                M_block_tiles,
                N_block_tiles);
#ifdef FUSE_BIAS
            dfb_in2.pop_front(N_block_tiles);
#endif
            dfb_intermediate.pop_front(out_block_num_tiles);

#elif defined(FUSE_RMSNORM)
            fused_epilogue_rmsnorm_block(
                dfb::intermediate,
#ifdef FUSE_BIAS
                dfb::in2,
#endif
#ifdef FUSE_RESIDUAL
                dfb::ternary_a,
#endif
                dfb::out,
                dfb::norm_w,
                dfb::ones,
                dfb::sq,
                dfb::psq,
                dfb::psq_gather,
                dfb::inv_tx,
                dfb::inv,
                dfb::h_out,
                M_block_tiles,
                N_block_tiles,
                rms_col_idx,
                rms_col_cores,
                rms_inv_d_u32,
                rms_eps_u32);

#elif defined(FUSE_RESIDUAL)
            dfb_out.reserve_back(out_block_num_tiles);
            add_bias_and_residual_block(
                dfb::intermediate,
#ifdef FUSE_BIAS
                dfb::in2,
#endif
                dfb::ternary_a,
                dfb::out,
                M_block_tiles,
                N_block_tiles);

#elif !defined(FUSE_TERNARY)
            dfb_out.reserve_back(out_block_num_tiles);
            dfb_intermediate.wait_front(out_block_num_tiles);
#ifndef FUSE_BIAS
            copy_and_pack_block(dfb::intermediate, dfb::out, M_block_tiles, N_block_tiles);
#else
            dfb_in2.wait_front(N_block_tiles);
            add_bias_block(dfb::intermediate, dfb::in2, dfb::out, M_block_tiles, N_block_tiles);
            dfb_in2.pop_front(N_block_tiles);
#endif  // FUSE_BIAS
            dfb_intermediate.pop_front(out_block_num_tiles);

#else  // FUSE_TERNARY is set
            dfb_out.reserve_back(out_block_num_tiles);
            add_bias_and_addcmul_block(
                dfb::intermediate,
#ifdef FUSE_BIAS
                dfb::in2,
#endif
                dfb::ternary_a,
                dfb::ternary_b,
                fused_ternary_scalar_uint,
                dfb::out,
                M_block_tiles,
                N_block_tiles,
                broadcast_ternary_b);
#endif  // FUSE_TERNARY
        }
    }
#ifdef FUSE_RMSNORM
    dfb_norm_w.pop_front(N_block_tiles);
    dfb_ones.pop_front(1);
#endif
#endif  // DIRECT_DST
}
