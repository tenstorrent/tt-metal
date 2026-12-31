// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Unified on-the-fly Sol-Attn Algorithm 1 Blackhole ISA/LLK/SFPI streaming compute primitives.
// Depends on compute_common.hpp (must be included first).

#pragma once

#include <cstdint>

#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/chunked_prefill_utils.hpp"

#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)
#include "api/compute/experimental/matmul_custom.h"
#include "api/compute/experimental/sdpa_sub_custom.h"
#include "internal/tt-1xx/cache.h"
#endif
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

#ifdef ARCH_BLACKHOLE
constexpr uint32_t MIN_BLOCKED_PACK_TILES = 2;
#else
constexpr uint32_t MIN_BLOCKED_PACK_TILES = 8;
#endif
ALWI bool should_use_blocked_pack_width(uint32_t pack_width) { return pack_width >= MIN_BLOCKED_PACK_TILES; }

#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sdpa_streaming_common.hpp"

namespace sol_sdpa_compute {

constexpr uint32_t kMaxResidentSlots = 32;

#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
struct SolComputeProf {
    uint64_t step1 = 0;
    uint64_t step3 = 0;
    uint64_t wait_k = 0;
    uint64_t s1 = 0;
    uint64_t s2 = 0;     // S2 + S2b + S3/S4
    uint64_t s5_s6 = 0;  // S5 + S6 + S6b, and whole fused exact groups
    uint64_t subgrps = 0;  // unfused exact groups + (fused exact groups << 16)
};
static SolComputeProf g_sol_cprof{};
ALWI uint32_t sol_cprof_clk() {
    return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
#endif

// Full-32x32 no-MOP matmul helpers: pass literal 32x32 tile dims so replay_buf_len=16 folds to a
// compile-time immediate for TTI_REPLAY even when GCC outlines a call site on trisc1.
template <MathFidelity math_fidelity>
ALWI void sol_mm_init_fid(
    uint32_t in0_cb, uint32_t in1_cb, bool transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    UNPACK((llk_unpack_AB_matmul_init(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((_llk_math_matmul_init_no_mop_<math_fidelity, MM_THROTTLE>(32, 32, 32, 32, false, transpose, ct_dim, rt_dim)));
}

template <MathFidelity math_fidelity>
ALWI void sol_mm_reinit_fid(
    uint32_t in0_cb, uint32_t in1_cb, bool transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    UNPACK((llk_unpack_AB_matmul_init(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((matmul_configure_addrmod_reinit<math_fidelity, MM_THROTTLE>(transpose, 32, 32, 32, 32, false)));
    MATH((math::reset_counters(p_setrwc::SET_ABD_F)));
}

template <MathFidelity math_fidelity>
ALWI void sol_matmul_block_fid(
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t in0_index,
    uint32_t in1_index,
    uint32_t idst,
    bool transpose,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    (void)transpose;
    UNPACK((llk_unpack_AB_matmul(in0_cb, in1_cb, in0_index, in1_index, ct_dim, rt_dim, kt_dim)));
    MATH((_llk_math_matmul_no_mop_<math_fidelity, MM_THROTTLE>(idst, ct_dim, rt_dim, 32, 32, 32, 32, false)));
}

ALWI void sol_mm_init(
    uint32_t in0_cb, uint32_t in1_cb, bool transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    UNPACK((llk_unpack_AB_matmul_init(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim)));
    if constexpr (sdpa_matmul_fidelity_set) {
        MATH((_llk_math_matmul_init_no_mop_<sdpa_matmul_fidelity, MM_THROTTLE>(
            32, 32, 32, 32, false, transpose, ct_dim, rt_dim)));
    } else {
        MATH((_llk_math_matmul_init_no_mop_<MATH_FIDELITY, MM_THROTTLE>(
            32, 32, 32, 32, false, transpose, ct_dim, rt_dim)));
    }
}

ALWI void sol_pv_mm_reinit_no_replay(
    uint32_t in0_cb, uint32_t in1_cb, bool transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    UNPACK((llk_unpack_AB_matmul_init(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim)));
    if constexpr (sdpa_matmul_fidelity_set) {
        MATH((matmul_configure_addrmod_reinit<sdpa_matmul_fidelity, MM_THROTTLE>(
            transpose, 32, 32, 32, 32, false)));
    } else {
        MATH((matmul_configure_addrmod_reinit<MATH_FIDELITY, MM_THROTTLE>(transpose, 32, 32, 32, 32, false)));
    }
    MATH((math::reset_counters(p_setrwc::SET_ABD_F)));
}

ALWI void sol_pv_mm_setup(
    uint32_t in0_cb, uint32_t in1_cb, bool transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    if constexpr ((sdpa_matmul_fidelity_set && sdpa_matmul_fidelity == MathFidelity::LoFi) || sdpa_compute_lofi) {
        sol_mm_init(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim);
    } else {
        sol_pv_mm_reinit_no_replay(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim);
    }
}

ALWI void sol_matmul_block(
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t in0_index,
    uint32_t in1_index,
    uint32_t idst,
    bool transpose,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    (void)transpose;
    UNPACK((llk_unpack_AB_matmul(in0_cb, in1_cb, in0_index, in1_index, ct_dim, rt_dim, kt_dim)));
    if constexpr (sdpa_matmul_fidelity_set) {
        MATH((_llk_math_matmul_no_mop_<sdpa_matmul_fidelity, MM_THROTTLE>(idst, ct_dim, rt_dim, 32, 32, 32, 32, false)));
    } else {
        MATH((_llk_math_matmul_no_mop_<MATH_FIDELITY, MM_THROTTLE>(idst, ct_dim, rt_dim, 32, 32, 32, 32, false)));
    }
}

// Fidelity phase 0 only (LoFi) of the HiFi no-MOP replay image, for k-steps whose SrcA operand has no low
// mantissa bits (e.g. +-1 tiles), where the later phases add exactly 0. Same unpack and DEST addressing as
// _llk_math_matmul_no_mop_; the trailing SET_ABD_F rewinds the fidelity counter the phase-0 replay advanced.
ALWI void sol_matmul_block_phase0(
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t in0_index,
    uint32_t in1_index,
    uint32_t idst,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    UNPACK((llk_unpack_AB_matmul(in0_cb, in1_cb, in0_index, in1_index, ct_dim, rt_dim, kt_dim)));
#ifdef TRISC_MATH
    const bool reuse_a = ct_dim >= rt_dim;
    const uint32_t t_dim = reuse_a ? rt_dim : ct_dim;
    const uint32_t rut_dim = reuse_a ? ct_dim : rt_dim;
    for (uint32_t t = 0; t < t_dim; t++) {
        for (uint32_t rut = 0; rut < rut_dim; rut++) {
            math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(
                idst + (reuse_a ? ct_dim * t + rut : t + rut * ct_dim));
            TTI_REPLAY(ckernel::math::replay_buf_offset, 16, 0, 0);
            if (reuse_a) {
                TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
            } else {
                TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
            }
            if (rut == rut_dim - 1) {
                if (reuse_a) {
                    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
                } else {
                    TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
                }
            }
        }
    }
#endif
}

constexpr uint32_t sol_find_pv_w(uint32_t dht, uint32_t max_w) {
    uint32_t w = dht < max_w ? dht : max_w;
    while (w > 1 && (dht % w != 0)) {
        --w;
    }
    return w;
}

// Single-pass Blackhole SFPU column-0 max reduction across DEST tiles [0, nb_tiles) into tile 0 rows 0..3.
#if defined(TRISC_MATH) && defined(ARCH_BLACKHOLE)
static __attribute__((noinline, noclone)) void sol_s2b_sfpu_reduce_col0(uint32_t nb_tiles) {
    constexpr uint32_t kFmt = 0u;        // MOD0_FMT_SRCB: resolves to FP32 or BF16 per ALU_ACC_CTRL_SFPU_Fp32_enabled
    constexpr uint32_t kSwapMinMax = 1u;  // SFPSWAP_MOD1_VEC_MIN_MAX: VC = max, VD = min (EXCHANGE_SRCB_SRCC=0)
    TTI_SFPCONFIG(0, 0xF, 1);             // Reset SFPU LaneConfig (EXCHANGE_SRCB_SRCC=0, ENABLE_DEST_INDEX=0)
    ::_llk_math_eltwise_sfpu_start_(0);

    // Tile 0: load face 0 col 0 (rows 0..15) into LREG0..3 and fold face 2 col 0 (rows 16..31).
    TTI_SFPLOAD(p_sfpu::LREG0, kFmt, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG1, kFmt, ADDR_MOD_7, 4);
    TTI_SFPLOAD(p_sfpu::LREG2, kFmt, ADDR_MOD_7, 8);
    TTI_SFPLOAD(p_sfpu::LREG3, kFmt, ADDR_MOD_7, 12);
    TTI_SFPLOAD(p_sfpu::LREG4, kFmt, ADDR_MOD_7, 32);
    TTI_SFPLOAD(p_sfpu::LREG5, kFmt, ADDR_MOD_7, 36);
    TTI_SFPLOAD(p_sfpu::LREG6, kFmt, ADDR_MOD_7, 40);
    TTI_SFPLOAD(p_sfpu::LREG7, kFmt, ADDR_MOD_7, 44);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, kSwapMinMax);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, kSwapMinMax);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, kSwapMinMax);
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, kSwapMinMax);

    for (uint32_t t = 1; t < nb_tiles; ++t) {
        const uint32_t base = t * 64u;
        TT_SFPLOAD(p_sfpu::LREG4, kFmt, ADDR_MOD_7, base + 0u);
        TT_SFPLOAD(p_sfpu::LREG5, kFmt, ADDR_MOD_7, base + 4u);
        TT_SFPLOAD(p_sfpu::LREG6, kFmt, ADDR_MOD_7, base + 8u);
        TT_SFPLOAD(p_sfpu::LREG7, kFmt, ADDR_MOD_7, base + 12u);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, kSwapMinMax);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, kSwapMinMax);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, kSwapMinMax);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, kSwapMinMax);

        TT_SFPLOAD(p_sfpu::LREG4, kFmt, ADDR_MOD_7, base + 32u);
        TT_SFPLOAD(p_sfpu::LREG5, kFmt, ADDR_MOD_7, base + 36u);
        TT_SFPLOAD(p_sfpu::LREG6, kFmt, ADDR_MOD_7, base + 40u);
        TT_SFPLOAD(p_sfpu::LREG7, kFmt, ADDR_MOD_7, base + 44u);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, kSwapMinMax);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, kSwapMinMax);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, kSwapMinMax);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, kSwapMinMax);
    }

    // Fold LREG0..3 -> LREG0; lanes 0, 8, 16, 24 hold the 4 partial maxes of col 0.
    TTI_SFPNOP;
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, kSwapMinMax);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, kSwapMinMax);
    TTI_SFPNOP;
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, kSwapMinMax);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG0, kFmt, ADDR_MOD_7, 0);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    ::_llk_math_eltwise_sfpu_done_();
}

// Clears FP32 bits 0..16 of column 0 in DEST tiles [0, n_tiles), i.e. rounds the S2 row maxima toward zero to 7
// significant bits. The fused exact path injects -m through a HiFi2 matmul k-step where m sits in SrcB, whose
// multiplier only sees 7 significant bits; truncating every stored maximum keeps m bit-identical across S2b, S3
// alpha, S5 and the fused injection.
static __attribute__((noinline, noclone)) void sol_trunc_max_col0(uint32_t n_tiles) {
    constexpr uint32_t kFmt = 0u;
    TTI_SFPCONFIG(0, 0xF, 1);
    ::_llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, 0x0000u);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_UPPER, 0xFFFEu);
    for (uint32_t i = 0; i < 2u * n_tiles; ++i) {
        // Faces 0 and 2 (rows 0..15 and 16..31), even-column group that holds column 0.
        const uint32_t base = (i >> 1) * 64u + (i & 1u) * 32u;
        for (uint32_t k = 0; k < 16u; k += 4u) {
            TT_SFPLOAD(p_sfpu::LREG0, kFmt, ADDR_MOD_7, base + k);
            TTI_SFPAND(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TT_SFPSTORE(p_sfpu::LREG0, kFmt, ADDR_MOD_7, base + k);
        }
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    ::_llk_math_eltwise_sfpu_done_();
}
#endif

// Fused exact path (S1 -> exp -> PV without the S round-trips): lossless Blackhole builds whose factory provided
// the -1 column tiles (cb_col_identity tiles 1..kDst/Sq_chunk_t) that inject -m_old into the QK^T accumulation.
#if defined(ARCH_BLACKHOLE) && !EXP_APPROX_MODE
constexpr bool kSolFuseExact = get_named_compile_time_arg_val("neg_identity_tiles") >=
                               compute_kernel_lib::DEST_AUTO_LIMIT / get_named_compile_time_arg_val("Sq_chunk_t");
#else
constexpr bool kSolFuseExact = false;
#endif
// Fused groups hold K through exp and P@V. On the ring (K from the ring transport) releasing K before the trailing
// P@V measured faster; single chip (K multicast across all cores) measured faster releasing it with V.
constexpr bool kSolFusedEarlyKPop = get_named_compile_time_arg_val("ring_size") > 1;

// Blackhole SFPLOADMACRO lossless exp(v * scale) * 2^shift on TRISC2 (PACK thread).
// Hybrid exact/approx dispatch (works identically for FP32 and BF16 DEST since S5 only packs to BF16 cb_qkt_im):
//   - bias_mode == 0 (exact branch, ~91% of tiles): 2-segment minimax SFPLUTFP32 + SFPLOADMACRO 11-insn/2-vec
//     replay (176 + 8/num_tiles cyc/tile, ~177 cyc/tile vs 241.6 quadratic = -65 cyc/tile / 1.37x faster!).
//     Computes 2^z = 2^n * lut2(u) with z = max(v * (scale / ln2) + 127, 0), n = floor_u8(z), u = z - n in [0, 1),
//     minimax FP16 LUT (0x3a9f, 0x3c00, 0x3caf, 0x3aa1 -> 0.756% max rel err after mean scale cancel in P/sum(P)).
//   - bias_mode == 1 (approx * 64) or 2 (approx * 2^-22 matching Schraudolph 2^-28): 14-insn/2-vec quadratic
//     SFPLOADMACRO (224 + 12/num_tiles cyc/tile, 0.04% max err for 64-token pooled blocks).
#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
template <uint32_t scale_fp32>
static __attribute__((noinline, noclone)) void sol_exp_packthread_init(const uint32_t bias_mode) {
    constexpr float kScale = __builtin_bit_cast(float, scale_fp32);
    constexpr uint32_t kInvLn2ScaledBits = __builtin_bit_cast(uint32_t, kScale * 1.4426950408889634f);

    ckernel::sfpu::_init_sfpu_config_reg();
    ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
    TTI_SFPCONFIG(0, 0xF, 1);  // Reset SFPU LaneConfig (EXCHANGE_SRCB_SRCC=0, ENABLE_DEST_INDEX=0)

    const auto load_cfg32 = [](uint32_t dest, uint32_t word) {
        TT_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, word & 0xFFFFu);
        TT_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, word >> 16);
        TT_SFPCONFIG(0, dest, 0);
    };

    constexpr uint32_t kFmt = 0u;    // MOD0_FMT_SRCB: auto FP32 or BF16 per ALU_ACC_CTRL_SFPU_Fp32_enabled
    constexpr uint32_t kNegVa = 1u;  // SFPMAD_MOD1_NEGATE_VA

    if (bias_mode == 0u || bias_mode == 3u) {
        // 2-segment SFPLUTFP32 + SFPLOADMACRO (11 insns / 2 vectors = 176 + 8/num_tiles cyc/tile).
        // Exponent bias 127 (mode 0, exact branch) or 105 (mode 3, LoFi approx branch: 2^-22 scale).
        // LREG0 = (a1<<16)|a0, LREG4 = (c1<<16)|c0 loaded once per batch; LREG11 stays -1.0f.
        constexpr uint32_t kBiasExactBits = __builtin_bit_cast(uint32_t, 127.0f);
        constexpr uint32_t kBiasLoFiApproxBits = __builtin_bit_cast(uint32_t, 105.0f);
        load_cfg32(p_sfpu::LREG12, kInvLn2ScaledBits);
        load_cfg32(p_sfpu::LREG14, bias_mode == 0u ? kBiasExactBits : kBiasLoFiApproxBits);

        // InstructionTemplate[0..3] (selectors 4..7):
        //   T0 (4): MAD    z = LREG12 * macroVD + LREG14 -> macroVD
        //   T1 (5): Simple SWAP max(macroVD, LCONST_0) -> macroVD
        //   T2 (6): MAD    SFPLUTFP32(VD=macroVD=L5, MOD1_FP16_6ENTRY_TABLE1=2)
        //   T3 (7): Simple SETEXP(VC=macroVD=L5, VB=LREG7 -> VD=LREG16)
        constexpr uint32_t kTmpl0 = TT_OP_SFPMAD(p_sfpu::LREG12, 0, p_sfpu::LREG14, 0, 0);
        constexpr uint32_t kTmpl1 = TT_OP_SFPSWAP(0, 0, p_sfpu::LCONST_0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        constexpr uint32_t kTmpl2 = TT_OP_SFPLUTFP32(0, 2u);
        constexpr uint32_t kTmpl3 = TT_OP_SFPSETEXP(0, 0, p_sfpu::LREG7, 0);
        load_cfg32(0u, kTmpl0);
        load_cfg32(1u, kTmpl1);
        load_cfg32(2u, kTmpl2);
        load_cfg32(3u, kTmpl3);

        // Sequence[0..3] (dest 4..7):
        //   Seq0 (LM0_A, L1): MAD=T0@d0(0x84), Simple=T1@d2(0x15)
        //   Seq1 (LM0_B, L2): MAD=T0@d0(0x84), Simple=T1@d3(0x1d)
        //   Seq2 (LM1_A, L5): MAD=T2@d2(0x16), Simple=T3@d4->L16(0x67), Store=L16@d5(0x6b)
        //   Seq3 (LM1_B, L5): MAD=T2@d0(0x06), Simple=T3@d2->L16(0x57), Store=L16@d3(0x5b)
        load_cfg32(4u, 0x00008415u);
        load_cfg32(5u, 0x0000841du);
        load_cfg32(6u, 0x6b001667u);
        load_cfg32(7u, 0x5b000657u);
        TTI_SFPCONFIG(0xF00, 8, 1);  // StoreMod0=0 (MOD0_FMT_SRCB), UnitDelayKind=0xF (WaitForElapsedInstructions)
        TTI_SFPNOP;
        TTI_SFPNOP;

        // Steady-state 2-vector body in replay [0, 11) and epilogue in [11, 19) (19 <= 32 slots).
        constexpr uint32_t kRndZero = 2u;  // SFPSTOCHRND_RND_ZERO (floor for z >= 0)
        ckernel::load_replay_buf(0, 11, [] {
            TTI_SFPLOADMACRO((0u << 2) | 1u, kFmt, ADDR_MOD_7, 2u | 0u);  // c0: LM0_A (L1) @ RWC+2
            TTI_SFPCAST(p_sfpu::LREG6, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);  // c1: castB
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG3, kNegVa);  // c2: uB = L2 - L3
            TTI_SFPLOADMACRO((3u << 2) | 1u, kFmt, ADDR_MOD_6, 0u | 1u);  // c3: LM1_B (L5) @ RWC+0, RWC+=2
            TTI_SFPLOADMACRO((1u << 2) | 2u, kFmt, ADDR_MOD_7, 2u | 0u);  // c4: LM0_B (L2) @ RWC+2
            TTI_SFPMOV(0, p_sfpu::LREG6, p_sfpu::LREG7, 0);               // c5: movB L6 -> L7
            TTI_SFP_STOCH_RND(kRndZero, 0, 9, p_sfpu::LREG1, p_sfpu::LREG7, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);  // c6: rndA
            TTI_SFPCAST(p_sfpu::LREG7, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);  // c7: castA
            TTI_SFPLOADMACRO((2u << 2) | 1u, kFmt, ADDR_MOD_6, 0u | 1u);  // c8: LM1_A (L5) @ RWC+0, RWC+=2
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG3, kNegVa);  // c9: uA = L1 - L3
            TTI_SFP_STOCH_RND(kRndZero, 0, 9, p_sfpu::LREG2, p_sfpu::LREG6, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);  // c10: rndB
        });
        ckernel::load_replay_buf(11, 8, [] {
            TTI_SFPNOP;                                                                          // e0: LUT_A
            TTI_SFPCAST(p_sfpu::LREG6, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);      // e1: castB
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG3, kNegVa);   // e2: uB, SETEXP_A
            TTI_SFPLOADMACRO((3u << 2) | 1u, kFmt, ADDR_MOD_6, 0u | 1u);                         // e3: LM1_B, Store_A
            TTI_SFPNOP;                                                                          // e4: LUT_B
            TTI_SFPMOV(0, p_sfpu::LREG6, p_sfpu::LREG7, 0);                                      // e5: movB
            TTI_SFPNOP;                                                                          // e6: SETEXP_B
            TTI_SFPNOP;                                                                          // e7: Store_B
        });
    } else {
        // Approx branch: 14-insn/2-vec quadratic SFPLOADMACRO (224 + 12/num_tiles cyc/tile, 0.04% max err).
        constexpr float kPolyScale = 0.9995f;
        constexpr uint32_t kExpD1Bits = __builtin_bit_cast(uint32_t, 0.9951000f * kPolyScale);
        constexpr uint32_t kExpD2Bits = __builtin_bit_cast(uint32_t, 0.3377000f * kPolyScale);
        constexpr uint32_t kBiasApprox64Bits = __builtin_bit_cast(uint32_t, 132.5f);
        constexpr uint32_t kBiasApproxLoFiBits = __builtin_bit_cast(uint32_t, 104.5f);

        load_cfg32(p_sfpu::LREG11, kExpD1Bits);
        load_cfg32(p_sfpu::LREG12, kInvLn2ScaledBits);
        load_cfg32(p_sfpu::LREG13, kExpD2Bits);
        load_cfg32(p_sfpu::LREG14, (bias_mode == 1u) ? kBiasApprox64Bits : kBiasApproxLoFiBits);

        constexpr uint32_t kTmpl0 = TT_OP_SFPMAD(p_sfpu::LREG12, 0, p_sfpu::LREG14, 0, 0);
        constexpr uint32_t kTmpl1 = TT_OP_SFPSWAP(0, 0, p_sfpu::LCONST_0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        constexpr uint32_t kTmpl2 = TT_OP_SFPMAD(p_sfpu::LREG2, 0, p_sfpu::LREG7, 0, 0);
        constexpr uint32_t kTmpl3 = TT_OP_SFPSETEXP(0, 0, p_sfpu::LREG1, 0);
        load_cfg32(0u, kTmpl0);
        load_cfg32(1u, kTmpl1);
        load_cfg32(2u, kTmpl2);
        load_cfg32(3u, kTmpl3);

        load_cfg32(4u, 0x00008415u);
        load_cfg32(5u, 0x00008425u);
        load_cfg32(6u, 0x6b009667u);
        load_cfg32(7u, 0x3b009600u);
        TTI_SFPCONFIG(0xF00, 8, 1);
        TTI_SFPNOP;
        TTI_SFPNOP;

        ckernel::load_replay_buf(0, 14, [] {
            TTI_SFPLOADMACRO((0u << 2) | 0u, kFmt, ADDR_MOD_7, 2u | 0u);  // c0: LM0_A (L0)
            TTI_SFPCAST(p_sfpu::LREG4, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, kNegVa);
            TTI_SFPLOADMACRO((3u << 2) | 2u, kFmt, ADDR_MOD_6, 0u | 1u);  // c3: LM1_B (L6), RWC+=2
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG11, p_sfpu::LREG6, 0);
            TTI_SFP_STOCH_RND(
                sfpi::SFPSTOCHRND_RND_NEAREST, 0, 9, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);
            TTI_SFPLOADMACRO((1u << 2) | 3u, kFmt, ADDR_MOD_7, 2u | 0u);  // c6: LM0_B (L3)
            TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG2, kNegVa);
            TTI_SFPSETEXP(0, p_sfpu::LREG6, p_sfpu::LREG4, 0);
            TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG6, 0);
            TTI_SFPLOADMACRO((2u << 2) | 1u, kFmt, ADDR_MOD_6, 0u | 1u);  // c11: LM1_A (L5), RWC+=2
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG11, p_sfpu::LREG5, 0);
            TTI_SFP_STOCH_RND(
                sfpi::SFPSTOCHRND_RND_NEAREST, 0, 9, p_sfpu::LREG3, p_sfpu::LREG4, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);
        });
        ckernel::load_replay_buf(14, 12, [] {
            TTI_SFPNOP;
            TTI_SFPCAST(p_sfpu::LREG4, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, kNegVa);
            TTI_SFPLOADMACRO((3u << 2) | 2u, kFmt, ADDR_MOD_6, 0u | 1u);  // LM1_B (L6), RWC+=2
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG11, p_sfpu::LREG6, 0);
            TTI_SFPNOP;
            TTI_SFPNOP;
            TTI_SFPNOP;
            TTI_SFPNOP;
            TTI_SFPSETEXP(0, p_sfpu::LREG6, p_sfpu::LREG4, 0);
            TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG6, 0);
            TTI_SFPNOP;  // Drain final Store_B
        });
    }
}

static __attribute__((noinline, noclone)) void sol_exp_packthread_uninit(const bool use_lut) {
    if (!use_lut) {
        TTI_SFPCONFIG(0, p_sfpu::LCONST_neg1, 1);  // Restore LREG11 = -1.0f
    }
    TTI_SFPCONFIG(0, 8, 1);  // Reset LoadMacroConfig.Misc = 0
    TTI_SFPNOP;
    TTI_SFPNOP;
}

static __attribute__((noinline, noclone)) void sol_exp_packthread_batch(uint32_t num_tiles, const bool use_lut) {
    if (num_tiles == 0u) {
        return;
    }
    constexpr uint32_t kFmt = 0u;
    constexpr uint32_t kNegVa = 1u;
    const uint32_t n_rep = num_tiles * 16u - 1u;
    ::_llk_math_eltwise_sfpu_start_(0);

    if (use_lut) {
        // Load minimax 2-seg FP16 LUT for 2^u on [0, 0.5) & [0.5, 1.0):
        //   L0 = (a1=0x3caf << 16) | (a0=0x3a9f), L4 = (c1=0x3aa1 << 16) | (c0=0x3c00).
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0x3a9fu);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0x3cafu);
        TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_LOWER, 0x3c00u);
        TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_UPPER, 0x3aa1u);
        constexpr uint32_t kRndZero = 2u;
        // Prologue for pair 0 (11 cycles)
        TTI_SFPLOADMACRO((0u << 2) | 1u, kFmt, ADDR_MOD_7, 0u | 0u);  // t0: LM0_A (L1) @ addr 0
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPLOADMACRO((1u << 2) | 2u, kFmt, ADDR_MOD_7, 2u | 0u);  // t4: LM0_B (L2) @ addr 2
        TTI_SFPNOP;
        TTI_SFP_STOCH_RND(kRndZero, 0, 9, p_sfpu::LREG1, p_sfpu::LREG7, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);
        TTI_SFPCAST(p_sfpu::LREG7, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPLOADMACRO((2u << 2) | 1u, kFmt, ADDR_MOD_6, 0u | 1u);  // t8: LM1_A (L5) @ addr 0, RWC+=2
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG3, kNegVa);
        TTI_SFP_STOCH_RND(kRndZero, 0, 9, p_sfpu::LREG2, p_sfpu::LREG6, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);
        for (uint32_t p = 0; p < n_rep; ++p) {
            TTI_REPLAY(0, 11, 0, 0);
        }
        TTI_REPLAY(11, 8, 0, 0);
    } else {
        constexpr float kPolyScale = 0.9995f;
        constexpr uint32_t kExpD0Bits = __builtin_bit_cast(uint32_t, 1.4148250f * kPolyScale);
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, kExpD0Bits & 0xFFFFu);
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, kExpD0Bits >> 16);
        // Prologue for pair 0 (14 cycles)
        TTI_SFPLOADMACRO((0u << 2) | 0u, kFmt, ADDR_MOD_7, 0u | 0u);  // t0: LM0_A (L0) @ addr 0
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_NEAREST, 0, 9, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);
        TTI_SFPLOADMACRO((1u << 2) | 3u, kFmt, ADDR_MOD_7, 2u | 0u);  // t6: LM0_B (L3) @ addr 2
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG2, kNegVa);
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPLOADMACRO((2u << 2) | 1u, kFmt, ADDR_MOD_6, 0u | 1u);  // t11: LM1_A (L5) @ addr 0, RWC+=2
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG11, p_sfpu::LREG5, 0);
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_NEAREST, 0, 9, p_sfpu::LREG3, p_sfpu::LREG4, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);
        for (uint32_t p = 0; p < n_rep; ++p) {
            TTI_REPLAY(0, 14, 0, 0);
        }
        TTI_REPLAY(14, 12, 0, 0);
    }
    ::_llk_math_eltwise_sfpu_done_();
}

#ifndef DISABLE_SFPLOADMACRO
// Multi-tile chained Blackhole Schraudolph SFPLOADMACRO exp (replays [0, 32) set up by exp_packthread_tile_init):
// eliminates per-tile start/STALLWAIT/drain/done overhead (~78 -> 64.5 cyc/tile).
static __attribute__((noinline, noclone)) void sol_exp_approx_packthread_batch(uint32_t num_tiles) {
    if (num_tiles == 0u) {
        return;
    }
    ::_llk_math_eltwise_sfpu_start_(0);
    const uint32_t n_rep = num_tiles * 2u;
    for (uint32_t p = 0; p < n_rep; ++p) {
        TTI_REPLAY(0, 32, 0, 0);
    }
    TTI_SFPNOP;
    TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5);
    TTI_SFPNOP;
    TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5);
    TTI_SFPNOP;
    TTI_SFPNOP;
    ::_llk_math_eltwise_sfpu_done_();
}
#endif
#endif

// Deterministic batch iterator over 128-bit union_exact_bits (must match sol_sdpa_reader.cpp verbatim).
template <uint32_t kMaxExactBlocks>
ALWI uint32_t sol_next_exact_batch(
    const uint32_t (&union_bits)[4], uint32_t active_blocks, uint32_t& cur, uint8_t (&batch_t)[kMaxExactBlocks]) {
    uint32_t cnt = 0;
    while (cur < active_blocks && cnt < kMaxExactBlocks) {
        const uint32_t w = cur >> 5;
        const uint32_t b = cur & 31u;
        const uint32_t rem = union_bits[w] >> b;
        if (rem == 0u) {
            cur = (w + 1u) << 5;
            continue;
        }
        const uint32_t tz = static_cast<uint32_t>(__builtin_ctz(rem));
        const uint32_t t = cur + tz;
        if (t >= active_blocks) {
            cur = active_blocks;
            break;
        }
        batch_t[cnt++] = static_cast<uint8_t>(t);
        cur = t + 1u;
    }
    return cnt;
}

// Pack a DEST batch of units into cb_qkt_im at off[g] + r * W[g] + unit_c0[u].
template <uint32_t Sq_chunk_t, uint32_t cb>
static __attribute__((noinline, noclone)) void sol_pack_units(
    const uint8_t* unit_g,
    const uint8_t* unit_c0,
    const uint8_t* unit_cw,
    uint32_t uu,
    const uint16_t* off,
    const uint8_t* W,
    uint32_t& pk_w) {
    uint32_t dst = 0;
    for (uint32_t u = 0; u < uu; ++u) {
        const uint32_t cw = unit_cw[u];
        const bool blocked = should_use_blocked_pack_width(cw);
        const uint32_t want = blocked ? cw : 1u;
        if (want != pk_w) {
            configure_pack_width(cb, want);
            pk_w = want;
        }
        const uint32_t g = unit_g[u];
        for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
            const uint32_t idx = off[g] + r * W[g] + unit_c0[u];
            if (blocked) {
                sdpa_pack_tile_ooo(dst, cb, idx);
                dst += cw;
            } else {
                for (uint32_t c = 0; c < cw; ++c) {
                    sdpa_pack_tile_ooo(dst++, cb, idx + c);
                }
            }
        }
    }
}

template <uint32_t kDst, uint32_t kMaxMembers>
struct SolStepState {
    const uint8_t* slots = nullptr;
    const uint8_t* run_cols = nullptr;
    const uint8_t* run_ws = nullptr;
    const uint8_t* n_runs = nullptr;
    const uint8_t* W = nullptr;
    const uint16_t* off = nullptr;
    uint32_t initialized_mask = 0;

    uint8_t unit_g[kDst];
    uint8_t unit_c0[kDst];
    uint8_t unit_cw[kDst];
    uint32_t uu = 0;
    uint32_t uu_tiles = 0;
    uint32_t pk_w = 0;

    uint8_t cbatch[kMaxMembers];
    uint32_t n_done = 0;
    uint32_t batch_idx = 0;
    bool batch_completes = false;
    bool sub_init_done = false;
    bool pv_replay_loaded = false;
    bool relu_on = false;
    bool l1_acc_on = false;
    uint32_t pv_stride = 0;
    bool mm_fmt = false;
    bool v_waited = false;
    bool use_exact_exp = false;
    bool use_lut_exp = false;
    uint32_t v_wait_tiles = 0;
    uint32_t s6_next = 0;
};

template <uint32_t Sq_chunk_t, uint32_t DHt, uint32_t pv_w, uint32_t cb_qkt_im, uint32_t cb_v_in, uint32_t cb_prev_out>
static __attribute__((noinline, noclone)) void sol_pv_member(
    const uint32_t slot,
    const bool acc,
    const uint32_t w,
    const uint32_t off_g,
    const uint8_t* run_cols,
    const uint8_t* run_ws,
    const uint32_t n_runs,
    uint32_t& pv_stride,
    bool& pv_replay_loaded,
    uint32_t& pk_w,
    bool& l1_acc_on) {
    // Row mode (fp32 DEST, kDst = 4 < 2 * DHt): one P row-tile x all DHt V columns per DEST half. Per k-tile the
    // unpacker then reads 1 P + DHt V tiles with one context round trip, instead of 2 x (1 P + pv_w V) with two.
    constexpr bool kRowMode = (pv_w < DHt) && (DHt <= compute_kernel_lib::DEST_AUTO_LIMIT);
    constexpr uint32_t mm_ct = kRowMode ? DHt : pv_w;
    constexpr uint32_t mm_rt = kRowMode ? 1u : Sq_chunk_t;
    constexpr uint32_t n_iter = kRowMode ? Sq_chunk_t : DHt / pv_w;
    if (!pv_replay_loaded) {
        sol_pv_mm_setup(cb_qkt_im, cb_v_in, false, mm_ct, mm_rt, w);
        pv_replay_loaded = true;
        pv_stride = w;
    } else if (pv_stride == 0u) {
        // Returning from S5 sub_bcast_cols: replay buffer [16, 32) is untouched, only reinit addrmods & unpack.
        sol_pv_mm_reinit_no_replay(cb_qkt_im, cb_v_in, false, mm_ct, mm_rt, w);
        pv_stride = w;
    } else if (pv_stride != w) {
        // Consecutive S6 member with different kt_dim w: MATH addrmods & replay are already valid, only update UNPACK.
        UNPACK((llk_unpack_AB_matmul_init(cb_qkt_im, cb_v_in, false, mm_ct, mm_rt, w)));
        pv_stride = w;
    }
    const bool blocked = should_use_blocked_pack_width(mm_ct);
    const uint32_t want = blocked ? mm_ct : 1u;
    const uint32_t out_row0 = slot * Sq_chunk_t;
    for (uint32_t it = 0; it < n_iter; ++it) {
        const uint32_t p_row = kRowMode ? it * w : 0u;
        const uint32_t v0 = kRowMode ? 0u : it * pv_w;
        tile_regs_acquire();
        uint32_t col = 0;
        for (uint32_t s = 0; s < n_runs; ++s) {
            const uint32_t rw = run_ws[s];
            for (uint32_t t = 0; t < rw; ++t) {
                sol_matmul_block(
                    cb_qkt_im,
                    cb_v_in,
                    off_g + p_row + col + t,
                    (static_cast<uint32_t>(run_cols[s]) + t) * DHt + v0,
                    0,
                    false,
                    mm_ct,
                    mm_rt,
                    w);
            }
            col += rw;
        }
        tile_regs_commit();
        tile_regs_wait();
        if (want != pk_w) {
            configure_pack_width(cb_prev_out, want);
            pk_w = want;
        }
        if (acc != l1_acc_on) {
            PACK((llk_pack_reconfig_l1_acc(acc ? 1 : 0)));
            l1_acc_on = acc;
        }
        for (uint32_t r = 0; r < mm_rt; ++r) {
            const uint32_t idx = (out_row0 + (kRowMode ? it : r)) * DHt + v0;
            if (blocked) {
                pack_tile<true>(r * mm_ct, cb_prev_out, idx);
            } else {
                for (uint32_t c = 0; c < mm_ct; ++c) {
                    sdpa_pack_tile_ooo(r * mm_ct + c, cb_prev_out, idx + c);
                }
            }
        }
        tile_regs_release();
    }
}

template <uint32_t Sq_chunk_t, uint32_t cb_qkt_im, uint32_t kDst, uint32_t kMaxMembers>
static __attribute__((noinline, noclone)) void sol_s1_flush(SolStepState<kDst, kMaxMembers>& st) {
    if (st.uu == 0) {
        return;
    }
    tile_regs_commit();
    tile_regs_wait();
    sol_pack_units<Sq_chunk_t, cb_qkt_im>(st.unit_g, st.unit_c0, st.unit_cw, st.uu, st.off, st.W, st.pk_w);
    tile_regs_release();
    st.uu = 0;
    st.uu_tiles = 0;
}

// Pack-thread 21-bit accurate exp_21f on Blackhole (16 instrs/iter, fits TRISC2 replay slots 0..15).
// Programs LREG12 = scale / ln(2), LREG13 = c2, LREG14 = bias_bf16 (127.0f = 0x42fe exact, 133.0f = 0x4305
// approx * 64, or 105.0f = 0x42d2 approx * 2^-22 matching Schraudolph's 2^-28 exact octaves), hoists
// polynomial coefficients LREG6/LREG7, and rounds FP32->BF16 RNE unconditionally so cb_qkt_im (BF16) and
// cb_sum_in (Float32) receive bit-identical P_bf16 with zero truncation bias.
template <uint32_t scale_fp32>
ALWI void sol_exp_21f_packthread_init(const uint16_t bias_bf16) {
#ifdef TRISC_PACK
    ckernel::sfpu::_init_sfpu_config_reg();
    ckernel::math::reset_counters(p_setrwc::SET_ABD_F);
    constexpr float kScale = __builtin_bit_cast(float, scale_fp32);
    constexpr float kLog2eScaled = kScale * 1.4426950408889634f;
    constexpr uint32_t kLog2eBits = __builtin_bit_cast(uint32_t, kLog2eScaled);
    // LREG12 = scale / ln(2) in full FP32
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, kLog2eBits & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, kLog2eBits >> 16);
    TTI_SFPCONFIG(0, p_sfpu::LREG12, 0);
    // LREG13 = c2 = 4.791750143340323e-15f (0x27aca418)
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0x27ac);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0xa418);
    TTI_SFPCONFIG(0, p_sfpu::LREG13, 0);
    // LREG14 = exponent bias (127.0f exact, 133.0f approx * 64, or 105.0f approx * 2^-22).
    if (bias_bf16 == 0x4305u) {
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0x4305);
    } else if (bias_bf16 == 0x42d2u) {
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0x42d2);
    } else {
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);
    }
    TTI_SFPCONFIG(0, p_sfpu::LREG14, 0);
    // Polynomial coefficients: LREG6 = c1 (7.83963549e-8f), LREG7 = c0 (1.0017248f)
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, 0x33a8);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, 0x5ada);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATA, 0x3c02);

    constexpr int kBodyLen = 16;
    ckernel::load_replay_buf(0, kBodyLen, [] {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG14, p_sfpu::LREG3, 0);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0x437f);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPEXEXP(0, p_sfpu::LREG3, p_sfpu::LREG1, 0);
        TTI_SFPEXMAN(0, p_sfpu::LREG3, p_sfpu::LREG0, 0);
        TTI_SFPSHFT(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPEXMAN_MOD1_PAD9);
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG6, p_sfpu::LREG2, 0);
        TTI_SFPGT(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 8);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG1, 0);
        TTI_SFPAND(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG0, 1);
        TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 2);
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_EVEN,
            0,
            p_sfpu::LCONST_0,
            p_sfpu::LREG0,
            p_sfpu::LREG0,
            sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    });
    TTI_SFPNOP;
#else
    (void)bias_bf16;
#endif
}

ALWI void sol_exp_21f_packthread_tile(const uint32_t idst) {
#ifdef TRISC_PACK
    constexpr int kBodyLen = 16;
    _llk_math_eltwise_unary_sfpu_params_(
        []() {
#pragma GCC unroll 8
            for (int d = 0; d < 32; ++d) {
                TTI_REPLAY(0, kBodyLen, 0, 0);
            }
        },
        idst,
        VectorMode::None);
#else
    (void)idst;
#endif
}

template <
    uint32_t Sq_chunk_t,
    uint32_t DHt,
    uint32_t pv_w,
    uint32_t scale_fp32,
    uint32_t kRunStride,
    uint32_t kDst,
    uint32_t kMaxMembers,
    uint32_t cb_qkt_im,
    uint32_t cb_v_in,
    uint32_t cb_prev_out>
static __attribute__((noinline, noclone)) void sol_s5_flush(SolStepState<kDst, kMaxMembers>& st, const bool final) {
    bool pv_pack_fmt = false;
    if (st.uu > 0) {
        tile_regs_commit();
        tile_regs_wait();
#if EXP_APPROX_MODE
        if (st.use_exact_exp) {
#ifdef ARCH_BLACKHOLE
            PACK((sol_exp_packthread_batch(st.uu_tiles, st.use_lut_exp)));
#else
            for (uint32_t i = 0; i < st.uu_tiles; ++i) {
                sol_exp_21f_packthread_tile(i);
            }
#endif
        } else {
            if (!st.relu_on) {
                PACK((llk_pack_relu_config(ReluConfig::zero())));
                st.relu_on = true;
            }
#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
            PACK((sol_exp_approx_packthread_batch(st.uu_tiles)));
#else
            constexpr int iterations = 32;
            constexpr VectorMode vector_mode_exp = VectorMode::None;
            for (uint32_t i = 0; i < st.uu_tiles; ++i) {
                exp_packthread_tile<true, false, InputClamping::None, iterations>(i, vector_mode_exp);
            }
#endif
        }
#else
#ifdef ARCH_BLACKHOLE
        PACK((sol_exp_packthread_batch(st.uu_tiles, st.use_lut_exp)));
#else
        for (uint32_t i = 0; i < st.uu_tiles; ++i) {
            sol_exp_21f_packthread_tile(i);
        }
#endif
#endif
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));

        // Pack P into cb_qkt_im only (row sums are computed once per subgroup in batched S6b P@col_identity).
        if (st.l1_acc_on) {
            PACK((llk_pack_reconfig_l1_acc(0)));
            st.l1_acc_on = false;
        }
        {
            uint32_t dst = 0;
            for (uint32_t u = 0; u < st.uu; ++u) {
                const uint32_t cw = st.unit_cw[u];
                const bool blocked = should_use_blocked_pack_width(cw);
                const uint32_t want = blocked ? cw : 1u;
                if (want != st.pk_w) {
                    configure_pack_width(cb_qkt_im, want);
                    st.pk_w = want;
                }
                const uint32_t g = st.unit_g[u];
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    const uint32_t idx = st.off[g] + r * st.W[g] + st.unit_c0[u];
                    if (blocked) {
                        pack_tile<true>(dst, cb_qkt_im, idx);
                        dst += cw;
                    } else {
                        for (uint32_t c = 0; c < cw; ++c) {
                            pack_tile<true>(dst++, cb_qkt_im, idx + c);
                        }
                    }
                }
            }
        }

        if (st.batch_completes) {
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
        }
        tile_regs_release();
        st.uu = 0;
        st.uu_tiles = 0;
        st.batch_completes = false;
        ++st.batch_idx;
    }
    while (st.s6_next < st.n_done && (final || static_cast<uint32_t>(st.cbatch[st.s6_next]) + 1u < st.batch_idx)) {
        const uint32_t g = st.s6_next;
#if EXP_APPROX_MODE
        if (st.relu_on) {
            PACK((llk_pack_relu_config(ReluConfig::none())));
            st.relu_on = false;
        }
#endif
        if (!pv_pack_fmt) {
            sdpa_maybe_pack_reconfig_data_format<cb_qkt_im, cb_prev_out>();
            pv_pack_fmt = true;
        }
        if (!st.v_waited) {
            CircularBuffer(cb_v_in).wait_front(st.v_wait_tiles);
            st.v_waited = true;
        }
        if (g == 0 || st.cbatch[g] != st.cbatch[g - 1]) {
            UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
        }
        if (!st.mm_fmt) {
            sdpa_maybe_reconfig_data_format<cb_qkt_im, cb_v_in, cb_qkt_im, cb_qkt_im>();
            st.mm_fmt = true;
        }
        st.sub_init_done = false;
        const uint32_t slot = st.slots[g];
        sol_pv_member<Sq_chunk_t, DHt, pv_w, cb_qkt_im, cb_v_in, cb_prev_out>(
            slot,
            ((st.initialized_mask >> slot) & 1u) != 0,
            st.W[g],
            st.off[g],
            st.run_cols + g * kRunStride,
            st.run_ws + g * kRunStride,
            st.n_runs[g],
            st.pv_stride,
            st.pv_replay_loaded,
            st.pk_w,
            st.l1_acc_on);
        ++st.s6_next;
    }
    if (final) {
        if (!pv_pack_fmt) {
            sdpa_maybe_pack_reconfig_data_format<cb_qkt_im, cb_prev_out>();
        }
    } else if (pv_pack_fmt) {
        sdpa_maybe_pack_reconfig_data_format<cb_prev_out, cb_qkt_im>();
    }
}

// Batched S6b: row-sum P @ cb_col_identity (LoFi: exact for 1.0 SrcA and matches PV's 6-bit SrcB on BF16 P)
// into Float32 cb_sum_in, batching kDst / Sq_chunk_t slots per tile_regs_acquire and blocked-packing Sq_chunk_t tiles/slot.
// Entry: unpacker in canonical (BF16, BF16), packer in Float32 (cb_sum_in). Exit: packer in Float32, l1_acc_on updated.
template <uint32_t Sq_chunk_t, uint32_t kDst, uint32_t cb_qkt_im, uint32_t cb_col_identity, uint32_t cb_sum_in>
static __attribute__((noinline, noclone)) void sol_s6b_sum_batched(
    const uint8_t* slots,
    const uint32_t n_slots,
    const uint8_t* W,
    const uint16_t* off,
    const uint32_t initialized_mask,
    bool& l1_acc_on) {
    constexpr uint32_t stat_slots_per_acq = kDst / Sq_chunk_t;
    const bool blocked = should_use_blocked_pack_width(Sq_chunk_t);
    configure_pack_width(cb_sum_in, blocked ? Sq_chunk_t : 1u);
    uint32_t s6b_w = W[0];
    sol_mm_init_fid<MathFidelity::LoFi>(cb_qkt_im, cb_col_identity, false, 1, Sq_chunk_t, s6b_w);
    for (uint32_t g0 = 0; g0 < n_slots; g0 += stat_slots_per_acq) {
        const uint32_t n_g = (n_slots - g0 < stat_slots_per_acq) ? (n_slots - g0) : stat_slots_per_acq;
        tile_regs_acquire();
        for (uint32_t gg = 0; gg < n_g; ++gg) {
            const uint32_t g = g0 + gg;
            const uint32_t w = W[g];
            if (w != s6b_w) {
                UNPACK((llk_unpack_AB_matmul_init(cb_qkt_im, cb_col_identity, false, 1, Sq_chunk_t, w)));
                s6b_w = w;
            }
            const uint32_t off_g = off[g];
            const uint32_t idst = gg * Sq_chunk_t;
            for (uint32_t t = 0; t < w; ++t) {
                sol_matmul_block_fid<MathFidelity::LoFi>(
                    cb_qkt_im, cb_col_identity, off_g + t, 0, idst, false, 1, Sq_chunk_t, w);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t gg = 0; gg < n_g; ++gg) {
            const uint32_t slot = slots[g0 + gg];
            const bool acc = ((initialized_mask >> slot) & 1u) != 0u;
            if (acc != l1_acc_on) {
                PACK((llk_pack_reconfig_l1_acc(acc ? 1 : 0)));
                l1_acc_on = acc;
            }
            const uint32_t out_row0 = slot * Sq_chunk_t;
            if (blocked) {
                sdpa_pack_tile_ooo(gg * Sq_chunk_t, cb_sum_in, out_row0);
            } else {
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    sdpa_pack_tile_ooo(gg * Sq_chunk_t + r, cb_sum_in, out_row0 + r);
                }
            }
        }
        tile_regs_release();
    }
}

// Normalizes one resident slot from the front of cb_prev_out & already-col-reduced Float32 cb_sum_in into bf16 cb_out.
// Canonical state (unpacker = bf16, packer = bf16) on entry and exit.
template <
    uint32_t Sq_chunk_t,
    uint32_t DHt,
    uint32_t cb_col_identity,
    uint32_t cb_recip_scratch,
    uint32_t cb_out,
    uint32_t cb_sum_in,
    uint32_t cb_prev_out>
static __attribute__((noinline, noclone)) void sol_normalize_slot() {
    (void)cb_col_identity;
    constexpr uint32_t kDst = compute_kernel_lib::DEST_AUTO_LIMIT;
    constexpr uint32_t batch = DHt < kDst ? DHt : kDst;
    for (uint32_t s = 0; s < Sq_chunk_t; ++s) {
        if (s == 0) {
            sdpa_maybe_reconfig_data_format<cb_recip_scratch, cb_sum_in, cb_recip_scratch, cb_recip_scratch>();
        } else {
            sdpa_maybe_reconfig_data_format<cb_prev_out, cb_sum_in, cb_recip_scratch, cb_recip_scratch>();
            sdpa_maybe_pack_reconfig_data_format<cb_out, cb_recip_scratch>();
        }
        copy_init(cb_sum_in);
        CircularBuffer(cb_sum_in).wait_front(1);
        CircularBuffer(cb_recip_scratch).reserve_back(1);
        tile_regs_acquire();
        copy_tile(cb_sum_in, 0, 0);
        recip_tile_init();
#ifdef ARCH_BLACKHOLE
        MATH((recip_tile(0, VectorMode::C)));
#else
        MATH((recip_tile_first_column_wh_idst0_direct()));
#endif
        tile_regs_commit();
        CircularBuffer(cb_sum_in).pop_front(1);
        tile_regs_wait();
        configure_single_tile_pack(cb_recip_scratch);
        pack_tile(0, cb_recip_scratch);
        tile_regs_release();
        CircularBuffer(cb_recip_scratch).push_back(1);

        sdpa_maybe_reconfig_data_format<cb_sum_in, cb_prev_out, cb_recip_scratch, cb_recip_scratch>();
        mul_bcast_cols_init(cb_prev_out, cb_recip_scratch);
        sdpa_maybe_pack_reconfig_data_format<cb_recip_scratch, cb_out>();
        CircularBuffer(cb_prev_out).wait_front(DHt);
        CircularBuffer(cb_recip_scratch).wait_front(1);
        CircularBuffer(cb_out).reserve_back(DHt);
        for (uint32_t base = 0; base < DHt; base += batch) {
            const uint32_t n = DHt - base < batch ? DHt - base : batch;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles_bcast_cols(cb_prev_out, cb_recip_scratch, base + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
        }
        CircularBuffer(cb_out).push_back(DHt);
        CircularBuffer(cb_recip_scratch).pop_front(1);
        CircularBuffer(cb_prev_out).pop_front(DHt);
    }
    sdpa_maybe_reconfig_data_format<cb_prev_out, cb_recip_scratch, cb_recip_scratch, cb_recip_scratch>();
    sdpa_maybe_pack_reconfig_data_format<cb_out, cb_recip_scratch>();
}

// Rescales one resident slot's BF16 output accumulator (cb_prev_out[slot]) and Float32 sum accumulator
// (cb_sum_in[slot]) by group-local BF16 alpha (cb_exp_max_diff[bcast_slot]).
// Entry/exit: canonical BF16 unpacker and packer formats.
template <
    uint32_t Sq_chunk_t,
    uint32_t DHt,
    uint32_t kDst,
    uint32_t cb_prev_out,
    uint32_t cb_sum_in,
    uint32_t cb_exp_max_diff>
static __attribute__((noinline, noclone)) void sol_rescale_slot(const uint32_t slot, const uint32_t bcast_slot) {
    constexpr uint32_t col_batch = (kDst / Sq_chunk_t < DHt) ? (kDst / Sq_chunk_t) : DHt;
    const uint32_t out_row0 = slot * Sq_chunk_t;
    const uint32_t bcast_row0 = bcast_slot * Sq_chunk_t;

    // 1. Rescale cb_prev_out[slot] by cb_exp_max_diff[bcast_slot].
    sdpa_maybe_reconfig_data_format<cb_exp_max_diff, cb_prev_out, cb_exp_max_diff, cb_exp_max_diff>();
    sdpa_maybe_pack_reconfig_data_format<cb_exp_max_diff, cb_prev_out>();
    mul_bcast_cols_init(cb_prev_out, cb_exp_max_diff);
    for (uint32_t col_base = 0; col_base < DHt; col_base += col_batch) {
        const uint32_t cur_cols = (DHt - col_base < col_batch) ? (DHt - col_base) : col_batch;
        tile_regs_acquire();
        uint32_t dst_index = 0;
        for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
            for (uint32_t c = 0; c < cur_cols; ++c) {
                mul_tiles_bcast_cols(
                    cb_prev_out, cb_exp_max_diff, (out_row0 + r) * DHt + col_base + c, bcast_row0 + r, dst_index++);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_contiguous_rows(cb_prev_out, out_row0, Sq_chunk_t, DHt, col_base, cur_cols);
        tile_regs_release();
    }

    // 2. Rescale Float32 cb_sum_in[slot] by BF16 cb_exp_max_diff[bcast_slot].
    sdpa_maybe_reconfig_data_format<cb_prev_out, cb_sum_in, cb_exp_max_diff, cb_exp_max_diff>();
    sdpa_maybe_pack_reconfig_data_format<cb_prev_out, cb_sum_in>();
    mul_bcast_cols_init(cb_sum_in, cb_exp_max_diff);
    tile_regs_acquire();
    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
        mul_tiles_bcast_cols(cb_sum_in, cb_exp_max_diff, out_row0 + r, bcast_row0 + r, r);
    }
    tile_regs_commit();
    tile_regs_wait();
    configure_single_tile_pack(cb_sum_in);
    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
        sdpa_pack_tile_ooo(r, cb_sum_in, out_row0 + r);
    }
    tile_regs_release();

    sdpa_maybe_reconfig_data_format<cb_sum_in, cb_exp_max_diff, cb_exp_max_diff, cb_exp_max_diff>();
    sdpa_maybe_pack_reconfig_data_format<cb_sum_in, cb_exp_max_diff>();
}

// Shared Blackhole streaming online-softmax + P@V + P@I engine (S2..S6b).
// Precondition:
//   - cb_qkt_im already holds scores at off[m] + r * W[m] + c, fronted and visible to UNPACK.
//   - Unpacker in canonical (cb_qkt_im, cb_qkt_im), packer in canonical cb_qkt_im.
//   - cb_max_in, cb_sum_in, cb_prev_out fronted at full pass capacity.
// Postcondition:
//   - Updates cb_max_in, cb_sum_in, cb_prev_out in place for all slots[0..n_slots-1].
//   - Waits cb_v_in (kv_slot_tiles) before first P@V if !v_waited, setting v_waited=true.
//   - Unpacker and packer restored to canonical (cb_qkt_im, cb_qkt_im) / cb_qkt_im.
template <
    uint32_t Sq_chunk_t,
    uint32_t DHt,
    uint32_t scale_fp32,
    uint32_t kRunStride,
    uint32_t kMaxGroupSlots,
    uint32_t cb_v_in,
    uint32_t cb_qkt_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_max_scratch,
    uint32_t cb_exp_max_diff,
    uint32_t cb_max_in,
    uint32_t cb_sum_in,
    uint32_t cb_prev_out,
    uint32_t kGroupStatsCap,
    uint32_t kExpDiffCap,
    uint32_t kKvSlotTiles>
static __attribute__((noinline, noclone)) void sol_softmax_pv_from_qkt(
    const uint8_t* slots,
    const uint32_t n_slots,
    const uint8_t* W,
    const uint16_t* off,
    const uint8_t* run_cols,
    const uint8_t* run_ws,
    const uint8_t* n_runs,
    const uint32_t initialized_mask,
    const bool apply_col_bias,
    bool& v_waited,
    const bool pop_v_after_s6) {
    constexpr uint32_t kDst = compute_kernel_lib::DEST_AUTO_LIMIT;
    constexpr uint32_t max_cols_per_acq = kDst / Sq_chunk_t;
    constexpr uint32_t pv_w = sol_find_pv_w(DHt, max_cols_per_acq);
    static_assert(DHt % pv_w == 0 && Sq_chunk_t * pv_w <= kDst, "pv_w must divide DHt and fit DEST");
    constexpr uint32_t stat_slots_per_acq = kDst / Sq_chunk_t;
    constexpr uint32_t alpha_slots_per_acq = kDst / (2 * Sq_chunk_t);
    static_assert(alpha_slots_per_acq >= 1, "alpha and new max of one slot must fit DEST together");
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;

    ASSERT(n_slots >= 1 && n_slots <= kMaxGroupSlots);
    const auto slot_init = [&](uint32_t g) -> bool { return ((initialized_mask >> slots[g]) & 1u) != 0; };
    const auto sidx = [&](uint32_t g, uint32_t r, uint32_t c) -> uint32_t { return off[g] + r * W[g] + c; };

    constexpr float kScale = __builtin_bit_cast(float, scale_fp32);
    constexpr float kLazyThrNum = 16.0f * 0.69314718055994531f;
    constexpr float kLazyThrRaw = kScale > kLazyThrNum / __FLT_MAX__ ? kLazyThrNum / kScale : __builtin_inff();
    constexpr uint16_t kLazyThrBits = static_cast<uint16_t>(__builtin_bit_cast(uint32_t, kLazyThrRaw) >> 16);
    static_assert(kLazyThrRaw > 0.0f, "lazy-rescale threshold requires positive scale");

    uint32_t n_init = 0;
    for (uint32_t g = 0; g < n_slots; ++g) {
        n_init += slot_init(g) ? 1u : 0u;
    }
    bool rescale = false;

    // ---- S2: row max over each member's W[g] columns, merged with stored max -> group-local cb_max_scratch ----
    // cb_max_in holds unshifted running maxima for both exact and approx branches; the approx branch's
    // +ln(64) weight is applied as an exact +6 exponent bias inside S5 exp (zero BF16 ULP loss).
    {
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        const uint32_t t_s2 = sol_cprof_clk();
#endif
        CircularBuffer(cb_max_scratch).reserve_back(kGroupStatsCap);
        configure_single_tile_pack(cb_max_scratch);
#ifdef ARCH_BLACKHOLE
        const auto kS2FullTile = ckernel::tensor_shape_from_num_faces(ckernel::MAX_FACE_R_DIM, 4u);
        PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_ROW, PackMode::Default>(cb_max_scratch)));
#endif
        uint32_t last_w = 0;
        for (uint32_t g0 = 0; g0 < n_slots; g0 += stat_slots_per_acq) {
            const uint32_t n_g = n_slots - g0 < stat_slots_per_acq ? n_slots - g0 : stat_slots_per_acq;
            tile_regs_acquire();
            bool any_init = false;
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                any_init |= slot_init(g0 + gg);
            }
            if (any_init) {
                if (last_w != 0) {
#ifdef ARCH_BLACKHOLE
                    MATH((llk_math_reduce_uninit()));
                    UNPACK((llk_unpack_AB_reduce_block_max_row_uninit_runtime(false, false)));
#else
                    reduce_block_max_row_uninit_runtime(cb_qkt_im, false, false);
#endif
                    last_w = 0;
                }
                sdpa_reduce_copy_tile_to_dst_init_short(cb_max_in);
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!slot_init(g0 + gg)) {
                        continue;
                    }
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        copy_tile(cb_max_in, slots[g0 + gg] * Sq_chunk_t + r, gg * Sq_chunk_t + r);
                    }
                }
            }
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                const uint32_t w = W[g0 + gg];
                if (w != last_w) {
                    if (last_w != 0) {
#ifdef ARCH_BLACKHOLE
                        MATH((llk_math_reduce_uninit()));
                        UNPACK((llk_unpack_AB_reduce_block_max_row_uninit_runtime(false, false)));
#else
                        reduce_block_max_row_uninit_runtime(cb_qkt_im, false, false);
#endif
                    }
#ifdef ARCH_BLACKHOLE
                    UNPACK((llk_unpack_AB_reduce_block_max_row_init_runtime<DST_ACCUM_MODE>(w, false, kS2FullTile)));
                    MATH((llk_math_reduce_block_max_row_init_runtime<DST_ACCUM_MODE>(
                        w, cb_qkt_im, cb_identity_scale_in, kS2FullTile)));
#else
                    reduce_block_max_row_init_runtime(cb_max_scratch, w, cb_qkt_im, cb_identity_scale_in, false);
#endif
                    last_w = w;
                }
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    reduce_block_max_row_runtime(
                        cb_qkt_im, cb_identity_scale_in, sidx(g0 + gg, r, 0), gg * Sq_chunk_t + r, false, false);
                }
            }
            if constexpr (kSolFuseExact) {
                MATH((sol_trunc_max_col0(n_g * Sq_chunk_t)));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    sdpa_pack_tile_ooo(gg * Sq_chunk_t + r, cb_max_scratch, (g0 + gg) * Sq_chunk_t + r);
                }
            }
            tile_regs_release();
        }
        if (last_w != 0) {
#ifdef ARCH_BLACKHOLE
            MATH((llk_math_reduce_uninit()));
            UNPACK((llk_unpack_AB_reduce_block_max_row_uninit_runtime(false, false)));
#else
            reduce_block_max_row_uninit_runtime(cb_qkt_im, false, false);
#endif
        }
#ifdef ARCH_BLACKHOLE
        PACK((llk_pack_reduce_mask_clear()));
#endif
        cb_push_back_hold_wr_ptr(cb_max_scratch, kGroupStatsCap);
        CircularBuffer(cb_max_scratch).wait_front(kGroupStatsCap);
        CircularBuffer(cb_exp_max_diff).reserve_back(kExpDiffCap);
        cb_push_back_hold_wr_ptr(cb_exp_max_diff, kExpDiffCap);
        CircularBuffer(cb_exp_max_diff).wait_front(kExpDiffCap);

        // ---- S2b: single-pass SFPU-reduced lazy-rescale growth check ----
        if (n_init > 0) {
#ifdef ARCH_BLACKHOLE
            uint32_t n_batches = 0;
            configure_single_tile_pack(cb_exp_max_diff);
            sub_init(cb_max_scratch, cb_max_in);
            for (uint32_t g = 0; g < n_slots;) {
                while (g < n_slots && !slot_init(g)) {
                    ++g;
                }
                if (g >= n_slots) {
                    break;
                }
                uint32_t nb_tiles = 0;
                tile_regs_acquire();
                for (; g < n_slots && nb_tiles + Sq_chunk_t <= kDst; ++g) {
                    if (!slot_init(g)) {
                        continue;
                    }
                    const uint32_t row0 = slots[g] * Sq_chunk_t;
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        sub_tiles(cb_max_scratch, cb_max_in, g * Sq_chunk_t + r, row0 + r, nb_tiles++);
                    }
                }
                MATH((sol_s2b_sfpu_reduce_col0(nb_tiles)));
                tile_regs_commit();
                tile_regs_wait();
                sdpa_pack_tile_ooo(0, cb_exp_max_diff, n_batches);
                tile_regs_release();
                ++n_batches;
            }
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
            uint32_t do_rescale = 0u;
            UNPACK({
                ckernel::tensix_sync();
                while (ckernel::semaphore_read(semaphore::PACK_DONE) == 0) {
                }
                t6_semaphore_get<>(semaphore::PACK_DONE);
                invalidate_l1_cache();
                for (uint32_t b = 0; b < n_batches; ++b) {
                    const volatile uint16_t* p = reinterpret_cast<const volatile uint16_t*>(
                        ckernel::get_tile_l1_byte_address(get_operand_id(cb_exp_max_diff), b));
                    if (static_cast<int16_t>(p[0]) > static_cast<int16_t>(kLazyThrBits) ||
                        static_cast<int16_t>(p[16]) > static_cast<int16_t>(kLazyThrBits) ||
                        static_cast<int16_t>(p[32]) > static_cast<int16_t>(kLazyThrBits) ||
                        static_cast<int16_t>(p[48]) > static_cast<int16_t>(kLazyThrBits)) {
                        do_rescale = 1u;
                        break;
                    }
                }
                ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, do_rescale);
                ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, do_rescale);
            });
            MATH((do_rescale = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId)));
            PACK((do_rescale = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId)));
            rescale = (do_rescale != 0u);
#else
            uint32_t nd = 0;
            configure_single_tile_pack(cb_exp_max_diff);
            sub_init(cb_max_scratch, cb_max_in);
            for (uint32_t g = 0; g < n_slots;) {
                while (g < n_slots && !slot_init(g)) {
                    ++g;
                }
                if (g >= n_slots) {
                    break;
                }
                uint32_t nb_tiles = 0;
                tile_regs_acquire();
                for (; g < n_slots && nb_tiles + Sq_chunk_t <= kDst; ++g) {
                    if (!slot_init(g)) {
                        continue;
                    }
                    const uint32_t row0 = slots[g] * Sq_chunk_t;
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        sub_tiles(cb_max_scratch, cb_max_in, g * Sq_chunk_t + r, row0 + r, nb_tiles++);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < nb_tiles; ++i) {
                    sdpa_pack_tile_ooo(i, cb_exp_max_diff, nd + i);
                }
                tile_regs_release();
                nd += nb_tiles;
            }
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
            tile_regs_acquire();
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_exp_max_diff, cb_identity_scale_in, cb_exp_max_diff);
            for (uint32_t i = 0; i < nd; ++i) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_exp_max_diff, cb_identity_scale_in, i, 0, 0);
            }
            reduce_uninit();
            tile_regs_commit();
            tile_regs_wait();
            configure_single_tile_pack(cb_exp_max_diff);
            sdpa_pack_tile_ooo(0, cb_exp_max_diff, 0);
            tile_regs_release();
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
            UNPACK({
                ckernel::tensix_sync();
                while (ckernel::semaphore_read(semaphore::PACK_DONE) == 0) {
                }
                t6_semaphore_get<>(semaphore::PACK_DONE);
                invalidate_l1_cache();
            });
            const uint32_t growth = ckernel::read_tile_value(cb_exp_max_diff, 0, 0);
            rescale = static_cast<int16_t>(growth & 0xFFFFu) > static_cast<int16_t>(kLazyThrBits);
#endif
        }

        // ---- S3 + S4: compute local alpha & update cb_max_in; when rescale, immediately rescale prev_out/sum ----
        // Fusing S4 inside the g0 loop lets cb_exp_max_diff stay compact (kExpDiffCap <= 4-8 tiles instead of 2*mg).
        if (rescale) {
            exp_packthread_tile_init<EXP_APPROX_MODE>();
        }
        bool need_max_sync = false;
        for (uint32_t g0 = 0; g0 < n_slots; g0 += alpha_slots_per_acq) {
            const uint32_t n_g = n_slots - g0 < alpha_slots_per_acq ? n_slots - g0 : alpha_slots_per_acq;
            uint32_t n_alpha = 0;
            uint32_t n_copy = 0;
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                const bool init = slot_init(g0 + gg);
                n_alpha += (rescale && init) ? 1u : 0u;
                n_copy += (rescale || !init) ? 1u : 0u;
            }
            if (n_copy == 0) {
                continue;
            }
            tile_regs_acquire();
            if (n_alpha > 0) {
                sub_init(cb_max_in, cb_max_scratch);
                uint32_t a = 0;
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!slot_init(g0 + gg)) {
                        continue;
                    }
                    const uint32_t row0 = slots[g0 + gg] * Sq_chunk_t;
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        sub_tiles(cb_max_in, cb_max_scratch, row0 + r, (g0 + gg) * Sq_chunk_t + r, a * Sq_chunk_t + r);
                    }
                    ++a;
                }
            }
            const uint32_t copy_base = n_alpha * Sq_chunk_t;
            copy_init(cb_max_scratch);
            {
                uint32_t c = 0;
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!rescale && slot_init(g0 + gg)) {
                        continue;
                    }
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        copy_tile(cb_max_scratch, (g0 + gg) * Sq_chunk_t + r, copy_base + c * Sq_chunk_t + r);
                    }
                    ++c;
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            if (n_alpha > 0) {
                for (uint32_t i = 0; i < copy_base; ++i) {
                    PACK((exp_tile_first_column<EXP_APPROX_MODE, scale_bf16>(i)));
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                configure_single_tile_pack(cb_exp_max_diff);
                for (uint32_t i = 0; i < copy_base; ++i) {
                    sdpa_pack_tile_ooo(i, cb_exp_max_diff, i);
                }
            }
            configure_single_tile_pack(cb_max_in);
            {
                uint32_t c = 0;
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!rescale && slot_init(g0 + gg)) {
                        continue;
                    }
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        sdpa_pack_tile_ooo(copy_base + c * Sq_chunk_t + r, cb_max_in, slots[g0 + gg] * Sq_chunk_t + r);
                    }
                    ++c;
                }
            }
            tile_regs_release();
            need_max_sync = true;

            if (n_alpha > 0) {
                PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
                UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
                UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
                need_max_sync = false;
                uint32_t a = 0;
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!slot_init(g0 + gg)) {
                        continue;
                    }
                    sol_rescale_slot<Sq_chunk_t, DHt, kDst, cb_prev_out, cb_sum_in, cb_exp_max_diff>(
                        slots[g0 + gg], a++);
                }
                if (g0 + n_g < n_slots) {
                    exp_packthread_tile_init<EXP_APPROX_MODE>();
                }
            }
        }
        if (need_max_sync) {
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
        }
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        // C_S2 covers S2 + S2b + S3/S4 (kept as one zone for the Tracy kernel config buffer budget).
        g_sol_cprof.s2 += static_cast<uint32_t>(sol_cprof_clk() - t_s2);
#endif
    }

    // ---- S5 + S6 + Batched S6b: interleaved pack-thread exp + P@V -> batched LoFi P@col_identity ----
    constexpr uint32_t cb_col_identity = get_named_compile_time_arg_val("cb_col_identity");
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    const uint32_t t_s5 = sol_cprof_clk();
#endif
    SolStepState<kDst, kMaxGroupSlots> st{};
    st.slots = slots;
    st.run_cols = run_cols;
    st.run_ws = run_ws;
    st.n_runs = n_runs;
    st.W = W;
    st.off = off;
    st.initialized_mask = initialized_mask;
    st.v_waited = v_waited;
    st.v_wait_tiles = kKvSlotTiles;

#if EXP_APPROX_MODE
    if (apply_col_bias) {
        // Approx branch: 177-cyc/tile LUT exp2 with a -22 octave bias (2^-22 = 64 * 2^-28 matches the exact
        // branch's Schraudolph 2^-28 scale). Quad-14 (225 cyc) was more accurate than needed for the LP bar; the
        // chained Schraudolph (64.5 cyc) is not accurate enough (RMSE/std 0.054 > 0.05 on approx_band, job 343056).
        st.use_exact_exp = true;
#ifdef ARCH_BLACKHOLE
        st.use_lut_exp = true;
        PACK((sol_exp_packthread_init<scale_fp32>(3u)));
#else
        sol_exp_21f_packthread_init<scale_fp32>(0x42d2u);
#endif
    } else {
        st.use_exact_exp = false;
        st.use_lut_exp = false;
        exp_packthread_tile_init<true, scale_fp32, InputClamping::None>();
        PACK({
            constexpr uint32_t kExpOctavesExact = 28;
            constexpr float exp_c_exact = 32500.818359375f - 256.0f * kExpOctavesExact;
            constexpr uint32_t exp_c_exact_bits = __builtin_bit_cast(uint32_t, exp_c_exact);
            TTI_SFPLOADI(0, 0xA, exp_c_exact_bits & 0xFFFF);
            TTI_SFPLOADI(0, 0x8, exp_c_exact_bits >> 16);
            TTI_SFPCONFIG(0, 13, 0);
        })
    }
#else
#ifdef ARCH_BLACKHOLE
    // Lossless: the approx branch keeps the 0.04%-error Quad-14 (the 0.76% LUT fails RMSE <= 0.01 on
    // approx-heavy cases, job 343030).
    st.use_lut_exp = !apply_col_bias;
    PACK((sol_exp_packthread_init<scale_fp32>(apply_col_bias ? 1u : 0u)));
#else
    sol_exp_21f_packthread_init<scale_fp32>(apply_col_bias ? 0x4305u : 0x42feu);
#endif
#endif
    {
        constexpr auto s5_flush = sol_s5_flush<
            Sq_chunk_t,
            DHt,
            pv_w,
            scale_fp32,
            kRunStride,
            kDst,
            kMaxGroupSlots,
            cb_qkt_im,
            cb_v_in,
            cb_prev_out>;
        for (uint32_t g = 0; g < n_slots; ++g) {
            const uint32_t w = W[g];
            for (uint32_t c0 = 0; c0 < w;) {
                const uint32_t cw = w - c0 < max_cols_per_acq ? w - c0 : max_cols_per_acq;
                if (st.uu_tiles + Sq_chunk_t * cw > kDst) {
                    s5_flush(st, false);
                }
                if (!st.sub_init_done) {
                    if (st.mm_fmt) {
                        sdpa_maybe_reconfig_data_format<cb_v_in, cb_qkt_im, cb_qkt_im, cb_qkt_im>();
                        st.mm_fmt = false;
                    }
                    sub_bcast_cols_init_short_custom(cb_qkt_im, cb_max_in, cw);
                    st.sub_init_done = true;
                    st.pv_stride = 0;
                }
                if (st.uu == 0) {
                    tile_regs_acquire();
                }
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    sub_tiles_bcast_cols_custom(
                        cb_qkt_im, cb_max_in, sidx(g, r, c0), slots[g] * Sq_chunk_t + r, st.uu_tiles + r * cw, cw);
                }
                st.unit_g[st.uu] = static_cast<uint8_t>(g);
                st.unit_c0[st.uu] = static_cast<uint8_t>(c0);
                st.unit_cw[st.uu] = static_cast<uint8_t>(cw);
                ++st.uu;
                st.uu_tiles += Sq_chunk_t * cw;
                c0 += cw;
            }
            st.cbatch[g] = static_cast<uint8_t>(st.batch_idx);
            st.batch_completes = true;
            st.n_done = g + 1;
        }
        s5_flush(st, true);
    }
#if EXP_APPROX_MODE
    if (st.relu_on) {
        PACK((llk_pack_relu_config(ReluConfig::none())));
        st.relu_on = false;
    }
#endif
#ifdef ARCH_BLACKHOLE
#if EXP_APPROX_MODE
    if (st.use_exact_exp) {
        PACK((sol_exp_packthread_uninit(st.use_lut_exp)));
    }
#else
    PACK((sol_exp_packthread_uninit(st.use_lut_exp)));
#endif
#endif
    v_waited = st.v_waited;
    if (st.mm_fmt) {
        sdpa_maybe_reconfig_data_format<cb_v_in, cb_qkt_im, cb_qkt_im, cb_qkt_im>();
    }
    if (pop_v_after_s6) {
        // Early-pop cb_v_in immediately after S6 (hardware-pipelined via STALL_THCON/UNPACK).
        CircularBuffer(cb_v_in).pop_front(kKvSlotTiles);
    }
    // s5_flush(st, true) leaves packer in cb_prev_out (compile-time no-op -> cb_sum_in on bf16/HiFi2).
    sdpa_maybe_pack_reconfig_data_format<cb_prev_out, cb_sum_in>();
    sol_s6b_sum_batched<Sq_chunk_t, kDst, cb_qkt_im, cb_col_identity, cb_sum_in>(
        slots, n_slots, W, off, initialized_mask, st.l1_acc_on);
    if (st.l1_acc_on) {
        PACK((llk_pack_reconfig_l1_acc(0)));
        st.l1_acc_on = false;
    }
    sdpa_maybe_pack_reconfig_data_format<cb_sum_in, cb_qkt_im>();
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    // C_S5_S6 covers S5 + S6 + S6b (one zone for the Tracy kernel config buffer budget).
    g_sol_cprof.s5_s6 += static_cast<uint32_t>(sol_cprof_clk() - t_s5);
#endif

    CircularBuffer(cb_max_scratch).pop_front(kGroupStatsCap);
    CircularBuffer(cb_exp_max_diff).pop_front(kExpDiffCap);
}

// Step 4 exact batch group step: S1 (Q @ K^T) -> optional key_bias -> S2..S6 (sol_softmax_pv_from_qkt).
template <
    uint32_t Sq_chunk_t,
    uint32_t DHt,
    uint32_t kMaxExactBlocks,
    uint32_t scale_fp32,
    uint32_t kMaxGroupSlots,
    uint32_t cb_q_in,
    uint32_t cb_kt_in,
    uint32_t cb_v_in,
    uint32_t cb_qkt_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_max_scratch,
    uint32_t cb_exp_max_diff,
    uint32_t cb_max_in,
    uint32_t cb_sum_in,
    uint32_t cb_prev_out,
    uint32_t cb_key_bias,
    uint32_t kQkCap,
    uint32_t kGroupStatsCap,
    uint32_t kExpDiffCap,
    uint32_t kKvSlotTiles>
static __attribute__((noinline, noclone)) void sol_exact_group_step(
    const uint8_t* slots,
    const uint32_t n_slots,
    const uint8_t* W,
    const uint8_t* run_cols,
    const uint8_t* run_ws,
    const uint8_t* n_runs,
    const uint32_t initialized_mask,
    const uint32_t batch_tiles,
    const uint8_t* bias_cols,
    const uint32_t n_bias,
    bool& v_waited,
    const bool is_last_group) {
    constexpr uint32_t kDst = compute_kernel_lib::DEST_AUTO_LIMIT;
    constexpr uint32_t kRunStride = (kMaxExactBlocks + 1u) / 2u;
    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t max_cols_per_acq = kDst / Sq_chunk_t;

    constexpr uint32_t pv_w = sol_find_pv_w(DHt, max_cols_per_acq);
    constexpr uint32_t cb_col_identity = get_named_compile_time_arg_val("cb_col_identity");
    constexpr auto s5_flush = sol_s5_flush<
        Sq_chunk_t,
        DHt,
        pv_w,
        scale_fp32,
        kRunStride,
        kDst,
        kMaxGroupSlots,
        cb_qkt_im,
        cb_v_in,
        cb_prev_out>;

    uint16_t off[kMaxGroupSlots];
    uint32_t total = 0;
    uint32_t slot_bits = 0;
    for (uint32_t g = 0; g < n_slots; ++g) {
        off[g] = static_cast<uint16_t>(total);
        total += Sq_chunk_t * W[g];
        slot_bits |= 1u << slots[g];
    }
    ASSERT(total <= kQkCap);

    // Fused: every member already has a running max, so S = QK^T - m_old is formed in fp32 DEST (one extra
    // k-step max_tile @ (-1 column)^T), exponentiated in place on TRISC2 and packed once as P (S2..S4 skipped,
    // m stays m_old exactly as the lazy rescale does for growth <= 16 ln2). An even batch width keeps every unit at
    // cw = 2 tiles, so the unpacker stays in reuse-A mode for both the QK^T and the -m k-step.
    const bool fused = kSolFuseExact && n_bias == 0u && (batch_tiles & 1u) == 0u &&
                       (initialized_mask & slot_bits) == slot_bits;

    CircularBuffer(cb_qkt_im).reserve_back(kQkCap);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    const uint32_t t_s1 = sol_cprof_clk();
    g_sol_cprof.subgrps += fused ? 0x10000u : 1u;
#endif
    sdpa_maybe_reconfig_data_format<cb_qkt_im, cb_kt_in, cb_qkt_im, cb_q_in>();

    SolStepState<kDst, kMaxGroupSlots> st{};
    st.W = W;
    st.off = off;
    st.sub_init_done = true;
    if constexpr (kSolFuseExact) {
        if (fused) {
            cb_push_back_hold_wr_ptr(cb_qkt_im, kQkCap);
            CircularBuffer(cb_qkt_im).wait_front(kQkCap);
            st.slots = slots;
            st.run_cols = run_cols;
            st.run_ws = run_ws;
            st.n_runs = n_runs;
            st.initialized_mask = initialized_mask;
            st.v_waited = v_waited;
            st.v_wait_tiles = kKvSlotTiles;
            st.use_lut_exp = true;
            PACK((sol_exp_packthread_init<scale_fp32>(0u)));
        }
    }
    {
        uint32_t mm_cw = 0;
        for (uint32_t g = 0; g < n_slots; ++g) {
            uint32_t col = 0;
            for (uint32_t s = 0; s < n_runs[g]; ++s) {
                const uint32_t rc = run_cols[g * kRunStride + s];
                const uint32_t rw = run_ws[g * kRunStride + s];
                for (uint32_t q0 = 0; q0 < rw;) {
                    const uint32_t cw = (rw - q0) < max_cols_per_acq ? (rw - q0) : max_cols_per_acq;
                    if (st.uu_tiles + Sq_chunk_t * cw > kDst) {
                        if (fused) {
                            s5_flush(st, false);
                        } else {
                            sol_s1_flush<Sq_chunk_t, cb_qkt_im, kDst, kMaxGroupSlots>(st);
                        }
                    }
                    if (st.uu == 0) {
                        tile_regs_acquire();
                    }
                    if (kSolFuseExact && !st.sub_init_done) {
                        // A P@V ran since the last QK^T: restore the transposed QK^T unpack/addrmod state (the HiFi
                        // no-MOP replay image is shared by both matmuls).
                        if (st.mm_fmt) {
                            sdpa_maybe_reconfig_data_format<cb_v_in, cb_kt_in, cb_qkt_im, cb_q_in>();
                            st.mm_fmt = false;
                        }
                        sol_pv_mm_reinit_no_replay(cb_q_in, cb_kt_in, true, cw, Sq_chunk_t, DHt);
                        st.sub_init_done = true;
                        st.pv_stride = 0;
                        mm_cw = cw;
                    } else if (cw != mm_cw) {
                        if constexpr (
                            (sdpa_matmul_fidelity_set && sdpa_matmul_fidelity == MathFidelity::LoFi) ||
                            sdpa_compute_lofi) {
                            sol_mm_init(cb_q_in, cb_kt_in, true, cw, Sq_chunk_t, DHt);
                        } else if (mm_cw == 0u) {
                            sol_mm_init(cb_q_in, cb_kt_in, true, cw, Sq_chunk_t, DHt);
                        } else {
                            // HiFi no-MOP addrmods and replay image are independent of ct_dim=cw; only update UNPACK.
                            UNPACK((llk_unpack_AB_matmul_init(cb_q_in, cb_kt_in, true, cw, Sq_chunk_t, DHt)));
                        }
                        mm_cw = cw;
                    }
                    uint32_t in0 = static_cast<uint32_t>(slots[g]) * q_chunk_tiles;
                    uint32_t in1 = rc + q0;
                    for (uint32_t d = 0; d < DHt; ++d) {
                        sol_matmul_block(cb_q_in, cb_kt_in, in0, in1, st.uu_tiles, true, cw, Sq_chunk_t, DHt);
                        in0++;
                        in1 += batch_tiles;
                    }
                    if constexpr (kSolFuseExact) {
                        if (fused) {
                            // DEST[r][c] += max_tile[slot, r] @ (-1 column)^T = -m_old[row] on every column.
                            // kt_dim = 1 strides the reuse-A unpack over the consecutive per-row max tiles.
                            // The -1 tile sits in SrcA with an all-zero mantissa, so phase 0 alone is exact
                            // (the host only enables the fused path with a HiFi matmul fidelity).
                            if constexpr (MM_THROTTLE == 0) {
                                sol_matmul_block_phase0(
                                    cb_max_in,
                                    cb_col_identity,
                                    static_cast<uint32_t>(slots[g]) * Sq_chunk_t,
                                    1u,
                                    st.uu_tiles,
                                    cw,
                                    Sq_chunk_t,
                                    1u);
                            } else {
                                sol_matmul_block(
                                    cb_max_in,
                                    cb_col_identity,
                                    static_cast<uint32_t>(slots[g]) * Sq_chunk_t,
                                    1u,
                                    st.uu_tiles,
                                    true,
                                    cw,
                                    Sq_chunk_t,
                                    1u);
                            }
                        }
                    }
                    st.unit_g[st.uu] = static_cast<uint8_t>(g);
                    st.unit_c0[st.uu] = static_cast<uint8_t>(col + q0);
                    st.unit_cw[st.uu] = static_cast<uint8_t>(cw);
                    ++st.uu;
                    st.uu_tiles += Sq_chunk_t * cw;
                    q0 += cw;
                }
                col += rw;
            }
            // Members' P@V interleaves with the next members' QK^T (PV of g runs once its last P batch is packed).
            st.cbatch[g] = static_cast<uint8_t>(st.batch_idx);
            st.batch_completes = true;
            st.n_done = g + 1;
        }
        if (fused) {
            if constexpr (kSolFusedEarlyKPop) {
                // Every QK^T is issued: release K before the trailing P@V so the Reader can start the next K.
                if (is_last_group) {
                    CircularBuffer(cb_kt_in).pop_front(kKvSlotTiles);
                }
            }
            s5_flush(st, true);
        } else {
            sol_s1_flush<Sq_chunk_t, cb_qkt_im, kDst, kMaxGroupSlots>(st);
        }
    }
    if constexpr (kSolFuseExact) {
        if (fused) {
            PACK((sol_exp_packthread_uninit(true)));
            v_waited = st.v_waited;
            if (st.mm_fmt) {
                sdpa_maybe_reconfig_data_format<cb_v_in, cb_qkt_im, cb_qkt_im, cb_qkt_im>();
            } else {
                sdpa_maybe_reconfig_data_format<cb_kt_in, cb_qkt_im, cb_q_in, cb_qkt_im>();
            }
            if (is_last_group) {
                if constexpr (!kSolFusedEarlyKPop) {
                    CircularBuffer(cb_kt_in).pop_front(kKvSlotTiles);
                }
                CircularBuffer(cb_v_in).pop_front(kKvSlotTiles);
            }
            sdpa_maybe_pack_reconfig_data_format<cb_prev_out, cb_sum_in>();
            sol_s6b_sum_batched<Sq_chunk_t, kDst, cb_qkt_im, cb_col_identity, cb_sum_in>(
                slots, n_slots, W, off, initialized_mask, st.l1_acc_on);
            if (st.l1_acc_on) {
                PACK((llk_pack_reconfig_l1_acc(0)));
            }
            sdpa_maybe_pack_reconfig_data_format<cb_sum_in, cb_qkt_im>();
            CircularBuffer(cb_qkt_im).pop_front(kQkCap);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
            g_sol_cprof.s5_s6 += static_cast<uint32_t>(sol_cprof_clk() - t_s1);
#endif
            return;
        }
    }
    if (is_last_group) {
        // Early-pop cb_kt_in immediately after S1 so Reader can prefetch the next batch's K
        // while S2..S6b run (enables zero-stall 1x KV buffering on 8-block batches).
        CircularBuffer(cb_kt_in).pop_front(kKvSlotTiles);
    }
    sdpa_maybe_reconfig_data_format<cb_kt_in, cb_qkt_im, cb_q_in, cb_qkt_im>();

    if (n_bias > 0) {
        begin_mask_l1_accumulate<false>(cb_qkt_im, cb_key_bias);
        for (uint32_t e = 0; e < n_bias; ++e) {
            const uint32_t bc = bias_cols[e];
            for (uint32_t g = 0; g < n_slots; ++g) {
                uint32_t col = 0;
                for (uint32_t s = 0; s < n_runs[g]; ++s) {
                    const uint32_t rc = run_cols[g * kRunStride + s];
                    const uint32_t rw = run_ws[g * kRunStride + s];
                    if (bc >= rc && bc < rc + rw) {
                        for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                            l1_acc_tile_run(cb_key_bias, e, cb_qkt_im, off[g] + r * W[g] + col + (bc - rc), 1);
                        }
                        break;
                    }
                    col += rw;
                }
            }
        }
        end_mask_l1_accumulate();
        if (is_last_group) {
            CircularBuffer(cb_key_bias).pop_front(1u);
        }
    }

    cb_push_back_hold_wr_ptr(cb_qkt_im, kQkCap);
    CircularBuffer(cb_qkt_im).wait_front(kQkCap);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    g_sol_cprof.s1 += static_cast<uint32_t>(sol_cprof_clk() - t_s1);
#endif

    sol_softmax_pv_from_qkt<
        Sq_chunk_t,
        DHt,
        scale_fp32,
        kRunStride,
        kMaxGroupSlots,
        cb_v_in,
        cb_qkt_im,
        cb_identity_scale_in,
        cb_max_scratch,
        cb_exp_max_diff,
        cb_max_in,
        cb_sum_in,
        cb_prev_out,
        kGroupStatsCap,
        kExpDiffCap,
        kKvSlotTiles>(
        slots,
        n_slots,
        W,
        off,
        run_cols,
        run_ws,
        n_runs,
        initialized_mask,
        /*apply_col_bias=*/false,
        v_waited,
        is_last_group);

    CircularBuffer(cb_qkt_im).pop_front(kQkCap);
}

// Unified single-pass Algorithm 1 per-pooled-chunk compute driver (Steps 1, 3, and 4).
template <
    uint32_t Sq_chunk_t,
    uint32_t DHt,
    uint32_t C_t,
    uint32_t kMaxExactBlocks,
    uint32_t kMaxExactTiles,
    uint32_t scale_fp32,
    uint32_t resident_slots,
    uint32_t proxy_group_slots,
    uint32_t max_group_slots,
    uint32_t kQkCap,
    uint32_t kExpDiffCap,
    uint32_t cb_q_in,
    uint32_t cb_kt_in,
    uint32_t cb_v_in,
    uint32_t cb_qkt_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_max_scratch,
    uint32_t cb_exp_max_diff,
    uint32_t cb_max_in,
    uint32_t cb_sum_in,
    uint32_t cb_prev_out,
    uint32_t cb_q_avg_row,
    uint32_t cb_proxy_scores,
    uint32_t cb_pooled_bias,
    uint32_t cb_key_bias,
    uint32_t cb_route_plan>
void sol_process_pooled_chunk(
    const uint32_t n_res,
    const uint32_t tail_slot_mask,
    const uint32_t ring_id,
    const uint32_t pc,
    const uint32_t nb,
    const uint32_t shard_tokens,
    const uint32_t logical_n,
    uint32_t& initialized) {
    constexpr uint32_t kDst = compute_kernel_lib::DEST_AUTO_LIMIT;
    constexpr uint32_t kRunStride = (kMaxExactBlocks + 1u) / 2u;
    constexpr uint32_t kBlockTokens = Sq_chunk_t * 32;
    constexpr uint32_t kC = C_t * 32;
    constexpr uint32_t kKvSlotTiles = kMaxExactTiles * DHt;
    constexpr uint32_t kGroupStatsCap = max_group_slots * Sq_chunk_t;
    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t max_stilde_cols = kDst / Sq_chunk_t;
    static_assert(max_stilde_cols >= 1 && C_t <= kDst, "S_tilde slice and proxy row must fit DEST");
    static_assert(proxy_group_slots <= max_group_slots && max_group_slots <= kMaxResidentSlots);

    const uint32_t blk_start = pc * kC;
    const uint32_t rem_blocks = nb - blk_start;
    const uint32_t active_blocks = rem_blocks < kC ? rem_blocks : kC;
    const uint32_t active_t = (active_blocks + 31u) / 32u;

    // ==================== STEPS 1 & 3 (Batched Step 1 + Step 3, sub-grouped by proxy_group_slots) ====================
    CircularBuffer(cb_kt_in).wait_front(kKvSlotTiles);
    bool vc_waited = false;
    const volatile uint32_t* plan_l1 = nullptr;

    for (uint32_t pg0 = 0; pg0 < n_res; pg0 += proxy_group_slots) {
        const uint32_t n_pg = (n_res - pg0 < proxy_group_slots) ? (n_res - pg0) : proxy_group_slots;
        const bool is_last_pg = (pg0 + n_pg >= n_res);

#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        const uint32_t t_st1 = sol_cprof_clk();
#endif
        CircularBuffer(cb_qkt_im).reserve_back(kQkCap);
        cb_push_back_hold_wr_ptr(cb_qkt_im, kQkCap);
        CircularBuffer(cb_qkt_im).wait_front(kQkCap);

        // 1a. Batched S_tilde[0..n_pg-1] = Q[pg0+lg] @ KC^T with ONE format reconfig,
        //     c0 outer / lg inner (at most 2 matmul/pack inits), and ONE PACK_DONE barrier.
        sdpa_maybe_reconfig_data_format<cb_qkt_im, cb_kt_in, cb_qkt_im, cb_q_in>();
        for (uint32_t c0 = 0; c0 < active_t; c0 += max_stilde_cols) {
            const uint32_t cw = (active_t - c0 < max_stilde_cols) ? (active_t - c0) : max_stilde_cols;
            const bool is_last_c0 = (c0 + cw >= active_t);
            sol_mm_init(cb_q_in, cb_kt_in, true, cw, Sq_chunk_t, DHt);
            configure_row_pack_width(cb_qkt_im, cw);
            for (uint32_t lg = 0; lg < n_pg; ++lg) {
                const uint32_t g = pg0 + lg;
                tile_regs_acquire();
                uint32_t in0 = g * q_chunk_tiles;
                uint32_t in1 = c0;
                for (uint32_t d = 0; d < DHt; ++d) {
                    sol_matmul_block(cb_q_in, cb_kt_in, in0, in1, 0, true, cw, Sq_chunk_t, DHt);
                    in0++;
                    in1 += active_t;
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_contiguous_rows_nocfg(cb_qkt_im, lg * Sq_chunk_t, Sq_chunk_t, active_t, c0, cw);
                if (is_last_c0 && (lg + 1u == n_pg)) {
                    PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
                }
                tile_regs_release();
            }
        }
        // Early-pop KC right after the last sub-group's 1a completes (before 1b proxy_scores!).
        if (is_last_pg) {
            CircularBuffer(cb_kt_in).pop_front(kKvSlotTiles);
        }

        // 1b. Batched proxy_scores[0..n_pg-1] = q_avg_row[g] @ S_tilde[lg] with ONE PACK_DONE barrier,
        //     ONE format reconfig, ONE HiFi2 sol_mm_init_fid, and ONE pack config.
        UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
        UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
        sdpa_maybe_reconfig_data_format<cb_kt_in, cb_qkt_im, cb_q_in, cb_q_avg_row>();
        sol_mm_init_fid<MathFidelity::HiFi2>(cb_q_avg_row, cb_qkt_im, false, active_t, 1, Sq_chunk_t);
        configure_single_tile_pack(cb_proxy_scores);

        for (uint32_t lg = 0; lg < n_pg; ++lg) {
            const uint32_t g = pg0 + lg;
            CircularBuffer(cb_proxy_scores).reserve_back(C_t);
            const uint32_t q_avg_base = ((tail_slot_mask >> g) & 1u) ? 2u : 0u;
            const uint32_t s_base = lg * Sq_chunk_t * active_t;
            tile_regs_acquire();
            for (uint32_t k = 0; k < Sq_chunk_t; ++k) {
                sol_matmul_block_fid<MathFidelity::HiFi2>(
                    cb_q_avg_row, cb_qkt_im, q_avg_base + k, s_base + k * active_t, 0, false, active_t, 1, Sq_chunk_t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < active_t; ++t) {
                sdpa_pack_tile_ooo(t, cb_proxy_scores, t);
            }
            tile_regs_release();
            CircularBuffer(cb_proxy_scores).push_back(C_t);
        }

        // Step 3: Approximate Softmax on this sub-group (reuses S_tilde in cb_qkt_im!).
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        const uint32_t t_st3 = sol_cprof_clk();
        g_sol_cprof.step1 += static_cast<uint32_t>(t_st3 - t_st1);
#endif
        CircularBuffer(cb_route_plan).wait_front(1);
        plan_l1 = reinterpret_cast<const volatile uint32_t*>(ckernel::get_tile_address(cb_route_plan, 0));
        invalidate_l1_cache();
        const uint32_t sub_has_approx_mask = plan_l1[0];
        if (!is_last_pg) {
            CircularBuffer(cb_route_plan).pop_front(1);
        }

        if (sub_has_approx_mask != 0u) {
            configure_single_tile_pack(cb_qkt_im);
            unary_bcast_init<BroadcastType::ROW>(cb_pooled_bias);
            PACK((llk_pack_reconfig_l1_acc(1)));
            uint8_t ap_slots[proxy_group_slots];
            uint8_t ap_W[proxy_group_slots];
            uint16_t ap_off[proxy_group_slots];
            uint8_t ap_run_cols[proxy_group_slots * kRunStride];
            uint8_t ap_run_ws[proxy_group_slots * kRunStride];
            uint8_t ap_n_runs[proxy_group_slots];
            uint32_t n_ap = 0;

            for (uint32_t lg = 0; lg < n_pg; ++lg) {
                if (((sub_has_approx_mask >> lg) & 1u) == 0u) {
                    continue;
                }
                CircularBuffer(cb_pooled_bias).wait_front(C_t);
                tile_regs_acquire();
                for (uint32_t j = 0; j < active_t; ++j) {
                    unary_bcast<BroadcastType::ROW>(cb_pooled_bias, j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    const uint32_t out_base = (lg * Sq_chunk_t + r) * active_t;
                    for (uint32_t j = 0; j < active_t; ++j) {
                        sdpa_pack_tile_ooo(j, cb_qkt_im, out_base + j);
                    }
                }
                tile_regs_release();
                CircularBuffer(cb_pooled_bias).pop_front(C_t);

                ap_slots[n_ap] = static_cast<uint8_t>(pg0 + lg);
                ap_W[n_ap] = static_cast<uint8_t>(active_t);
                ap_off[n_ap] = static_cast<uint16_t>(lg * Sq_chunk_t * active_t);
                ap_run_cols[n_ap * kRunStride] = 0;
                ap_run_ws[n_ap * kRunStride] = static_cast<uint8_t>(active_t);
                ap_n_runs[n_ap] = 1;
                ++n_ap;
            }
            end_mask_l1_accumulate();
            unary_bcast_uninit<BroadcastType::ROW>(cb_pooled_bias);
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));

            sol_softmax_pv_from_qkt<
                Sq_chunk_t,
                DHt,
                scale_fp32,
                kRunStride,
                max_group_slots,
                cb_v_in,
                cb_qkt_im,
                cb_identity_scale_in,
                cb_max_scratch,
                cb_exp_max_diff,
                cb_max_in,
                cb_sum_in,
                cb_prev_out,
                kGroupStatsCap,
                kExpDiffCap,
                kKvSlotTiles>(
                ap_slots,
                n_ap,
                ap_W,
                ap_off,
                ap_run_cols,
                ap_run_ws,
                ap_n_runs,
                initialized,
                /*apply_col_bias=*/true,
                vc_waited,
                /*pop_v_after_s6=*/is_last_pg);
            initialized |= (sub_has_approx_mask << pg0);
        } else if (is_last_pg) {
            if (!vc_waited) {
                CircularBuffer(cb_v_in).wait_front(kKvSlotTiles);
                vc_waited = true;
            }
            CircularBuffer(cb_v_in).pop_front(kKvSlotTiles);
        }
        CircularBuffer(cb_qkt_im).pop_front(kQkCap);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        g_sol_cprof.step3 += static_cast<uint32_t>(sol_cprof_clk() - t_st3);
#endif
    }

    // ==================== STEP 4: Exact K/V Inner Loop ====================
    uint32_t union_exact_bits[4];
    for (uint32_t w = 0; w < 4; ++w) {
        union_exact_bits[w] = plan_l1[1 + w];
    }
    uint32_t cur = 0;
    uint8_t batch_t[kMaxExactBlocks];
    while (true) {
        const uint32_t nb_blk = sol_next_exact_batch<kMaxExactBlocks>(union_exact_bits, active_blocks, cur, batch_t);
        if (nb_blk == 0u) {
            break;
        }
        uint8_t blk_tiles[kMaxExactBlocks];
        uint8_t blk_col0[kMaxExactBlocks];
        uint8_t bias_cols[kMaxExactBlocks];
        uint32_t batch_tiles = 0;
        uint32_t n_bias = 0;
        for (uint32_t j = 0; j < nb_blk; ++j) {
            const uint32_t k_local_blk = blk_start + static_cast<uint32_t>(batch_t[j]);
            const uint32_t len_j =
                sparse_blocks::geometric_len<kBlockTokens>(shard_tokens, logical_n, nb, ring_id, k_local_blk);
            const uint32_t bt = (len_j + 31u) / 32u;
            blk_col0[j] = static_cast<uint8_t>(batch_tiles);
            blk_tiles[j] = static_cast<uint8_t>(bt);
            if (len_j % 32u != 0u) {
                bias_cols[n_bias++] = static_cast<uint8_t>(batch_tiles + bt - 1u);
            }
            batch_tiles += bt;
        }

        // Collect active resident slots and merge contiguous kept exact blocks into runs.
        // At most (kMaxExactBlocks + 1) / 2 non-adjacent runs can exist per slot.
        uint8_t m_slots[resident_slots];
        uint8_t m_width[resident_slots];
        uint8_t m_nruns[resident_slots];
        uint8_t m_cols[resident_slots * kRunStride];
        uint8_t m_ws[resident_slots * kRunStride];
        uint32_t n_group = 0;

        for (uint32_t g = 0; g < n_res; ++g) {
            const volatile uint32_t* sbits = plan_l1 + 5u + g * 4u;
            uint32_t cnt = 0;
            uint32_t width = 0;
            bool prev_kept = false;
            for (uint32_t j = 0; j < nb_blk; ++j) {
                const uint32_t t = batch_t[j];
                const bool kept = ((sbits[t >> 5] >> (t & 31u)) & 1u) != 0u;
                if (kept) {
                    if (prev_kept) {
                        m_ws[n_group * kRunStride + cnt - 1] += blk_tiles[j];
                    } else {
                        m_cols[n_group * kRunStride + cnt] = blk_col0[j];
                        m_ws[n_group * kRunStride + cnt] = blk_tiles[j];
                        ++cnt;
                    }
                    width += blk_tiles[j];
                }
                prev_kept = kept;
            }
            if (cnt == 0u) {
                continue;
            }
            m_slots[n_group] = static_cast<uint8_t>(g);
            m_width[n_group] = static_cast<uint8_t>(width);
            m_nruns[n_group] = static_cast<uint8_t>(cnt);
            ++n_group;
        }

#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        const uint32_t t_wk = sol_cprof_clk();
#endif
        CircularBuffer(cb_kt_in).wait_front(kKvSlotTiles);
        if (n_bias > 0u) {
            CircularBuffer(cb_key_bias).wait_front(1u);
        }
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        g_sol_cprof.wait_k += static_cast<uint32_t>(sol_cprof_clk() - t_wk);
#endif

        bool v_batch_waited = false;
        if (n_group > 0u) {
            // Sort active members by width (stable insertion sort) so equal widths share MOP setup.
            const auto swap8 = [](uint8_t* arr, uint32_t a, uint32_t b) {
                const uint8_t tmp = arr[a];
                arr[a] = arr[b];
                arr[b] = tmp;
            };
            // Fused builds sort not-yet-initialized members last so they form their own groups and do not send
            // initialized members back through the S1 -> L1 -> S2..S5 path.
            const auto sort_key = [&](uint32_t j) -> uint32_t {
                if constexpr (kSolFuseExact) {
                    return m_width[j] | ((((initialized >> m_slots[j]) & 1u) ^ 1u) << 8);
                } else {
                    return m_width[j];
                }
            };
            for (uint32_t i = 1; i < n_group; ++i) {
                for (uint32_t j = i; j > 0 && sort_key(j - 1) > sort_key(j); --j) {
                    swap8(m_slots, j - 1, j);
                    swap8(m_width, j - 1, j);
                    swap8(m_nruns, j - 1, j);
                    for (uint32_t s = 0; s < kRunStride; ++s) {
                        swap8(m_cols, (j - 1) * kRunStride + s, j * kRunStride + s);
                        swap8(m_ws, (j - 1) * kRunStride + s, j * kRunStride + s);
                    }
                }
            }

            uint32_t g0 = 0;
            while (g0 < n_group) {
                uint32_t g1 = g0;
                uint32_t tiles = 0;
                while (g1 < n_group && (g1 - g0) < max_group_slots && tiles + Sq_chunk_t * m_width[g1] <= kQkCap &&
                       (sort_key(g1) >> 8) == (sort_key(g0) >> 8)) {
                    tiles += Sq_chunk_t * m_width[g1];
                    ++g1;
                }
                ASSERT(g1 > g0);
                const bool is_last_group = (g1 == n_group);
                sol_exact_group_step<
                    Sq_chunk_t,
                    DHt,
                    kMaxExactBlocks,
                    scale_fp32,
                    max_group_slots,
                    cb_q_in,
                    cb_kt_in,
                    cb_v_in,
                    cb_qkt_im,
                    cb_identity_scale_in,
                    cb_max_scratch,
                    cb_exp_max_diff,
                    cb_max_in,
                    cb_sum_in,
                    cb_prev_out,
                    cb_key_bias,
                    kQkCap,
                    kGroupStatsCap,
                    kExpDiffCap,
                    kKvSlotTiles>(
                    m_slots + g0,
                    g1 - g0,
                    m_width + g0,
                    m_cols + g0 * kRunStride,
                    m_ws + g0 * kRunStride,
                    m_nruns + g0,
                    initialized,
                    batch_tiles,
                    bias_cols,
                    n_bias,
                    v_batch_waited,
                    is_last_group);
                for (uint32_t m = g0; m < g1; ++m) {
                    initialized |= 1u << m_slots[m];
                }
                g0 = g1;
            }
        } else {
            CircularBuffer(cb_kt_in).pop_front(kKvSlotTiles);
            CircularBuffer(cb_v_in).wait_front(kKvSlotTiles);
            CircularBuffer(cb_v_in).pop_front(kKvSlotTiles);
            if (n_bias > 0u) {
                CircularBuffer(cb_key_bias).pop_front(1u);
            }
        }
    }

    CircularBuffer(cb_route_plan).pop_front(1);
}

}  // namespace sol_sdpa_compute
