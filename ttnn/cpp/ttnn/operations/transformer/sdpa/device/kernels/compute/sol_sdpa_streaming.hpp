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
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

#ifdef ARCH_BLACKHOLE
constexpr uint32_t MIN_BLOCKED_PACK_TILES = 4;
#else
constexpr uint32_t MIN_BLOCKED_PACK_TILES = 8;
#endif
ALWI bool should_use_blocked_pack_width(uint32_t pack_width) { return pack_width >= MIN_BLOCKED_PACK_TILES; }

#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sdpa_streaming_common.hpp"

namespace sol_sdpa_compute {

constexpr uint32_t kMaxResidentSlots = 16;

#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
struct SolComputeProf {
    uint64_t step1 = 0;
    uint64_t step3 = 0;
    uint64_t wait_k = 0;
    uint64_t s1 = 0;
    uint64_t s2 = 0;
    uint64_t s2b = 0;
    uint64_t s3_s4 = 0;
    uint64_t s5_s6 = 0;
    uint64_t s6b = 0;
    uint64_t subgrps = 0;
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

ALWI void sol_pv_mm_setup(
    uint32_t in0_cb, uint32_t in1_cb, bool transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    if constexpr ((sdpa_matmul_fidelity_set && sdpa_matmul_fidelity == MathFidelity::LoFi) || sdpa_compute_lofi) {
        sol_mm_init(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim);
    } else {
        UNPACK((llk_unpack_AB_matmul_init(in0_cb, in1_cb, transpose, ct_dim, rt_dim, kt_dim)));
        if constexpr (sdpa_matmul_fidelity_set) {
            MATH((matmul_configure_addrmod_reinit<sdpa_matmul_fidelity, MM_THROTTLE>(
                transpose, 32, 32, 32, 32, false)));
        } else {
            MATH((matmul_configure_addrmod_reinit<MATH_FIDELITY, MM_THROTTLE>(transpose, 32, 32, 32, 32, false)));
        }
        MATH((math::reset_counters(p_setrwc::SET_ABD_F)));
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
#endif

// Fast 2-vector-interleaved Blackhole SFPU exp(v * scale) on TRISC2 (PACK thread).
// Computes 2^z = 2^n * poly(u) with z_b = max(v * (scale / ln2) + 126.5, 0), n = clamp(round(z_b), 0, 255),
// u = z_b - n in [-0.5, +0.5], poly(u) = d0 + u * (d1 + u * d2) in [1.0, 2.0), setexp(n, poly).
// Max relative error 0.177% (< 0.25 BF16 ULP, PCC >= 0.99999, RMSE/std <= 0.005) for both FP32 & BF16 DEST;
// 22 cycles per 2 vectors = 11 cyc/vec = 352 cyc/tile (3.4x faster than FP32 exp, 1.8x faster than exp_21f_bf16).
#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
template <uint32_t scale_fp32>
static __attribute__((noinline, noclone)) void sol_exp_packthread_init() {
    constexpr float kScale = __builtin_bit_cast(float, scale_fp32);
    constexpr uint32_t kInvLn2ScaledBits = __builtin_bit_cast(uint32_t, kScale * 1.4426950408889634f);
    constexpr uint32_t kExpD2Bits = __builtin_bit_cast(uint32_t, 0.3377000f);
    constexpr uint32_t kExpBiasBits = __builtin_bit_cast(uint32_t, 126.5f);

    TTI_SFPCONFIG(0, 0xF, 1);  // Reset SFPU LaneConfig (EXCHANGE_SRCB_SRCC=0, ENABLE_DEST_INDEX=0)
    // Ensure LCONST_neg1 (LREG11) = -1.0f
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0xBF80);
    TTI_SFPCONFIG(0, p_sfpu::LCONST_neg1, 0);
    // LREG12 = scale / ln2
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, kInvLn2ScaledBits & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, kInvLn2ScaledBits >> 16);
    TTI_SFPCONFIG(0, p_sfpu::LREG12, 0);
    // LREG13 = d2 = 0.3377f
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, kExpD2Bits & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, kExpD2Bits >> 16);
    TTI_SFPCONFIG(0, p_sfpu::LREG13, 0);
    // LREG14 = 126.5f
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, kExpBiasBits & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, kExpBiasBits >> 16);
    TTI_SFPCONFIG(0, p_sfpu::LREG14, 0);

    // Record exact 20-instruction 2-vector-interleaved body into TRISC2 replay buffer slots [0, 20).
    constexpr uint32_t kFmt = 0u;  // MOD0_FMT_SRCB: auto FP32 or BF16 per ALU_ACC_CTRL_SFPU_Fp32_enabled
    ckernel::load_replay_buf(0, 20, [] {
        TTI_SFPLOAD(p_sfpu::LREG0, kFmt, ADDR_MOD_7, 0);
        TTI_SFPLOAD(p_sfpu::LREG3, kFmt, ADDR_MOD_7, 2);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG14, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG12, p_sfpu::LREG14, p_sfpu::LREG3, 0);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LCONST_0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LCONST_0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_NEAREST, 0, 9, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_NEAREST, 0, 9, p_sfpu::LREG3, p_sfpu::LREG4, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPCAST(p_sfpu::LREG4, p_sfpu::LREG5, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LCONST_neg1, p_sfpu::LREG0, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LCONST_neg1, p_sfpu::LREG3, p_sfpu::LREG3, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG6, p_sfpu::LREG2, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG13, p_sfpu::LREG6, p_sfpu::LREG5, 0);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LREG7, p_sfpu::LREG2, 0);
        TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG5, 0);
        TTI_SFPSETEXP(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);
        TTI_SFPSETEXP(0, p_sfpu::LREG5, p_sfpu::LREG4, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, kFmt, ADDR_MOD_6, 0);
        TTI_SFPSTORE(p_sfpu::LREG4, kFmt, ADDR_MOD_6, 0);
    });
}

static __attribute__((noinline, noclone)) void sol_exp_packthread_batch(uint32_t num_tiles) {
    constexpr uint32_t kExpD1Bits = __builtin_bit_cast(uint32_t, 0.9951000f);
    constexpr uint32_t kExpD0Bits = __builtin_bit_cast(uint32_t, 1.4148250f);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, kExpD1Bits & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, kExpD1Bits >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, kExpD0Bits & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, kExpD0Bits >> 16);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        ::_llk_math_eltwise_sfpu_start_(i);
#pragma GCC unroll 16
        for (uint32_t p = 0; p < 16; ++p) {
            TTI_REPLAY(0, 20, 0, 0);
        }
        ::_llk_math_eltwise_sfpu_done_();
    }
}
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
    uint32_t init_cw = 0;
    uint32_t pv_stride = 0;
    bool mm_fmt = false;
    bool v_waited = false;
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
    uint32_t& pk_w) {
    if (pv_stride != w) {
        sol_pv_mm_setup(cb_qkt_im, cb_v_in, false, pv_w, Sq_chunk_t, w);
        pv_stride = w;
    }
    const bool blocked = should_use_blocked_pack_width(pv_w);
    const uint32_t want = blocked ? pv_w : 1u;
    const uint32_t out_row0 = slot * Sq_chunk_t;
    for (uint32_t v0 = 0; v0 < DHt; v0 += pv_w) {
        tile_regs_acquire();
        uint32_t col = 0;
        for (uint32_t s = 0; s < n_runs; ++s) {
            const uint32_t rw = run_ws[s];
            for (uint32_t t = 0; t < rw; ++t) {
                sol_matmul_block(
                    cb_qkt_im,
                    cb_v_in,
                    off_g + col + t,
                    (static_cast<uint32_t>(run_cols[s]) + t) * DHt + v0,
                    0,
                    false,
                    pv_w,
                    Sq_chunk_t,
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
        PACK((llk_pack_reconfig_l1_acc(acc ? 1 : 0)));
        for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
            const uint32_t idx = (out_row0 + r) * DHt + v0;
            if (blocked) {
                sdpa_pack_tile_ooo(r * pv_w, cb_prev_out, idx);
            } else {
                for (uint32_t c = 0; c < pv_w; ++c) {
                    sdpa_pack_tile_ooo(r * pv_w + c, cb_prev_out, idx + c);
                }
            }
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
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
    if (st.uu > 0) {
        tile_regs_commit();
        tile_regs_wait();
#if EXP_APPROX_MODE
        PACK((llk_pack_relu_config(ReluConfig::zero())));
        constexpr int iterations = 32;
        constexpr VectorMode vector_mode_exp = VectorMode::None;
        for (uint32_t i = 0; i < st.uu_tiles; ++i) {
            exp_packthread_tile<true, false, InputClamping::None, iterations>(i, vector_mode_exp);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        sol_pack_units<Sq_chunk_t, cb_qkt_im>(st.unit_g, st.unit_c0, st.unit_cw, st.uu, st.off, st.W, st.pk_w);
        PACK((llk_pack_relu_config(ReluConfig::none())));
#else
#ifdef ARCH_BLACKHOLE
        PACK((sol_exp_packthread_batch(st.uu_tiles)));
#else
        if constexpr (DST_ACCUM_MODE) {
            constexpr uint16_t scale_bf16_rne =
                static_cast<uint16_t>((scale_fp32 + 0x7FFFu + ((scale_fp32 >> 16) & 1u)) >> 16);
            for (uint32_t i = 0; i < st.uu_tiles; ++i) {
                exp_packthread_tile<false, true, InputClamping::None, 8>(i, VectorMode::RC, scale_bf16_rne);
            }
        } else {
            for (uint32_t i = 0; i < st.uu_tiles; ++i) {
                exp_packthread_tile<false, false, InputClamping::None, 8>(i, VectorMode::RC);
            }
        }
#endif
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        sol_pack_units<Sq_chunk_t, cb_qkt_im>(st.unit_g, st.unit_c0, st.unit_cw, st.uu, st.off, st.W, st.pk_w);
#endif
        if (st.batch_completes) {
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
        }
        tile_regs_release();
        st.uu = 0;
        st.uu_tiles = 0;
        st.batch_completes = false;
        ++st.batch_idx;
    }
    bool pv_pack_fmt = false;
    while (st.s6_next < st.n_done && (final || static_cast<uint32_t>(st.cbatch[st.s6_next]) + 1u < st.batch_idx)) {
        const uint32_t g = st.s6_next;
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
        st.init_cw = 0;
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
            st.pk_w);
        ++st.s6_next;
    }
    if (pv_pack_fmt) {
        sdpa_maybe_pack_reconfig_data_format<cb_prev_out, cb_qkt_im>();
    }
}

// Normalizes one resident slot from the front of Float32 cb_prev_out & cb_sum_in into bf16 cb_out.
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
    constexpr uint32_t kDst = compute_kernel_lib::DEST_AUTO_LIMIT;
    constexpr uint32_t batch = DHt < kDst ? DHt : kDst;
    CircularBuffer(cb_col_identity).wait_front(1);
    sdpa_maybe_reconfig_data_format<cb_recip_scratch, cb_sum_in, cb_recip_scratch, cb_recip_scratch>();
    for (uint32_t s = 0; s < Sq_chunk_t; ++s) {
        copy_init(cb_sum_in);
        CircularBuffer(cb_sum_in).wait_front(1);
        CircularBuffer(cb_recip_scratch).reserve_back(1);
        tile_regs_acquire();
        copy_tile(cb_sum_in, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        if (s > 0) {
            sdpa_maybe_pack_reconfig_data_format<cb_out, cb_recip_scratch>();
        }
        configure_single_tile_pack(cb_recip_scratch);
        pack_tile(0, cb_recip_scratch);
        tile_regs_release();
        CircularBuffer(cb_recip_scratch).push_back(1);
        CircularBuffer(cb_sum_in).pop_front(1);

        sdpa_maybe_reconfig_data_format<cb_sum_in, cb_col_identity, cb_recip_scratch, cb_recip_scratch>();
        matmul_block_init(cb_recip_scratch, cb_col_identity, 0, 1, 1, 1);
        CircularBuffer(cb_recip_scratch).wait_front(1);
        tile_regs_acquire();
        matmul_block(cb_recip_scratch, cb_col_identity, 0, 0, 0, 0, 1, 1, 1);
        recip_tile_init();
#ifdef ARCH_BLACKHOLE
        MATH((recip_tile(0, VectorMode::C)));
#else
        MATH((recip_tile_first_column_wh_idst0_direct()));
#endif
        tile_regs_commit();
        CircularBuffer(cb_recip_scratch).pop_front(1);
        CircularBuffer(cb_recip_scratch).reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_recip_scratch);
        tile_regs_release();
        CircularBuffer(cb_recip_scratch).push_back(1);

        sdpa_maybe_reconfig_data_format<cb_col_identity, cb_prev_out, cb_recip_scratch, cb_recip_scratch>();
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

// Shared Blackhole streaming online-softmax + P@V + P@I engine (S2..S6b).
// Precondition:
//   - cb_qkt_im already holds scores at off[m] + r * W[m] + c, fronted and visible to UNPACK.
//   - Unpacker in canonical (cb_qkt_im, cb_qkt_im), packer in canonical cb_qkt_im.
//   - cb_max_in, cb_sum_in, cb_prev_out fronted at full pass capacity.
// Postcondition:
//   - Updates cb_max_in, cb_sum_in, cb_prev_out in place for all slots[0..n_slots-1].
//   - Waits cb_v_in (kv_slot_tiles) before first P@V (caller pops cb_v_in and cb_qkt_im).
//   - Unpacker and packer restored to canonical (cb_qkt_im, cb_qkt_im) / cb_qkt_im.
template <
    uint32_t Sq_chunk_t,
    uint32_t DHt,
    uint32_t scale_fp32,
    uint32_t kRunStride,
    uint32_t cb_v_in,
    uint32_t cb_qkt_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_sum_identity,
    uint32_t cb_max_scratch,
    uint32_t cb_exp_max_diff,
    uint32_t cb_max_in,
    uint32_t cb_sum_in,
    uint32_t cb_prev_out,
    uint32_t kStatsCap,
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
    const bool pop_v_after_s6) {
    constexpr uint32_t kDst = compute_kernel_lib::DEST_AUTO_LIMIT;
    constexpr uint32_t max_cols_per_acq = kDst / Sq_chunk_t;
    constexpr uint32_t pv_w = sol_find_pv_w(DHt, max_cols_per_acq);
    static_assert(DHt % pv_w == 0 && Sq_chunk_t * pv_w <= kDst, "pv_w must divide DHt and fit DEST");
    constexpr uint32_t stat_slots_per_acq = kDst / Sq_chunk_t;
    constexpr uint32_t alpha_slots_per_acq = kDst / (2 * Sq_chunk_t);
    static_assert(alpha_slots_per_acq >= 1, "alpha and new max of one slot must fit DEST together");
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;

    ASSERT(n_slots >= 1 && n_slots <= kMaxResidentSlots);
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

    // ---- S2: row max over each member's W[g] columns, merged with stored max -> cb_max_scratch ----
    {
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        const uint32_t t_s2 = sol_cprof_clk();
#endif
        CircularBuffer(cb_max_scratch).reserve_back(kStatsCap);
        configure_single_tile_pack(cb_max_scratch);
        constexpr float kLogBlockOverScale = 4.1588830833596715f / kScale;
        constexpr uint32_t kLogBlockOverScaleBits = __builtin_bit_cast(uint32_t, kLogBlockOverScale);
        constexpr uint32_t kNegLogBlockOverScaleBits = __builtin_bit_cast(uint32_t, -kLogBlockOverScale);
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
                    reduce_block_max_row_uninit_runtime(cb_qkt_im, false, false);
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
                if (apply_col_bias) {
                    // Convert stored unified max m_eff -> unshifted S_tilde units (m_eff - ln(64)/scale) in FP32
                    // before merging with unshifted S_tilde row max.
                    binop_with_scalar_tile_init();
                    for (uint32_t gg = 0; gg < n_g; ++gg) {
                        if (!slot_init(g0 + gg)) {
                            continue;
                        }
                        for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                            add_unary_tile(gg * Sq_chunk_t + r, kNegLogBlockOverScaleBits, VectorMode::C);
                        }
                    }
                    MATH(TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU));
                }
            }
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                const uint32_t w = W[g0 + gg];
                if (w != last_w) {
                    if (last_w != 0) {
                        reduce_block_max_row_uninit_runtime(cb_qkt_im, false, false);
                    }
                    reduce_block_max_row_init_runtime(cb_max_scratch, w, cb_qkt_im, cb_identity_scale_in, false);
                    last_w = w;
                }
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    reduce_block_max_row_runtime(
                        cb_qkt_im, cb_identity_scale_in, sidx(g0 + gg, r, 0), gg * Sq_chunk_t + r, false, false);
                }
            }
            if (apply_col_bias) {
                // Shift merged max back to unified m_eff units (+ln(64)/scale) in FP32.
                binop_with_scalar_tile_init();
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        add_unary_tile(gg * Sq_chunk_t + r, kLogBlockOverScaleBits, VectorMode::C);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    sdpa_pack_tile_ooo(gg * Sq_chunk_t + r, cb_max_scratch, slots[g0 + gg] * Sq_chunk_t + r);
                }
            }
            tile_regs_release();
        }
        if (last_w != 0) {
            reduce_block_max_row_uninit_runtime(cb_qkt_im, false, false);
        }
        cb_push_back_hold_wr_ptr(cb_max_scratch, kStatsCap);
        CircularBuffer(cb_max_scratch).wait_front(kStatsCap);
        CircularBuffer(cb_exp_max_diff).reserve_back(kStatsCap);
        cb_push_back_hold_wr_ptr(cb_exp_max_diff, kStatsCap);
        CircularBuffer(cb_exp_max_diff).wait_front(kStatsCap);

        // ---- S2b: single-pass SFPU-reduced lazy-rescale growth check ----
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        const uint32_t t_s2b = sol_cprof_clk();
        g_sol_cprof.s2 += static_cast<uint32_t>(t_s2b - t_s2);
#endif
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
                        sub_tiles(cb_max_scratch, cb_max_in, row0 + r, row0 + r, nb_tiles++);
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
                        sub_tiles(cb_max_scratch, cb_max_in, row0 + r, row0 + r, nb_tiles++);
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

        // ---- S3: compute alpha (if rescale) & update cb_max_in ----
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        const uint32_t t_s3 = sol_cprof_clk();
        g_sol_cprof.s2b += static_cast<uint32_t>(t_s3 - t_s2b);
#endif
        if (rescale) {
            exp_packthread_tile_init<EXP_APPROX_MODE>();
        }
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
                        sub_tiles(cb_max_in, cb_max_scratch, row0 + r, row0 + r, a * Sq_chunk_t + r);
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
                        copy_tile(cb_max_scratch, slots[g0 + gg] * Sq_chunk_t + r, copy_base + c * Sq_chunk_t + r);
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
                uint32_t a = 0;
                for (uint32_t gg = 0; gg < n_g; ++gg) {
                    if (!slot_init(g0 + gg)) {
                        continue;
                    }
                    for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                        sdpa_pack_tile_ooo(a * Sq_chunk_t + r, cb_exp_max_diff, slots[g0 + gg] * Sq_chunk_t + r);
                    }
                    ++a;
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
        }
        if (rescale || n_init < n_slots) {
            PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
            UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
        }

        // ---- S4: rescale Float32 output & sum accumulators in place ----
        if (rescale) {
            sdpa_maybe_reconfig_data_format<cb_qkt_im, cb_prev_out, cb_qkt_im, cb_exp_max_diff>();
            sdpa_maybe_pack_reconfig_data_format<cb_qkt_im, cb_prev_out>();
            for (uint32_t g = 0; g < n_slots; ++g) {
                if (!slot_init(g)) {
                    continue;
                }
                salad_correct_fused<Sq_chunk_t, DHt, kDst>(
                    cb_prev_out, cb_sum_in, cb_exp_max_diff, cb_prev_out, cb_sum_in, slots[g], slots[g], slots[g]);
            }
            sdpa_maybe_reconfig_data_format<cb_prev_out, cb_qkt_im, cb_exp_max_diff, cb_qkt_im>();
            sdpa_maybe_pack_reconfig_data_format<cb_prev_out, cb_qkt_im>();
        }
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        g_sol_cprof.s3_s4 += static_cast<uint32_t>(sol_cprof_clk() - t_s3);
#endif
    }

    // ---- S5 + S6: interleaved pack-thread exp + P@V ----
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    const uint32_t t_s5 = sol_cprof_clk();
#endif
    if (apply_col_bias) {
        // Compute m_for_approx = cb_max_in - ln(64)/scale in FP32 into cb_max_scratch so S5 subtracts
        // O(1) values directly from unshifted S_tilde (zero BF16 mantissa loss from +ln(64)/scale).
        constexpr float kNegLogBlockOverScale = -4.1588830833596715f / kScale;
        constexpr uint32_t kNegLogBlockOverScaleBits = __builtin_bit_cast(uint32_t, kNegLogBlockOverScale);
        configure_single_tile_pack(cb_max_scratch);
        for (uint32_t g0 = 0; g0 < n_slots; g0 += stat_slots_per_acq) {
            const uint32_t n_g = n_slots - g0 < stat_slots_per_acq ? n_slots - g0 : stat_slots_per_acq;
            tile_regs_acquire();
            copy_init(cb_max_in);
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    copy_tile(cb_max_in, slots[g0 + gg] * Sq_chunk_t + r, gg * Sq_chunk_t + r);
                }
            }
            binop_with_scalar_tile_init();
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    add_unary_tile(gg * Sq_chunk_t + r, kNegLogBlockOverScaleBits, VectorMode::C);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    sdpa_pack_tile_ooo(gg * Sq_chunk_t + r, cb_max_scratch, slots[g0 + gg] * Sq_chunk_t + r);
                }
            }
            tile_regs_release();
        }
        PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
        UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
        UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
    }

    SolStepState<kDst, kMaxResidentSlots> st{};
    st.slots = slots;
    st.run_cols = run_cols;
    st.run_ws = run_ws;
    st.n_runs = n_runs;
    st.W = W;
    st.off = off;
    st.initialized_mask = initialized_mask;
    st.v_wait_tiles = kKvSlotTiles;

#if EXP_APPROX_MODE
    exp_packthread_tile_init<true, scale_fp32, InputClamping::None>();
    PACK({
        constexpr uint32_t kExpOctaves = 28;
        constexpr float exp_c = 32500.818359375f - 256.0f * kExpOctaves;
        constexpr uint32_t exp_c_bits = __builtin_bit_cast(uint32_t, exp_c);
        TTI_SFPLOADI(0, 0xA, exp_c_bits & 0xFFFF);
        TTI_SFPLOADI(0, 0x8, exp_c_bits >> 16);
        TTI_SFPCONFIG(0, 13, 0);
    })
#else
#ifdef ARCH_BLACKHOLE
    PACK((sol_exp_packthread_init<scale_fp32>()));
#else
    exp_packthread_tile_init<false, scale_fp32, InputClamping::None>();
    if constexpr (!DST_ACCUM_MODE) {
        PACK({
            // Program LREG12 = scale * (1 / ln2) in full FP32 so exact exp_21f_bf16 computes exp(val * scale)
            // directly on the pack thread with <1 BF16 ULP accuracy.
            constexpr float log2e_scaled = kScale * 1.4426950408889634f;
            constexpr uint32_t log2e_bits = __builtin_bit_cast(uint32_t, log2e_scaled);
            TTI_SFPLOADI(0, 0xA, log2e_bits & 0xFFFF);
            TTI_SFPLOADI(0, 0x8, log2e_bits >> 16);
            TTI_SFPCONFIG(0, p_sfpu::LREG12, 0);
        })
    }
#endif
#endif
    const uint32_t cb_max_s5 = apply_col_bias ? cb_max_scratch : cb_max_in;
    CircularBuffer(cb_sum_identity).wait_front(1);
    {
        constexpr auto s5_flush = sol_s5_flush<
            Sq_chunk_t,
            DHt,
            pv_w,
            scale_fp32,
            kRunStride,
            kDst,
            kMaxResidentSlots,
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
                if (cw != st.init_cw) {
                    s5_flush(st, false);
                    if (st.mm_fmt) {
                        sdpa_maybe_reconfig_data_format<cb_v_in, cb_qkt_im, cb_qkt_im, cb_qkt_im>();
                        st.mm_fmt = false;
                    }
                    sub_bcast_cols_init_short_custom(cb_qkt_im, cb_max_s5, cw);
                    st.init_cw = cw;
                    st.pv_stride = 0;
                }
                if (st.uu == 0) {
                    tile_regs_acquire();
                }
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    sub_tiles_bcast_cols_custom(
                        cb_qkt_im, cb_max_s5, sidx(g, r, c0), slots[g] * Sq_chunk_t + r, st.uu_tiles + r * cw, cw);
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
    if (pop_v_after_s6) {
        // Early-pop cb_v_in immediately after S6 (hardware-pipelined via STALL_THCON/UNPACK)
        // so Reader can start prefetching the next batch's V while S6b (P@I) runs.
        CircularBuffer(cb_v_in).pop_front(kKvSlotTiles);
    }

    // ---- S6b: row sums P @ I into Float32 cb_sum_in ----
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    const uint32_t t_s6b = sol_cprof_clk();
    g_sol_cprof.s5_s6 += static_cast<uint32_t>(t_s6b - t_s5);
#endif
    sdpa_maybe_reconfig_data_format<cb_v_in, cb_sum_identity, cb_qkt_im, cb_qkt_im>();
    sdpa_maybe_pack_reconfig_data_format<cb_qkt_im, cb_sum_in>();
    configure_single_tile_pack(cb_sum_in);
    {
        uint32_t rs_stride = 0;
        for (uint32_t g0 = 0; g0 < n_slots; g0 += stat_slots_per_acq) {
            const uint32_t n_g = n_slots - g0 < stat_slots_per_acq ? n_slots - g0 : stat_slots_per_acq;
            tile_regs_acquire();
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                const uint32_t g = g0 + gg;
                if (W[g] != rs_stride) {
                    sol_pv_mm_setup(cb_qkt_im, cb_sum_identity, false, 1, Sq_chunk_t, W[g]);
                    rs_stride = W[g];
                }
                for (uint32_t c = 0; c < W[g]; ++c) {
                    sol_matmul_block(
                        cb_qkt_im, cb_sum_identity, sidx(g, 0, c), 0, gg * Sq_chunk_t, false, 1, Sq_chunk_t, W[g]);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            bool acc_on = false;
            PACK((llk_pack_reconfig_l1_acc(0)));
            for (uint32_t gg = 0; gg < n_g; ++gg) {
                const bool acc = slot_init(g0 + gg);
                if (acc != acc_on) {
                    PACK((llk_pack_reconfig_l1_acc(acc ? 1 : 0)));
                    acc_on = acc;
                }
                const uint32_t out_row0 = slots[g0 + gg] * Sq_chunk_t;
                for (uint32_t r = 0; r < Sq_chunk_t; ++r) {
                    sdpa_pack_tile_ooo(gg * Sq_chunk_t + r, cb_sum_in, out_row0 + r);
                }
            }
            if (acc_on) {
                PACK((llk_pack_reconfig_l1_acc(0)));
            }
            tile_regs_release();
        }
    }
    sdpa_maybe_reconfig_data_format<cb_sum_identity, cb_qkt_im, cb_qkt_im, cb_qkt_im>();
    sdpa_maybe_pack_reconfig_data_format<cb_sum_in, cb_qkt_im>();

    CircularBuffer(cb_max_scratch).pop_front(kStatsCap);
    CircularBuffer(cb_exp_max_diff).pop_front(kStatsCap);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    g_sol_cprof.s6b += static_cast<uint32_t>(sol_cprof_clk() - t_s6b);
#endif
}

// Step 4 exact batch group step: S1 (Q @ K^T) -> optional key_bias -> S2..S6b (sol_softmax_pv_from_qkt).
template <
    uint32_t Sq_chunk_t,
    uint32_t DHt,
    uint32_t kMaxExactBlocks,
    uint32_t scale_fp32,
    uint32_t cb_q_in,
    uint32_t cb_kt_in,
    uint32_t cb_v_in,
    uint32_t cb_qkt_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_sum_identity,
    uint32_t cb_max_scratch,
    uint32_t cb_exp_max_diff,
    uint32_t cb_max_in,
    uint32_t cb_sum_in,
    uint32_t cb_prev_out,
    uint32_t cb_key_bias,
    uint32_t kQkCap,
    uint32_t kStatsCap,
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
    const bool is_last_group) {
    constexpr uint32_t kDst = compute_kernel_lib::DEST_AUTO_LIMIT;
    constexpr uint32_t kRunStride = kMaxExactBlocks;
    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t max_cols_per_acq = kDst / Sq_chunk_t;

    uint16_t off[kMaxResidentSlots];
    uint32_t total = 0;
    for (uint32_t g = 0; g < n_slots; ++g) {
        off[g] = static_cast<uint16_t>(total);
        total += Sq_chunk_t * W[g];
    }
    ASSERT(total <= kQkCap);

    CircularBuffer(cb_qkt_im).reserve_back(kQkCap);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    const uint32_t t_s1 = sol_cprof_clk();
    ++g_sol_cprof.subgrps;
#endif
    sdpa_maybe_reconfig_data_format<cb_qkt_im, cb_kt_in, cb_qkt_im, cb_q_in>();

    SolStepState<kDst, kMaxResidentSlots> st{};
    st.W = W;
    st.off = off;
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
                        sol_s1_flush<Sq_chunk_t, cb_qkt_im, kDst, kMaxResidentSlots>(st);
                    }
                    if (st.uu == 0) {
                        tile_regs_acquire();
                    }
                    if (cw != mm_cw) {
                        sol_mm_init(cb_q_in, cb_kt_in, true, cw, Sq_chunk_t, DHt);
                        mm_cw = cw;
                    }
                    uint32_t in0 = static_cast<uint32_t>(slots[g]) * q_chunk_tiles;
                    uint32_t in1 = rc + q0;
                    for (uint32_t d = 0; d < DHt; ++d) {
                        sol_matmul_block(cb_q_in, cb_kt_in, in0, in1, st.uu_tiles, true, cw, Sq_chunk_t, DHt);
                        in0++;
                        in1 += batch_tiles;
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
        }
        sol_s1_flush<Sq_chunk_t, cb_qkt_im, kDst, kMaxResidentSlots>(st);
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
            CircularBuffer(cb_key_bias).pop_front(kMaxExactBlocks);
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
        cb_v_in,
        cb_qkt_im,
        cb_identity_scale_in,
        cb_sum_identity,
        cb_max_scratch,
        cb_exp_max_diff,
        cb_max_in,
        cb_sum_in,
        cb_prev_out,
        kStatsCap,
        kKvSlotTiles>(
        slots, n_slots, W, off, run_cols, run_ws, n_runs, initialized_mask, /*apply_col_bias=*/false, is_last_group);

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
    uint32_t kQkCap,
    uint32_t cb_q_in,
    uint32_t cb_kt_in,
    uint32_t cb_v_in,
    uint32_t cb_qkt_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_sum_identity,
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
    constexpr uint32_t kBlockTokens = Sq_chunk_t * 32;
    constexpr uint32_t kC = C_t * 32;
    constexpr uint32_t kKvSlotTiles = kMaxExactTiles * DHt;
    constexpr uint32_t kStatsCap = resident_slots * Sq_chunk_t;
    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t max_stilde_cols = kDst / Sq_chunk_t;
    static_assert(max_stilde_cols >= 1 && C_t <= kDst, "S_tilde slice and proxy row must fit DEST");

    const uint32_t blk_start = pc * kC;
    const uint32_t rem_blocks = nb - blk_start;
    const uint32_t active_blocks = rem_blocks < kC ? rem_blocks : kC;
    const uint32_t active_t = (active_blocks + 31u) / 32u;

    // ==================== STEP 1: Batched Proxy GEMM S_tilde[0..n_res-1] & proxy_scores[0..n_res-1] ====================
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    const uint32_t t_st1 = sol_cprof_clk();
#endif
    CircularBuffer(cb_kt_in).wait_front(kKvSlotTiles);
    CircularBuffer(cb_qkt_im).reserve_back(kQkCap);
    cb_push_back_hold_wr_ptr(cb_qkt_im, kQkCap);
    CircularBuffer(cb_qkt_im).wait_front(kQkCap);

    // 1a. Compute S_tilde[0..n_res-1] = Q[g] @ KC^T back-to-back with ONE format reconfig,
    //     c0 outer / g inner (at most 2 matmul/pack inits), and ONE PACK_DONE barrier.
    sdpa_maybe_reconfig_data_format<cb_qkt_im, cb_kt_in, cb_qkt_im, cb_q_in>();
    for (uint32_t c0 = 0; c0 < active_t; c0 += max_stilde_cols) {
        const uint32_t cw = (active_t - c0 < max_stilde_cols) ? (active_t - c0) : max_stilde_cols;
        const bool is_last_c0 = (c0 + cw >= active_t);
        sol_mm_init(cb_q_in, cb_kt_in, true, cw, Sq_chunk_t, DHt);
        configure_row_pack_width(cb_qkt_im, cw);
        for (uint32_t g = 0; g < n_res; ++g) {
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
            pack_contiguous_rows_nocfg(cb_qkt_im, g * Sq_chunk_t, Sq_chunk_t, active_t, c0, cw);
            if (is_last_c0 && (g + 1u == n_res)) {
                PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
            }
            tile_regs_release();
        }
    }
    // Early-pop KC right after 1a completes (before 1b proxy_scores!).
    CircularBuffer(cb_kt_in).pop_front(kKvSlotTiles);

    // 1b. Compute proxy_scores[0..n_res-1] = q_avg_row[g] @ S_tilde[g] back-to-back with ONE
    //     PACK_DONE barrier, ONE format reconfig, ONE HiFi2 sol_mm_init_fid, and ONE pack config.
    UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
    UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
    sdpa_maybe_reconfig_data_format<cb_kt_in, cb_qkt_im, cb_q_in, cb_q_avg_row>();
    sol_mm_init_fid<MathFidelity::HiFi2>(cb_q_avg_row, cb_qkt_im, false, active_t, 1, Sq_chunk_t);
    configure_single_tile_pack(cb_proxy_scores);

    for (uint32_t g = 0; g < n_res; ++g) {
        CircularBuffer(cb_proxy_scores).reserve_back(C_t);
        const uint32_t q_avg_base = ((tail_slot_mask >> g) & 1u) ? 2u : 0u;
        const uint32_t s_base = g * Sq_chunk_t * active_t;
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

    // ==================== STEP 3: Approximate Softmax (REUSES S_tilde in cb_qkt_im!) ====================
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    const uint32_t t_st3 = sol_cprof_clk();
    g_sol_cprof.step1 += static_cast<uint32_t>(t_st3 - t_st1);
#endif
    CircularBuffer(cb_route_plan).wait_front(1);
    const volatile uint32_t* plan_l1 =
        reinterpret_cast<const volatile uint32_t*>(ckernel::get_tile_address(cb_route_plan, 0));
    invalidate_l1_cache();

    const uint32_t has_approx_mask = plan_l1[0];
    uint32_t union_exact_bits[4];
    for (uint32_t w = 0; w < 4; ++w) {
        union_exact_bits[w] = plan_l1[1 + w];
    }

    if (has_approx_mask != 0u) {
        // Add pooled bias row onto S_tilde[g] in cb_qkt_im for every slot g with approx blocks.
        configure_single_tile_pack(cb_qkt_im);
        unary_bcast_init<BroadcastType::ROW>(cb_pooled_bias);
        PACK((llk_pack_reconfig_l1_acc(1)));
        uint8_t ap_slots[kMaxResidentSlots];
        uint8_t ap_W[kMaxResidentSlots];
        uint16_t ap_off[kMaxResidentSlots];
        uint8_t ap_run_cols[kMaxResidentSlots * kMaxExactBlocks];
        uint8_t ap_run_ws[kMaxResidentSlots * kMaxExactBlocks];
        uint8_t ap_n_runs[kMaxResidentSlots];
        uint32_t n_ap = 0;

        for (uint32_t g = 0; g < n_res; ++g) {
            if (((has_approx_mask >> g) & 1u) == 0u) {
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
                const uint32_t out_base = (g * Sq_chunk_t + r) * active_t;
                for (uint32_t j = 0; j < active_t; ++j) {
                    pack_tile<true>(j, cb_qkt_im, out_base + j);
                }
            }
            tile_regs_release();
            CircularBuffer(cb_pooled_bias).pop_front(C_t);

            ap_slots[n_ap] = static_cast<uint8_t>(g);
            ap_W[n_ap] = static_cast<uint8_t>(active_t);
            ap_off[n_ap] = static_cast<uint16_t>(g * Sq_chunk_t * active_t);
            ap_run_cols[n_ap * kMaxExactBlocks] = 0;
            ap_run_ws[n_ap * kMaxExactBlocks] = static_cast<uint8_t>(active_t);
            ap_n_runs[n_ap] = 1;
            ++n_ap;
        }
        end_mask_l1_accumulate();
        unary_bcast_uninit<BroadcastType::ROW>(cb_pooled_bias);
        // Ensure PACK's L1-accumulated pooled bias lands before S2 UNPACK reads cb_qkt_im.
        PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
        UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
        UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));

        sol_softmax_pv_from_qkt<
            Sq_chunk_t,
            DHt,
            scale_fp32,
            kMaxExactBlocks,
            cb_v_in,
            cb_qkt_im,
            cb_identity_scale_in,
            cb_sum_identity,
            cb_max_scratch,
            cb_exp_max_diff,
            cb_max_in,
            cb_sum_in,
            cb_prev_out,
            kStatsCap,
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
            /*pop_v_after_s6=*/true);
        initialized |= has_approx_mask;
    } else {
        // Drain unused VC when all blocks are exact (or all slots are padding).
        CircularBuffer(cb_v_in).wait_front(kKvSlotTiles);
        CircularBuffer(cb_v_in).pop_front(kKvSlotTiles);
    }
    CircularBuffer(cb_qkt_im).pop_front(kQkCap);
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
    g_sol_cprof.step3 += static_cast<uint32_t>(sol_cprof_clk() - t_st3);
#endif

    // ==================== STEP 4: Exact K/V Inner Loop ====================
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
        uint8_t m_slots[kMaxResidentSlots];
        uint8_t m_width[kMaxResidentSlots];
        uint8_t m_nruns[kMaxResidentSlots];
        uint8_t m_cols[kMaxResidentSlots * kMaxExactBlocks];
        uint8_t m_ws[kMaxResidentSlots * kMaxExactBlocks];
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
                        m_ws[n_group * kMaxExactBlocks + cnt - 1] += blk_tiles[j];
                    } else {
                        m_cols[n_group * kMaxExactBlocks + cnt] = blk_col0[j];
                        m_ws[n_group * kMaxExactBlocks + cnt] = blk_tiles[j];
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
            CircularBuffer(cb_key_bias).wait_front(kMaxExactBlocks);
        }
#if defined(PROFILE_KERNEL) && (PROFILE_KERNEL != 0)
        g_sol_cprof.wait_k += static_cast<uint32_t>(sol_cprof_clk() - t_wk);
#endif

        if (n_group > 0u) {
            // Sort active members by width (stable insertion sort) so equal widths share MOP setup.
            const auto swap8 = [](uint8_t* arr, uint32_t a, uint32_t b) {
                const uint8_t tmp = arr[a];
                arr[a] = arr[b];
                arr[b] = tmp;
            };
            for (uint32_t i = 1; i < n_group; ++i) {
                for (uint32_t j = i; j > 0 && m_width[j - 1] > m_width[j]; --j) {
                    swap8(m_slots, j - 1, j);
                    swap8(m_width, j - 1, j);
                    swap8(m_nruns, j - 1, j);
                    for (uint32_t s = 0; s < kMaxExactBlocks; ++s) {
                        swap8(m_cols, (j - 1) * kMaxExactBlocks + s, j * kMaxExactBlocks + s);
                        swap8(m_ws, (j - 1) * kMaxExactBlocks + s, j * kMaxExactBlocks + s);
                    }
                }
            }

            uint32_t g0 = 0;
            while (g0 < n_group) {
                uint32_t g1 = g0;
                uint32_t tiles = 0;
                while (g1 < n_group && tiles + Sq_chunk_t * m_width[g1] <= kQkCap) {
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
                    cb_q_in,
                    cb_kt_in,
                    cb_v_in,
                    cb_qkt_im,
                    cb_identity_scale_in,
                    cb_sum_identity,
                    cb_max_scratch,
                    cb_exp_max_diff,
                    cb_max_in,
                    cb_sum_in,
                    cb_prev_out,
                    cb_key_bias,
                    kQkCap,
                    kStatsCap,
                    kKvSlotTiles>(
                    m_slots + g0,
                    g1 - g0,
                    m_width + g0,
                    m_cols + g0 * kMaxExactBlocks,
                    m_ws + g0 * kMaxExactBlocks,
                    m_nruns + g0,
                    initialized,
                    batch_tiles,
                    bias_cols,
                    n_bias,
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
                CircularBuffer(cb_key_bias).pop_front(kMaxExactBlocks);
            }
        }
    }

    CircularBuffer(cb_route_plan).pop_front(1);
}

}  // namespace sol_sdpa_compute
