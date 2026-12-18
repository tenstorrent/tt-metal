// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_gpr_map.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Counter-based generator: each element hashes key + counter + lane id; no hardware PRNG.
// Fixed Constant 3 gives each lane a distinct value below 64 (with gaps), so the index steps by 64 per pass.
constexpr std::uint32_t LANE_ID_LREG = sfpi::CREG_IDX_TILEID;
constexpr std::uint32_t RAND_INDEX_STRIDE = 64;  // per pass; fits imm12
// Loaded with SFPLOADI: Fixed Constant 0 holds this value only up to SFPU ISA v4.0.
constexpr std::uint32_t RAND_MIX_MULTIPLIER = 0x3F56594B;  // low 23 bits odd
constexpr std::uint32_t MIX_MULTIPLIER_LREG = p_sfpu::LREG7;
constexpr std::uint32_t RAND_LAUNCH_STEP = 0x9E3779B9;  // separates the streams of successive launches

// sfpi's SFPSHFT_MOD1_SHIFT_IMM (0) decodes as "shift by lreg_c", so spell out shift-by-imm12.
constexpr std::uint32_t SFPSHFT_MOD1_IMM_SRC_C = 0b101;
constexpr std::uint32_t SFPIADD_MOD1_IMM_NO_CC = sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE;
constexpr std::uint32_t SFPIADD_MOD1_REG_NO_CC = sfpi::SFPIADD_MOD1_CC_NONE;
constexpr std::uint32_t SFPSETSGN_MOD1_SIGN_FROM_IMM = 1;

constexpr std::uint32_t FP16B_TWO_POW_NEG_31 = 0x3000;

// 12-bit two's-complement shift immediates; negative = right shift.
constexpr std::uint32_t MIX_SHIFT_R8 = (-8) & 0xFFF;
constexpr std::uint32_t MIX_SHIFT_R16 = (-16) & 0xFFF;
constexpr std::uint32_t MIX_SHIFT_L8 = 8;
constexpr std::uint32_t MIX_SHIFT_R14 = (-14) & 0xFFF;
constexpr std::uint32_t MIX_SHIFT_R9 = (-9) & 0xFFF;
constexpr std::uint32_t MIX_SHIFT_L9 = 9;

constexpr std::uint32_t FP32_EXP_SHIFT = 23;
constexpr std::uint32_t FP32_EXP_MASK = 0xFF;
constexpr std::uint32_t NORMALIZATION_EXPONENT = 31;

constexpr std::uint32_t FP32_HALF_BITS = 16;
constexpr std::uint32_t FP32_HALF_MASK = 0xFFFF;

// Body = head (finish_mix + SFPCAST + SFPSETSGN) + tail (SFPIADD, SFPMAD, SFPSHFT, SFPSTORE); the
// per-row-normalize path issues SFPMULI between the two replays.
constexpr std::uint32_t RAND_SHIFT_XOR_LEN = 2;
constexpr std::uint32_t RAND_HI_MUL_LEN = 5;
constexpr std::uint32_t RAND_FINISH_MIX_LEN = 1 + RAND_SHIFT_XOR_LEN + 3 + 2 * RAND_SHIFT_XOR_LEN + RAND_HI_MUL_LEN;
constexpr std::uint32_t RAND_TO_UNIT_LEN = 2;
constexpr std::uint32_t RAND_HEAD_LEN = RAND_FINISH_MIX_LEN + RAND_TO_UNIT_LEN;
constexpr std::uint32_t RAND_TAIL_LEN = 4;
constexpr std::uint32_t RAND_REPLAY_SLOT = 0;
constexpr std::uint32_t RAND_TAIL_SLOT = RAND_REPLAY_SLOT + RAND_HEAD_LEN;
constexpr std::uint32_t RAND_BODY_LEN = RAND_HEAD_LEN + RAND_TAIL_LEN;
constexpr std::uint32_t RAND_REPLAY_DEPTH = 32;
static_assert(RAND_REPLAY_SLOT + RAND_BODY_LEN <= RAND_REPLAY_DEPTH, "the recorded body must fit the replay buffer");

// One generator's state. In .bss, so zero (ready == false) at the start of every kernel launch.
struct RandStream {
    bool ready;
    std::uint32_t key;      // mixed seed
    std::uint32_t counter;  // index of the next face's first element (before the lane id)
};

inline RandStream rand_stream{};

// murmur3 fmix32: related seeds give unrelated keys.
inline std::uint32_t _rand_fmix32_(std::uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6B;
    h ^= h >> 13;
    h *= 0xC2B2AE35;
    h ^= h >> 16;
    return h;
}

inline void _rand_stream_seed_(RandStream& stream, const std::uint32_t seed) {
    stream.key = _rand_fmix32_(seed);
    stream.counter = 0;
    stream.ready = true;
}

// Later launches that draw without a seed (e.g. sampling after ttnn.manual_seed) start from this seed.
inline void _rand_set_persistent_seed_(const std::uint32_t seed) {
    regfile[p_gpr_math::RNG_SEED] = seed;
    regfile[p_gpr_math::RNG_LAUNCH_COUNTER] = 0;
}

// No init in this launch: take the seed from the GPRs and a new launch number, once per launch.
inline void _rand_stream_ensure_seeded_(RandStream& stream) {
    if (stream.ready) {
        return;
    }
    const std::uint32_t launch = regfile[p_gpr_math::RNG_LAUNCH_COUNTER] + 1;
    regfile[p_gpr_math::RNG_LAUNCH_COUNTER] = launch;
    _rand_stream_seed_(stream, regfile[p_gpr_math::RNG_SEED] + launch * RAND_LAUNCH_STEP);
}

// dst = (src << SHIFT) ^ src
template <std::uint32_t SHIFT, std::uint32_t SRC, std::uint32_t DST>
inline void _rand_shift_xor_() {
    TTI_SFPSHFT(SHIFT, SRC, DST, SFPSHFT_MOD1_IMM_SRC_C);
    TTI_SFPXOR(SRC, DST);
}

// x ^= x << SHIFT, through TMP
template <std::uint32_t SHIFT, std::uint32_t X, std::uint32_t TMP>
inline void _rand_xor_shift_in_place_() {
    TTI_SFPSHFT(SHIFT, X, TMP, SFPSHFT_MOD1_IMM_SRC_C);
    TTI_SFPXOR(TMP, X);
}

template <std::uint32_t LREG>
inline void _rand_load_fp32_(const std::uint32_t bits) {
    TT_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_LOWER, bits & FP32_HALF_MASK /* imm16 */);
    TT_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, bits >> FP32_HALF_BITS /* imm16 */);
}

// Start of a face: INDEX_LREG = key + counter + lane id, the multiplier in LREG7, counter moved past this face.
template <std::uint32_t INDEX_LREG, int ITERATIONS>
inline void _rand_begin_face_(RandStream& stream) {
    _rand_load_fp32_<MIX_MULTIPLIER_LREG>(RAND_MIX_MULTIPLIER);
    _rand_load_fp32_<INDEX_LREG>(stream.key + stream.counter);
    TTI_SFPIADD(0 /* imm12_math */, LANE_ID_LREG, INDEX_LREG, SFPIADD_MOD1_REG_NO_CC);
    stream.counter += ITERATIONS * RAND_INDEX_STRIDE;
}

// Bijective 32-bit mixer: OUT = mix(x). Entry: X = x, T = x >> 8. Clobbers X and T; needs LREG7 = multiplier.
// `fill` goes in the first SFPMUL24's latency shadow (TEN-4581 / TEN-4605) and must not touch X, T or OUT.
template <std::uint32_t X, std::uint32_t T, std::uint32_t OUT, typename Fill>
inline void _rand_mix_(Fill fill) {
    TTI_SFPXOR(T, X);
    _rand_shift_xor_<MIX_SHIFT_R16, X, T>();
    TTI_SFPMUL24(T, MIX_MULTIPLIER_LREG, OUT, sfpi::SFPMUL24_MOD1_LOWER);
    fill();
    TTI_SFPSETMAN(0 /* imm12_math */, T, OUT, 0 /* instr_mod1 */);  // restore t[31:23]
    _rand_xor_shift_in_place_<MIX_SHIFT_L8, OUT, T>();
    _rand_xor_shift_in_place_<MIX_SHIFT_R14, OUT, T>();
    // The steps above leave the top bits weakly mixed for counter input: multiply them too.
    TTI_SFPSHFT(MIX_SHIFT_R9, OUT, T, SFPSHFT_MOD1_IMM_SRC_C);                  // t = o >> 9
    TTI_SFPMUL24(T, MIX_MULTIPLIER_LREG, T, sfpi::SFPMUL24_MOD1_LOWER);         // t = low23(t * M)
    TTI_SFPNOP(0 /* srcs_wr_done */, 0 /* srcs_rd_done */, 0 /* dest_done */);  // MUL24 shadow
    TTI_SFPSHFT(MIX_SHIFT_L9, T, T, SFPSHFT_MOD1_IMM_SRC_C);                    // t <<= 9
    TTI_SFPXOR(T, OUT);                                                         // o ^= t
}

inline void _rand_row_head_() {
    // LREG3 = index; the first MUL24 shadow steps it to the next pass.
    _rand_mix_<p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG4>(
        [] { TTI_SFPIADD(RAND_INDEX_STRIDE, p_sfpu::LREG3, p_sfpu::LREG3, SFPIADD_MOD1_IMM_NO_CC); });
    TTI_SFPCAST(p_sfpu::LREG4, p_sfpu::LREG6, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);  // bit 31 lands in the sign
    TTI_SFPSETSGN(0 /* imm12_math: positive */, p_sfpu::LREG6, p_sfpu::LREG6, SFPSETSGN_MOD1_SIGN_FROM_IMM);
}

// SFPIADD and SFPSHFT start the next row's mix inside the MAD's latency shadow.
inline void _rand_row_tail_() {
    TTI_SFPIADD(0 /* imm12_math */, p_sfpu::LREG3, p_sfpu::LREG0, SFPIADD_MOD1_IMM_NO_CC);  // x = next index
    TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LREG6, 0 /* instr_mod1 */);
    TTI_SFPSHFT(MIX_SHIFT_R8, p_sfpu::LREG0, p_sfpu::LREG5, SFPSHFT_MOD1_IMM_SRC_C);
    TTI_SFPSTORE(p_sfpu::LREG6, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_6, 0 /* done */, 0 /* dest_reg_addr */);
}

// Starts a stream from `seed` and makes it the one later unseeded launches continue. Calling it again restarts it.
template <bool APPROXIMATION_MODE /*unused*/>
inline void init_rand(const std::uint32_t seed) {
    _rand_stream_seed_(rand_stream, seed);
    _rand_set_persistent_seed_(seed);
}

/**
 * @brief Overwrite one face of Dest with uniform draws from [from, from + scale] (FP32 bit patterns).
 * @note Without init_rand in this launch, continues the persistent stream. Programs ADDR_MOD_6 and
 *       re-records replay slots 0-20 every call (record-only, TEN-4690), so other ops may use either
 *       in between. Clobbers LREG0-LREG7.
 */
template <bool APPROXIMATION_MODE /*unused*/, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_rand(const std::uint32_t from, std::uint32_t scale) {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_6);

    // Fold 2^-31 into scale unless that would underflow its exponent or it is Inf/NaN.
    const std::uint32_t exp = (scale >> FP32_EXP_SHIFT) & FP32_EXP_MASK;
    const bool normalize_per_row = (exp <= NORMALIZATION_EXPONENT) || (exp == FP32_EXP_MASK);
    if (!normalize_per_row) {
        scale -= NORMALIZATION_EXPONENT << FP32_EXP_SHIFT;
    }
    _rand_stream_ensure_seeded_(rand_stream);

    _rand_load_fp32_<p_sfpu::LREG1>(scale);
    _rand_load_fp32_<p_sfpu::LREG2>(from);

    _rand_begin_face_<p_sfpu::LREG3, ITERATIONS>(rand_stream);

    load_replay_buf<RAND_REPLAY_SLOT, RAND_BODY_LEN, false /* exec_while_loading */>([] {
        _rand_row_head_();
        _rand_row_tail_();
    });

    // Prime pass 0.
    TTI_SFPIADD(0 /* imm12_math */, p_sfpu::LREG3, p_sfpu::LREG0, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPSHFT(MIX_SHIFT_R8, p_sfpu::LREG0, p_sfpu::LREG5, SFPSHFT_MOD1_IMM_SRC_C);

    // Unrolled so loop control does not open a gap between replays.
    if (normalize_per_row) {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_REPLAY(RAND_REPLAY_SLOT, RAND_HEAD_LEN, 0 /* last */, 0 /* set_mutex */, 0 /* exec */, 0 /* load */);
            TTI_SFPMULI(FP16B_TWO_POW_NEG_31, p_sfpu::LREG6, 0 /* instr_mod1 */);
            TTI_REPLAY(RAND_TAIL_SLOT, RAND_TAIL_LEN, 0 /* last */, 0 /* set_mutex */, 0 /* exec */, 0 /* load */);
        }
    } else {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_REPLAY(RAND_REPLAY_SLOT, RAND_BODY_LEN, 0 /* last */, 0 /* set_mutex */, 0 /* exec */, 0 /* load */);
        }
    }
}

// Compute API entry points (rand_tile_init / rand_tile, as named on Blackhole / Wormhole).

template <bool APPROXIMATION_MODE>
inline void rand_init(const std::uint32_t seed) {
    init_rand<APPROXIMATION_MODE>(seed);
}

template <bool APPROXIMATION_MODE, int ITERATIONS = SFPU_ITERATIONS>
inline void rand(const std::uint32_t from, const std::uint32_t scale) {
    calculate_rand<APPROXIMATION_MODE, ITERATIONS>(from, scale);
}

}  // namespace sfpu
}  // namespace ckernel
