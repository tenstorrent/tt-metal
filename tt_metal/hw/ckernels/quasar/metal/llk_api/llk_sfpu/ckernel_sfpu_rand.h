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

#if !defined(ENV_LLK_INFRA)
// Set by firmware (trisc.cc); api/compute/common.h reads them the same way. LLK tests have no firmware.
extern std::uint8_t my_logical_x_;
extern std::uint8_t my_logical_y_;
#endif

namespace ckernel {
namespace sfpu {

// Counter-based generator: each element hashes key + counter + lane id, and the key is XORed in again before the
// last two of three mixer rounds, so streams with close keys neither repeat nor correlate. No hardware PRNG.
// Fixed Constant 3 gives each lane a distinct value below 64 (with gaps), so the index steps by 64 per pass.
constexpr std::uint32_t LANE_ID_LREG = sfpi::CREG_IDX_TILEID;
constexpr std::uint32_t RAND_INDEX_STRIDE = 64;  // per pass; fits imm12
// Loaded with SFPLOADI: Fixed Constant 0 holds this value only up to SFPU ISA v4.0.
constexpr std::uint32_t RAND_MIX_MULTIPLIER = 0x3F56594B;  // low 23 bits odd
constexpr std::uint32_t MIX_MULTIPLIER_LREG = p_sfpu::LREG7;
constexpr std::uint32_t RAND_LAUNCH_STEP = 0x9E3779B9;  // separates the streams of successive launches
constexpr std::uint32_t RAND_KEY_LREG = p_sfpu::LREG6;  // the stream key, for the whole face
constexpr std::uint32_t RAND_CORE_STEP = 0x85EBCA77;    // separates the unseeded streams of different compute cores
constexpr std::uint32_t RAND_COMPUTE_CORES = 4;         // compute cores per NEO

// murmur3 fmix32 constants (seed -> key on the RISC).
constexpr std::uint32_t FMIX32_SHIFT_1 = 16;
constexpr std::uint32_t FMIX32_MUL_1 = 0x85EBCA6B;
constexpr std::uint32_t FMIX32_SHIFT_2 = 13;
constexpr std::uint32_t FMIX32_MUL_2 = 0xC2B2AE35;
constexpr std::uint32_t FMIX32_SHIFT_3 = 16;

// sfpi's SFPSHFT_MOD1_SHIFT_IMM (0) decodes as "shift by lreg_c", so spell out shift-by-imm12.
constexpr std::uint32_t SFPSHFT_MOD1_IMM_SRC_C = 0b101;
constexpr std::uint32_t SFPIADD_MOD1_IMM_NO_CC = sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE;
constexpr std::uint32_t SFPIADD_MOD1_REG_NO_CC = sfpi::SFPIADD_MOD1_CC_NONE;
constexpr std::uint32_t SFPSETSGN_MOD1_SIGN_FROM_IMM = 1;

constexpr std::uint32_t FP16B_TWO_POW_NEG_31 = 0x3000;

// 12-bit two's-complement shift immediates; negative = right shift.
constexpr std::uint32_t MIX_SHIFT_R16 = (-16) & 0xFFF;
constexpr std::uint32_t MIX_SHIFT_R13 = (-13) & 0xFFF;
constexpr std::uint32_t MIX_SHIFT_L9 = 9;

constexpr std::uint32_t FP32_EXP_SHIFT = 23;
constexpr std::uint32_t FP32_EXP_MASK = 0xFF;
constexpr std::uint32_t NORMALIZATION_EXPONENT = 31;

constexpr std::uint32_t FP32_HALF_BITS = 16;
constexpr std::uint32_t FP32_HALF_MASK = 0xFFFF;

// Body = head (x ^= index, mix, SFPCAST, SFPSETSGN) + tail (SFPIADD, SFPMAD, SFPSHFT, SFPSTORE); the
// per-row-normalize path issues SFPMULI between the two replays.
constexpr std::uint32_t RAND_MUL_ROUND_LEN = 5;  // instructions in _rand_mul_round_
constexpr std::uint32_t RAND_SHIFT_XOR_LEN = 2;  // the SFPSHFT + SFPXOR pair between rounds
constexpr std::uint32_t RAND_KEY_XOR_LEN = 1;    // the key XOR after round 1
constexpr std::uint32_t RAND_MIX_LEN = 3 * RAND_MUL_ROUND_LEN + 2 * RAND_SHIFT_XOR_LEN + RAND_KEY_XOR_LEN;  // = 20
constexpr std::uint32_t RAND_TO_UNIT_LEN = 2;
constexpr std::uint32_t RAND_HEAD_LEN = 1 + RAND_MIX_LEN + RAND_TO_UNIT_LEN;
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

// One stream per compute core: the 4 compute cores of a NEO share .bss (L1).
inline RandStream rand_streams[RAND_COMPUTE_CORES]{};

// Which of the NEO's 4 compute cores is running this code (the CSR is named NEO_ID). LLK tests run one compute core,
// and ttsim does not model that CSR there (tensix_cfg_rd32: reg=2), so they use 0.
inline std::uint32_t _current_compute_core_() {
#if defined(ENV_LLK_INFRA)
    return 0;
#else
    return csr_read<CSR::NEO_ID>();
#endif
}

// Distinct for every compute core on the chip: bits 0-1 = compute core in its NEO, 2-9 = NEO's logical x,
// 10-17 = NEO's logical y. LLK tests have no firmware and run one NEO, so there only the compute core counts.
inline std::uint32_t _rand_core_id_() {
    std::uint32_t id = _current_compute_core_();
#if !defined(ENV_LLK_INFRA)
    id |= (static_cast<std::uint32_t>(my_logical_y_) << 10) | (static_cast<std::uint32_t>(my_logical_x_) << 2);
#endif
    return id;
}

// This compute core's stream.
inline RandStream& _rand_stream_() { return rand_streams[_current_compute_core_()]; }

// murmur3 fmix32: related seeds give unrelated keys.
inline std::uint32_t _rand_fmix32_(std::uint32_t h) {
    h ^= h >> FMIX32_SHIFT_1;
    h *= FMIX32_MUL_1;
    h ^= h >> FMIX32_SHIFT_2;
    h *= FMIX32_MUL_2;
    h ^= h >> FMIX32_SHIFT_3;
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
    _rand_stream_seed_(
        stream, regfile[p_gpr_math::RNG_SEED] + launch * RAND_LAUNCH_STEP + _rand_core_id_() * RAND_CORE_STEP);
}

template <std::uint32_t LREG>
inline void _rand_load_fp32_(const std::uint32_t bits) {
    TT_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_LOWER, bits & FP32_HALF_MASK /* imm16 */);
    TT_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, bits >> FP32_HALF_BITS /* imm16 */);
}

// Moves the counter past one face. Every face advances it the same way, drawn or not (dropout's p = 0), so later
// faces' indices do not depend on what earlier faces did.
template <int ITERATIONS>
inline void _rand_advance_counter_(RandStream& stream) {
    stream.counter += ITERATIONS * RAND_INDEX_STRIDE;
}

// Start of a face: INDEX_LREG = key + counter + lane id, the key in LREG6, the multiplier in LREG7, counter moved past
// this face.
template <std::uint32_t INDEX_LREG, int ITERATIONS>
inline void _rand_begin_face_(RandStream& stream) {
    _rand_load_fp32_<MIX_MULTIPLIER_LREG>(RAND_MIX_MULTIPLIER);
    _rand_load_fp32_<RAND_KEY_LREG>(stream.key);
    _rand_load_fp32_<INDEX_LREG>(stream.key + stream.counter);
    TTI_SFPIADD(0 /* imm12_math */, LANE_ID_LREG, INDEX_LREG, SFPIADD_MOD1_REG_NO_CC);
    _rand_advance_counter_<ITERATIONS>(stream);
}

// One round: x ^= hi23(x * M) ^ (lo23(x * M) << 9). Both MUL24s read x before it changes, and each
// consumer sits two instructions after its MUL24 (TEN-4581 / TEN-4605), so no NOP is needed.
template <std::uint32_t X, std::uint32_t T, std::uint32_t U>
inline void _rand_mul_round_() {
    TTI_SFPMUL24(X, MIX_MULTIPLIER_LREG, T, sfpi::SFPMUL24_MOD1_UPPER);  // t = product[45:23]
    TTI_SFPMUL24(X, MIX_MULTIPLIER_LREG, U, sfpi::SFPMUL24_MOD1_LOWER);  // u = product[22:0]
    TTI_SFPXOR(T, X);
    TTI_SFPSHFT(MIX_SHIFT_L9, U, U, SFPSHFT_MOD1_IMM_SRC_C);
    TTI_SFPXOR(U, X);
}

// 32-bit mixer, in place: X = mix(X). Entry: X = idx ^ (idx >> 16). Clobbers T and U; needs LREG6 = key and
// LREG7 = multiplier. The key enters again after round 1 and two full rounds follow it: with one, streams whose keys
// are close stay correlated where their indices coincide.
template <std::uint32_t X, std::uint32_t T, std::uint32_t U>
inline void _rand_mix_() {
    _rand_mul_round_<X, T, U>();
    TTI_SFPXOR(RAND_KEY_LREG, X);
    TTI_SFPSHFT(MIX_SHIFT_R13, X, T, SFPSHFT_MOD1_IMM_SRC_C);
    TTI_SFPXOR(T, X);
    _rand_mul_round_<X, T, U>();
    TTI_SFPSHFT(MIX_SHIFT_R16, X, T, SFPSHFT_MOD1_IMM_SRC_C);
    TTI_SFPXOR(T, X);
    _rand_mul_round_<X, T, U>();
}

// Entry: LREG3 = this pass's index, LREG0 = index >> 16, LREG6 = key. The draw ends in LREG4 (free after the mix).
inline void _rand_row_head_() {
    TTI_SFPXOR(p_sfpu::LREG3, p_sfpu::LREG0);  // x = index ^ (index >> 16)
    _rand_mix_<p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG4>();
    TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG4, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    TTI_SFPSETSGN(0 /* imm12_math: positive */, p_sfpu::LREG4, p_sfpu::LREG4, SFPSETSGN_MOD1_SIGN_FROM_IMM);
}

// SFPIADD and SFPSHFT set up the next pass inside the MAD's latency shadow.
inline void _rand_row_tail_() {
    TTI_SFPIADD(RAND_INDEX_STRIDE, p_sfpu::LREG3, p_sfpu::LREG3, SFPIADD_MOD1_IMM_NO_CC);  // next pass's index
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LREG4, 0 /* instr_mod1 */);
    TTI_SFPSHFT(MIX_SHIFT_R16, p_sfpu::LREG3, p_sfpu::LREG0, SFPSHFT_MOD1_IMM_SRC_C);  // index >> 16
    TTI_SFPSTORE(p_sfpu::LREG4, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_6, 0 /* done */, 0 /* dest_reg_addr */);
}

/**
 * @brief Start this launch's rand stream from @p seed and store @p seed in the math-thread GPRs.
 * @tparam APPROXIMATION_MODE Unused.
 * @param seed Seed of the stream; any value.
 * @note Later launches that call calculate_rand without init_rand continue from this seed (e.g. ttnn.manual_seed
 *       before sampling). Calling it again restarts both. Writes no Tensix state, so no sync is needed.
 */
template <bool APPROXIMATION_MODE /*unused*/>
inline void init_rand(const std::uint32_t seed) {
    _rand_stream_seed_(_rand_stream_(), seed);
    _rand_set_persistent_seed_(seed);
}

/**
 * @brief Start this launch's rand stream from @p seed without touching the persistent GPR seed.
 * @tparam APPROXIMATION_MODE Unused.
 * @param seed Seed of the stream; any value.
 * @note Used by rand_keyed_tile for its per-tile key, so a keyed tile does not change what later unseeded launches
 *       draw. Writes no Tensix state, so no sync is needed.
 */
template <bool APPROXIMATION_MODE /*unused*/>
inline void rand_stream_init(const std::uint32_t seed) {
    _rand_stream_seed_(_rand_stream_(), seed);
}

/**
 * @brief Overwrite one face of Dest with uniform draws from [from, from + scale] (FP32 bit patterns).
 * @note Without init_rand in this launch, continues the persistent stream. Programs ADDR_MOD_6 and
 *       re-records replay slots 0-26 every call (record-only, TEN-4690), so other ops may use either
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
    RandStream& stream = _rand_stream_();
    _rand_stream_ensure_seeded_(stream);

    _rand_load_fp32_<p_sfpu::LREG1>(scale);
    _rand_load_fp32_<p_sfpu::LREG2>(from);

    _rand_begin_face_<p_sfpu::LREG3, ITERATIONS>(stream);

    load_replay_buf<RAND_REPLAY_SLOT, RAND_BODY_LEN, false /* exec_while_loading */>([] {
        _rand_row_head_();
        _rand_row_tail_();
    });

    // Prime pass 0.
    TTI_SFPSHFT(MIX_SHIFT_R16, p_sfpu::LREG3, p_sfpu::LREG0, SFPSHFT_MOD1_IMM_SRC_C);

    // Unrolled so loop control does not open a gap between replays.
    if (normalize_per_row) {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_REPLAY(RAND_REPLAY_SLOT, RAND_HEAD_LEN, 0 /* last */, 0 /* set_mutex */, 0 /* exec */, 0 /* load */);
            TTI_SFPMULI(FP16B_TWO_POW_NEG_31, p_sfpu::LREG4, 0 /* instr_mod1 */);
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
