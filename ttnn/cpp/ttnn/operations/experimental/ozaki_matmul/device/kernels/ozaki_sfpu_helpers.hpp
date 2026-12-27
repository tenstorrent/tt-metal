// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole SFPU (vector unit) helpers for exact-FP32 Ozaki matmul and weight slicing.
//
// Quick Blackhole DEST / SFPU layout primer:
//   - Each 32x32 FP32 tile occupies 64 rows in DEST (four 16x16 faces x 16 rows/face).
//   - One SFPI vector (LREG) covers 32 elements = 2 DEST rows (so 8 vectors/face, 32 vectors/tile).
//   - The 8 FP32 DEST tile slots are indexed 0..7, at row offsets `tile_idx * 64`.
//
// Helpers provided in this header:
//   1. `cfg_binop_macro` / `binop_macro_d`: 2-cycle/vector in-place binary tile op (-=, +=, *=)
//      using Blackhole's `SFPLOADMACRO` pipeline and the 12-instruction replay buffer.
//   2. `colmax_abs_bcast_dst0`: per-column `max(|x|)` across all 32 rows of DEST[0], broadcast
//      back to every row of DEST[0].
//   3. `pow2_col_scale_from_dst0`: computes exact power-of-two scale `sb = 2^ceil(log2(max))`
//      and `inv_sb = 1 / sb` from DEST[0] using IEEE-754 exponent bit arithmetic.
//   4. `slice_b_pow2_tile`: decomposes DEST[0] into `NUM_SLICES` fixed-point `BITS_PER_SLICE`-bit
//      slices with `sb` folded back in so bfloat16 storage is bit-exact.
//   5. `gelu3_fp32` and `t2_gelu_tile`: two-phase reciprocal-free minimax polynomial GELU
//      matching CPU FP32 `erf`, runnable on either `TRISC_MATH` or `TRISC_PACK` (thread 2).

#pragma once

#include <cstdint>

#if defined(TRISC_MATH)
#include "sfpi.h"
#include "llk_math_eltwise_binary_sfpu_params.h"
#include "llk_math_eltwise_unary_sfpu_params.h"

namespace ozaki_sfpu {

using namespace ckernel;

constexpr uint32_t kDestRowsPerFp32Tile = 64u;
constexpr uint32_t kSfpiVectorsPerFp32Tile = 32u;
constexpr uint32_t kSfpiVectorsPerFace = 8u;

// Computes the IEEE-754 "magic rounding constant" `1.5 * 2^(24 - bits_per_slice * (slice_idx + 1))`.
// For any normalized residual `r` in [-1, 1], `(r + c) - c` rounds `r` to the nearest multiple of
// `2^(-bits_per_slice * (slice_idx + 1))` using hardware round-to-nearest-even without crossing
// a power-of-two exponent boundary (guaranteed by setting the MSB mantissa bit `0x400000`).
constexpr float slice_rounding_const(uint32_t bits_per_slice, uint32_t slice_idx) {
    constexpr uint32_t kFp32ExpBias = 127u;
    constexpr uint32_t kFp32SignificandBits = 24u;
    constexpr uint32_t kFp32HalfMantissaBit = 0x400000u;  // Encodes 1.5 * 2^exp
    const uint32_t biased_exp = kFp32ExpBias + kFp32SignificandBits - bits_per_slice * (slice_idx + 1u);
    return __builtin_bit_cast(float, (biased_exp << 23) | kFp32HalfMantissaBit);
}

// Configures DEST address modifiers for SFPU tile loops:
//   ADDR_MOD_7: no increment (used when reading the companion operand or explicit row offsets)
//   ADDR_MOD_6: advance DEST row pointer by 2 (= 1 SFPI vector = 32 elements)
inline void set_binop_addr_mods() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

#ifdef DISABLE_SFPLOADMACRO
// Non-macro fallback used when TT_METAL_DISABLE_SFPLOADMACRO=1 (e.g. ttsim).
// Mirrors the SFPLOADMACRO path's op-selection and replay-buffer APIs using plain
// SFPLOAD / SFPMAD|SFPADD|SFPMUL / SFPSTORE instructions.
inline std::uint32_t g_binop_op = 0u;

inline void cfg_binop_macro(const std::uint32_t op) {
    set_binop_addr_mods();
    g_binop_op = op;
}

template <int TILE_STRIDE, bool REVERSE>
inline void binop_emit_one_vec(const std::uint32_t op) {
    constexpr std::uint32_t kStrideRows = TILE_STRIDE * kDestRowsPerFp32Tile;
    constexpr std::uint32_t kSrcOperandOffset = REVERSE ? 0u : kStrideRows;
    constexpr std::uint32_t kDstOperandOffset = REVERSE ? kStrideRows : 0u;

    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kDstOperandOffset);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
    if (op == 0u) {
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LCONST_neg1, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    } else if (op == 1u) {
        TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    } else {
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    }
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
}

template <int TILE_STRIDE, bool REVERSE>
inline void binop_macro_d() {
    const std::uint32_t op = g_binop_op;
    set_binop_addr_mods();
    load_replay_buf<Exec>(0, 5, [op] { binop_emit_one_vec<TILE_STRIDE, REVERSE>(op); });
    for (std::uint32_t i = 1u; i < kSfpiVectorsPerFp32Tile; ++i) {
        TTI_REPLAY(0, 5, 0, 0);
    }
    TTI_SFPNOP;
}

template <int TILE_STRIDE, bool REVERSE>
inline void load_binop_macro_replay() {
    const std::uint32_t op = g_binop_op;
    set_binop_addr_mods();
    load_replay_buf<NoExec>(0, 5, [op] { binop_emit_one_vec<TILE_STRIDE, REVERSE>(op); });
}

template <int DUMMY = 0>
inline void binop_macro_d_fast() {
    for (std::uint32_t i = 0u; i < kSfpiVectorsPerFp32Tile; ++i) {
        TTI_REPLAY(0, 5, 0, 0);
    }
    TTI_SFPNOP;
}
#else
// Programs Blackhole SFPLOADMACRO sequences 2 & 3 for fast 2-cycle/vector binary ops on FP32 DEST:
//   op == 0: dst_a -= dst_b  (SUB, via SFPMAD: LREG3/4 * -1 + LREG0)
//   op == 1: dst_a += dst_b  (ADD, via SFPADD: LREG3/4 *  1 + LREG0)
//   op == 2: dst_a *= dst_b  (MUL, via SFPMUL: LREG3/4 * LREG0 + 0)
//
// Each macro sequence pairs a DEST load into rotating LREG0..2 with the programmed MAD-pipe
// instruction (stored in macro instruction slots 14 and 15) and an automatic DEST writeback.
inline void cfg_binop_macro(const std::uint32_t op) {
    constexpr uint32_t kSfpConfigResetReg = 0xFu;
    constexpr uint32_t kMacroInsnSlotSeq2 = 14u;   // Micro-op slot triggered by sequence 2 (uses LREG3)
    constexpr uint32_t kMacroInsnSlotSeq3 = 15u;   // Micro-op slot triggered by sequence 3 (uses LREG4)
    constexpr uint32_t kMacroSeqCfgBase = 4u;      // SFPCONFIG reg `4 + seq` configures macro sequence `seq`
    constexpr uint32_t kMacroEnableCfgReg = 8u;    // SFPCONFIG reg 8 enables/masks macro sequences
    constexpr uint32_t kMacroEnableMask = 0xff0u;  // Enable sequence scheduling on all active lanes

    // Encodings for SFPLOADMACRO sequence descriptors (programmed via SFPLOADI -> SFPCONFIG):
    //   - Lower word selects the MAD instruction slot (6 -> slot 14, 7 -> slot 15) and flags (`0x80` for MUL).
    //   - Upper word encodes pipeline latency (writeback delay 2, store-pipe delay 3).
    constexpr uint32_t kSeq2LowerAddSub = (((0u << 3) | 6u) << 8) | 0u;
    constexpr uint32_t kSeq3LowerAddSub = (((0u << 3) | 7u) << 8) | 0u;
    constexpr uint32_t kSeq2LowerMul = ((0x80u | (0u << 3) | 6u) << 8) | 0u;
    constexpr uint32_t kSeq3LowerMul = ((0x80u | (0u << 3) | 7u) << 8) | 0u;
    constexpr uint32_t kSeqUpperTiming = (((2u << 3) | 3u) << 8) | 0u;

    TTI_SFPCONFIG(0, kSfpConfigResetReg, 1);
    set_binop_addr_mods();

    if (op == 0) {
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_neg1, p_sfpu::LREG0, kMacroInsnSlotSeq2, 0);
        TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_neg1, p_sfpu::LREG0, kMacroInsnSlotSeq3, 0);
    } else if (op == 1) {
        TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG0, kMacroInsnSlotSeq2, 0);
        TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG0, kMacroInsnSlotSeq3, 0);
    } else {
        TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG0, p_sfpu::LCONST_0, kMacroInsnSlotSeq2, 0);
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LCONST_0, kMacroInsnSlotSeq3, 0);
    }

    if (op == 2) {
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, kSeq2LowerMul);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, kSeqUpperTiming);
        TTI_SFPCONFIG(0, kMacroSeqCfgBase + 2u, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, kSeq3LowerMul);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, kSeqUpperTiming);
        TTI_SFPCONFIG(0, kMacroSeqCfgBase + 3u, 0);
    } else {
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, kSeq2LowerAddSub);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, kSeqUpperTiming);
        TTI_SFPCONFIG(0, kMacroSeqCfgBase + 2u, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, kSeq3LowerAddSub);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, kSeqUpperTiming);
        TTI_SFPCONFIG(0, kMacroSeqCfgBase + 3u, 0);
    }

    TTI_SFPCONFIG(kMacroEnableMask, kMacroEnableCfgReg, 1);
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// Executes the previously configured binary op across all 32 vectors of two FP32 DEST tiles
// separated by `TILE_STRIDE` tiles (the base tile is selected by `_llk_math_eltwise_unary_sfpu_params_`):
//   REVERSE == false: DEST[base]               op= DEST[base + TILE_STRIDE]
//   REVERSE == true:  DEST[base + TILE_STRIDE] op= DEST[base]
//
// Each 12-instruction replay block processes 6 vectors (alternating LREG3/seq2 and LREG4/seq3
// with rotating LREG0..2 targets). Executing the block 1 + 4 times plus 4 tail instructions
// covers 6 * 5 + 2 = 32 vectors (one full 32x32 tile).
template <int TILE_STRIDE, bool REVERSE>
inline void binop_macro_d() {
    constexpr std::uint32_t kStrideRows = TILE_STRIDE * kDestRowsPerFp32Tile;
    constexpr std::uint32_t kSrcOperandOffset = REVERSE ? 0u : kStrideRows;
    constexpr std::uint32_t kDstOperandOffset = REVERSE ? kStrideRows : 0u;
    constexpr std::uint32_t kSeq2 = 2u << 2;
    constexpr std::uint32_t kSeq3 = 3u << 2;

    set_binop_addr_mods();
    load_replay_buf<Exec>(0, 12, [] {
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq2 | 0u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq3 | 1u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq2 | 2u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq3 | 0u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq2 | 1u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq3 | 2u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
    });
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 4, 0, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// Preload the 12-instruction binop macro replay buffer once before a loop of `binop_macro_d_fast()` calls.
template <int TILE_STRIDE, bool REVERSE>
inline void load_binop_macro_replay() {
    constexpr std::uint32_t kStrideRows = TILE_STRIDE * kDestRowsPerFp32Tile;
    constexpr std::uint32_t kSrcOperandOffset = REVERSE ? 0u : kStrideRows;
    constexpr std::uint32_t kDstOperandOffset = REVERSE ? kStrideRows : 0u;
    constexpr std::uint32_t kSeq2 = 2u << 2;
    constexpr std::uint32_t kSeq3 = 3u << 2;

    set_binop_addr_mods();
    load_replay_buf<NoExec>(0, 12, [] {
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq2 | 0u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq3 | 1u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq2 | 2u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq3 | 0u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq2 | 1u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
        TTI_SFPLOADMACRO(kSeq3 | 2u, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
    });
}

// Executes the preloaded binop macro replay buffer across all 32 vectors of the tile (no reload overhead).
template <int DUMMY = 0>
inline void binop_macro_d_fast() {
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 4, 0, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}
#endif  // DISABLE_SFPLOADMACRO

// Computes per-column `max(|x|)` across all 32 rows of DEST[0] and broadcasts the result
// back to all 32 rows of DEST[0].
//
// In DEST, a 32x32 tile is stored as four 16x16 faces:
//   - Upper-left  (rows  0..15, cols  0..15): DEST rows  0..15
//   - Upper-right (rows  0..15, cols 16..31): DEST rows 16..31
//   - Lower-left  (rows 16..31, cols  0..15): DEST rows 32..47
//   - Lower-right (rows 16..31, cols 16..31): DEST rows 48..63
//
// Each iteration handles one 8-column stripe spanning upper+lower faces (8 SFPI vectors total):
//   1. Load all 8 vectors (rows 0..31 for this column stripe) and take `|x|`.
//   2. Tree-reduce the 8 vectors down to 1 vector (`LREG0`) via `SFPSWAP(VEC_MIN_MAX)`.
//   3. Transpose the 4 sub-rows packed inside `LREG0..3` (`SFPTRANSP`), reduce across those 4 rows
//      into `LREG0`, replicate `LREG0` to `LREG1..3`, transpose back, and write to all 8 row slots.
template <int DUMMY = 0>
inline void colmax_abs_bcast_dst0() {
    set_binop_addr_mods();
    constexpr std::uint32_t kUpperFaceRowBase[4] = {0, 2, 16, 18};
    constexpr std::uint32_t kLowerFaceRowBase[4] = {32, 34, 48, 50};

#pragma GCC unroll 4
    for (int stripe = 0; stripe < 4; ++stripe) {
        const std::uint32_t upper_row = kUpperFaceRowBase[stripe];
        const std::uint32_t lower_row = kLowerFaceRowBase[stripe];

        // Load all 32 rows (8 vectors at stride 4 rows) for this column stripe.
        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, upper_row + 0);
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, upper_row + 4);
        TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, upper_row + 8);
        TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, upper_row + 12);
        TT_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, lower_row + 0);
        TT_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::DEFAULT, ADDR_MOD_7, lower_row + 4);
        TT_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::DEFAULT, ADDR_MOD_7, lower_row + 8);
        TT_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::DEFAULT, ADDR_MOD_7, lower_row + 12);

        // Take elementwise |x|.
        TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG4, p_sfpu::LREG4, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG7, p_sfpu::LREG7, sfpi::SFPABS_MOD1_FLOAT);

        // 8 -> 4 -> 2 -> 1 vector max reduction into LREG0 (SFPSWAP writes max into first reg).
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);

        // Reduce the remaining 4 sub-rows packed inside LREG0 via 4x4 lane transpose, then broadcast back.
        TTI_SFPTRANSP(0, 0, 0, 0);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
        TTI_SFPTRANSP(0, 0, 0, 0);

        // Store the per-column max into all 8 row positions of DEST[0].
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, upper_row + 0);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, upper_row + 4);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, upper_row + 8);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, upper_row + 12);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, lower_row + 0);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, lower_row + 4);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, lower_row + 8);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, lower_row + 12);
    }
}

// Given non-negative per-column max values in DEST[0], computes exact power-of-two scales:
//   scale     = 2^ceil(log2(col_max)) clamped to [2^-126, 2^126] (or 1.0 when col_max == 0)
//   inv_scale = 1 / scale
// Writes `inv_scale` to DEST[1] and `scale` to DEST[2].
template <int ITERATIONS>
inline void pow2_col_scale_from_dst0() {
    constexpr int kMinPow2Bits = 0x00800000;   // FP32 bit pattern for 2^-126
    constexpr int kMaxPow2Bits = 0x7E800000;   // FP32 bit pattern for 2^126
    constexpr int kExpMask = 0x7F800000;       // IEEE-754 exponent field
    constexpr int kMantissaMask = 0x007FFFFF;  // IEEE-754 mantissa field
    constexpr int kOneExpStep = 0x00800000;    // +1 to IEEE-754 exponent (multiply by 2)
    constexpr int kInvExpBias = 0x7F000000;    // (2 * 127) << 23: exp(1 / 2^e) = 254 - (127 + e)

    for (int vec_idx = 0; vec_idx < ITERATIONS; ++vec_idx) {
        sfpi::vFloat col_max = sfpi::dst_reg[0];
        sfpi::vFloat scale = 1.0f;
        sfpi::vFloat inv_scale = 1.0f;

        v_if(col_max > 0.0f) {
            sfpi::vInt raw_bits = sfpi::as<sfpi::vInt>(col_max);
            v_if(raw_bits < kMinPow2Bits) { raw_bits = kMinPow2Bits; }
            v_endif;
            v_if(raw_bits > kMaxPow2Bits) { raw_bits = kMaxPow2Bits; }
            v_endif;

            // Round up to the next power of two whenever any mantissa bit is set.
            sfpi::vInt exp_bits = raw_bits & kExpMask;
            sfpi::vInt mantissa_bits = raw_bits & kMantissaMask;
            sfpi::vInt scale_bits = exp_bits;
            v_if(mantissa_bits != 0) { scale_bits = exp_bits + kOneExpStep; }
            v_endif;
            v_if(scale_bits > kMaxPow2Bits) { scale_bits = kMaxPow2Bits; }
            v_endif;

            sfpi::vInt inv_scale_bits = kInvExpBias - scale_bits;
            scale = sfpi::as<sfpi::vFloat>(scale_bits);
            inv_scale = sfpi::as<sfpi::vFloat>(inv_scale_bits);
        }
        v_endif;

        sfpi::dst_reg[1 * kSfpiVectorsPerFp32Tile] = inv_scale;
        sfpi::dst_reg[2 * kSfpiVectorsPerFp32Tile] = scale;
        sfpi::dst_reg++;
    }
}

// Slices one FP32 weight tile in DEST[0] into `NUM_SLICES` fixed-point `BITS_PER_SLICE`-bit slices:
//   - Normalizes DEST[0] into [-1, 1] by multiplying with exact power-of-two `inv_scale` (DEST[1]).
//   - Extracts each slice via the IEEE-754 rounding constant trick `(residual + c) - c`.
//   - Multiplies every slice back by exact power-of-two `scale` (DEST[2]) so each slice fits
//     bit-exactly in bfloat16 (no separate scale tensor needed during matmul).
//
// Outputs: slices 0 .. NUM_SLICES-2 -> DEST[3 .. 3 + NUM_SLICES - 2]; final slice -> DEST[0].
// Preserves DEST[1] (`inv_scale`) and DEST[2] (`scale`) for subsequent K-tiles in the same column.
template <int NUM_SLICES, int BITS_PER_SLICE>
inline void slice_b_pow2_tile() {
    static_assert(NUM_SLICES >= 1 && NUM_SLICES <= 6, "NUM_SLICES must be in [1, 6]");

    for (int vec_idx = 0; vec_idx < static_cast<int>(kSfpiVectorsPerFace); ++vec_idx) {
        sfpi::vFloat inv_scale = sfpi::dst_reg[1 * kSfpiVectorsPerFp32Tile];
        sfpi::vFloat scale = sfpi::dst_reg[2 * kSfpiVectorsPerFp32Tile];
        sfpi::vFloat residual = sfpi::dst_reg[0] * inv_scale;

#pragma GCC unroll 6
        for (int slice_idx = 0; slice_idx < NUM_SLICES; ++slice_idx) {
            sfpi::vFloat round_const = slice_rounding_const(BITS_PER_SLICE, slice_idx);
            sfpi::vFloat quantized_slice = residual + round_const;
            quantized_slice = quantized_slice - round_const;
            sfpi::vFloat scaled_slice = quantized_slice * scale;

            if (slice_idx + 1 < NUM_SLICES) {
                sfpi::dst_reg[(3 + slice_idx) * kSfpiVectorsPerFp32Tile] = scaled_slice;
                residual = residual - quantized_slice;
            } else {
                sfpi::dst_reg[0] = scaled_slice;
            }
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ozaki_sfpu
#endif  // TRISC_MATH

#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "sfpi.h"

namespace ozaki_sfpu {

// Two-phase reciprocal-free minimax polynomial GELU matching CPU FP32 `0.5 * x * (1 + erf(x / sqrt(2)))`:
//   - Phase A (|x| < 2.0):  0.5 * x * erf(x / sqrt(2)) is an even function of x, so
//       GELU(x) = 0.5 * x + u * P_A(u),  where u = x^2 (degree-7 minimax polynomial).
//   - Phase B (|x| >= 2.0): erf(x / sqrt(2)) saturates to +/-1.0 in FP32 by |x| = 5.625, so
//       GELU(x) = x * (0.5 + sign(x) * P_B(min(|x|, 5.625) - 3.8125))
//     where 3.8125 = (2.0 + 5.625) / 2 centers the interval [2.0, 5.625] around 0 (degree-13 polynomial).
//
// Evaluating 3 vectors at a time (`gelu3_rows<3>`) amortizes loading each polynomial coefficient
// across 3 FMAs, reducing SFPU instruction count on Blackhole.
constexpr int kGeluPhaseACoeffsCount = 8;
constexpr int kGeluPhaseBCoeffsCount = 14;
constexpr float kGeluSplitPoint = 2.0f;
constexpr float kGeluSaturationX = 5.625f;
constexpr float kGeluPhaseBCenter = 3.8125f;

constexpr float kGeluPhaseACoeffs[kGeluPhaseACoeffsCount] = {
    3.989422619e-01f, -6.649030000e-02f, 9.973166510e-03f, -1.186553738e-03f,
    1.146679642e-04f, -9.023328857e-06f, 5.327793815e-07f, -1.737863187e-08f};

constexpr float kGeluPhaseBCoeffs[kGeluPhaseBCoeffsCount] = {
    4.999312162e-01f, 2.783791570e-04f, -5.306559615e-04f, 6.280199741e-04f, -5.101613933e-04f,
    2.946656023e-04f, -1.191706106e-04f, 3.000639481e-05f, -1.571067742e-06f, -2.380849537e-06f,
    1.065696438e-06f, -1.249460553e-07f, -4.525635688e-08f, 1.235174363e-08f};

template <int NUM_ROWS>
sfpi_inline void gelu3_rows() {
    // Phase A: |x| < 2.0  ->  0.5 * x + x^2 * P_A(x^2) via Horner's method.
    {
        sfpi::vFloat x_sq_0 = sfpi::dst_reg[0];
        x_sq_0 = x_sq_0 * x_sq_0;
        sfpi::vFloat x_sq_1 = sfpi::dst_reg[1];
        x_sq_1 = x_sq_1 * x_sq_1;
        sfpi::vFloat x_sq_2 = sfpi::dst_reg[NUM_ROWS > 2 ? 2 : 1];
        if constexpr (NUM_ROWS > 2) {
            x_sq_2 = x_sq_2 * x_sq_2;
        }

        sfpi::vFloat poly_0, poly_1, poly_2;
        {
            sfpi::vFloat coeff_top = kGeluPhaseACoeffs[kGeluPhaseACoeffsCount - 1];
            sfpi::vFloat coeff_next = kGeluPhaseACoeffs[kGeluPhaseACoeffsCount - 2];
            poly_0 = coeff_top * x_sq_0 + coeff_next;
            poly_1 = coeff_top * x_sq_1 + coeff_next;
            if constexpr (NUM_ROWS > 2) {
                poly_2 = coeff_top * x_sq_2 + coeff_next;
            }
        }
#pragma GCC unroll 32
        for (int coeff_idx = kGeluPhaseACoeffsCount - 3; coeff_idx >= 0; --coeff_idx) {
            sfpi::vFloat coeff = kGeluPhaseACoeffs[coeff_idx];
            poly_0 = poly_0 * x_sq_0 + coeff;
            poly_1 = poly_1 * x_sq_1 + coeff;
            if constexpr (NUM_ROWS > 2) {
                poly_2 = poly_2 * x_sq_2 + coeff;
            }
        }

        poly_0 = poly_0 * x_sq_0;
        poly_1 = poly_1 * x_sq_1;
        if constexpr (NUM_ROWS > 2) {
            poly_2 = poly_2 * x_sq_2;
        }

        {
            sfpi::vFloat x_val = sfpi::dst_reg[0];
            poly_0 = x_val * 0.5f + poly_0;
            v_if(sfpi::abs(x_val) < kGeluSplitPoint) { sfpi::dst_reg[0] = poly_0; }
            v_endif;
        }
        {
            sfpi::vFloat x_val = sfpi::dst_reg[1];
            poly_1 = x_val * 0.5f + poly_1;
            v_if(sfpi::abs(x_val) < kGeluSplitPoint) { sfpi::dst_reg[1] = poly_1; }
            v_endif;
        }
        if constexpr (NUM_ROWS > 2) {
            sfpi::vFloat x_val = sfpi::dst_reg[2];
            poly_2 = x_val * 0.5f + poly_2;
            v_if(sfpi::abs(x_val) < kGeluSplitPoint) { sfpi::dst_reg[2] = poly_2; }
            v_endif;
        }
    }

    // Phase B: |x| >= 2.0  ->  x * (0.5 + sign(x) * P_B(min(|x|, 5.625) - 3.8125)).
    {
        sfpi::vFloat shifted_abs_0 = sfpi::dst_reg[0];
        shifted_abs_0 = sfpi::min(sfpi::abs(shifted_abs_0), kGeluSaturationX) - kGeluPhaseBCenter;
        sfpi::vFloat shifted_abs_1 = sfpi::dst_reg[1];
        shifted_abs_1 = sfpi::min(sfpi::abs(shifted_abs_1), kGeluSaturationX) - kGeluPhaseBCenter;
        sfpi::vFloat shifted_abs_2 = sfpi::dst_reg[NUM_ROWS > 2 ? 2 : 1];
        if constexpr (NUM_ROWS > 2) {
            shifted_abs_2 = sfpi::min(sfpi::abs(shifted_abs_2), kGeluSaturationX) - kGeluPhaseBCenter;
        }

        sfpi::vFloat half_erf_0, half_erf_1, half_erf_2;
        {
            sfpi::vFloat coeff_top = kGeluPhaseBCoeffs[kGeluPhaseBCoeffsCount - 1];
            sfpi::vFloat coeff_next = kGeluPhaseBCoeffs[kGeluPhaseBCoeffsCount - 2];
            half_erf_0 = coeff_top * shifted_abs_0 + coeff_next;
            half_erf_1 = coeff_top * shifted_abs_1 + coeff_next;
            if constexpr (NUM_ROWS > 2) {
                half_erf_2 = coeff_top * shifted_abs_2 + coeff_next;
            }
        }
#pragma GCC unroll 32
        for (int coeff_idx = kGeluPhaseBCoeffsCount - 3; coeff_idx >= 0; --coeff_idx) {
            sfpi::vFloat coeff = kGeluPhaseBCoeffs[coeff_idx];
            half_erf_0 = half_erf_0 * shifted_abs_0 + coeff;
            half_erf_1 = half_erf_1 * shifted_abs_1 + coeff;
            if constexpr (NUM_ROWS > 2) {
                half_erf_2 = half_erf_2 * shifted_abs_2 + coeff;
            }
        }

        {
            sfpi::vFloat x_val = sfpi::dst_reg[0];
            half_erf_0 = x_val * (sfpi::copysgn(half_erf_0, x_val) + 0.5f);
            v_if(sfpi::abs(x_val) >= kGeluSplitPoint) { sfpi::dst_reg[0] = half_erf_0; }
            v_endif;
        }
        {
            sfpi::vFloat x_val = sfpi::dst_reg[1];
            half_erf_1 = x_val * (sfpi::copysgn(half_erf_1, x_val) + 0.5f);
            v_if(sfpi::abs(x_val) >= kGeluSplitPoint) { sfpi::dst_reg[1] = half_erf_1; }
            v_endif;
        }
        if constexpr (NUM_ROWS > 2) {
            sfpi::vFloat x_val = sfpi::dst_reg[2];
            half_erf_2 = x_val * (sfpi::copysgn(half_erf_2, x_val) + 0.5f);
            v_if(sfpi::abs(x_val) >= kGeluSplitPoint) { sfpi::dst_reg[2] = half_erf_2; }
            v_endif;
        }
    }
}

// Applies exact-FP32 GELU to one 16x16 face (8 SFPI vectors = 3 + 3 + 2).
template <int ITERATIONS>
inline void gelu3_fp32() {
    static_assert(ITERATIONS == 8);
    gelu3_rows<3>();
    sfpi::dst_reg += 3;
    gelu3_rows<3>();
    sfpi::dst_reg += 3;
    gelu3_rows<2>();
    sfpi::dst_reg += 2;
}

#if defined(TRISC_PACK)
// Pack-thread (TRISC_PACK / thread 2) GELU helpers used in USE_LINOVL mode to overlap
// SFPU GELU on one DEST half while TRISC_MATH executes matmuls on the opposite DEST half.

inline void t2_begin() {
    using namespace ckernel;
    constexpr uint32_t kSfpConfigResetReg = 0xFu;
    TTI_SFPCONFIG(0, kSfpConfigResetReg, 1);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, 0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

inline void t2_end() {
    using namespace ckernel;
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, 0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// Runs `gelu3_fp32` across all 4 faces of FP32 DEST tile `tile_idx` from the pack thread.
inline void t2_gelu_tile(uint32_t tile_idx) {
    using namespace ckernel;
    constexpr uint32_t kRowsPerFp32Tile = 64u;
    constexpr int kFacesPerTile = 4;

    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, tile_idx * kRowsPerFp32Tile);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (int face_idx = 0; face_idx < kFacesPerTile; ++face_idx) {
        gelu3_fp32<8>();
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
#endif  // TRISC_PACK

}  // namespace ozaki_sfpu
#endif  // TRISC_MATH || TRISC_PACK

// =============================================================================
// MATH-thread dispatch macros
// =============================================================================

// Configure SFPLOADMACRO for subsequent OZ_BINOP_D calls (SUB / ADD / MUL).
#define OZ_CFG_SUB() MATH(ozaki_sfpu::cfg_binop_macro(0))
#define OZ_CFG_ADD() MATH(ozaki_sfpu::cfg_binop_macro(1))
#define OZ_CFG_MUL() MATH(ozaki_sfpu::cfg_binop_macro(2))

// Run configured binary op between DEST[BASE] and DEST[BASE + TILE_STRIDE] (reversed if REV == true).
#define OZ_BINOP_D(BASE, TILE_STRIDE, REV) \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::binop_macro_d<TILE_STRIDE, REV>, BASE, VectorMode::RC_custom)))

// Preload replay buffer once before a loop of OZ_BINOP_D_FAST(BASE) calls.
#define OZ_LOAD_BINOP_REPLAY(TILE_STRIDE, REV) MATH((ozaki_sfpu::load_binop_macro_replay<TILE_STRIDE, REV>()))
#define OZ_BINOP_D_FAST(BASE) \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::binop_macro_d_fast<0>, BASE, VectorMode::RC_custom)))

// Run exact-FP32 minimax GELU in-place on FP32 DEST tile `DST`.
#define OZ_GELU3_TILE(DST) \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::gelu3_fp32<8>, DST, VectorMode::RC)))

// Per-column max(|x|) across all 32 rows of DEST[0], broadcast back into DEST[0].
#define OZ_COLMAX_BCAST_DST0() \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::colmax_abs_bcast_dst0<0>, 0, VectorMode::RC_custom)))

// Compute exact power-of-two inv_scale (DEST[1]) and scale (DEST[2]) from column maxes in DEST[0].
#define OZ_POW2_SCALE_DST0() \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::pow2_col_scale_from_dst0<8>, 0, VectorMode::RC)))

// Slice weight tile DEST[0] into NUM_SLICES fixed-point BITS-bit slices with power-of-two scale folded in.
#define OZ_SLICE_B_POW2(NUM_SLICES, BITS) \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::slice_b_pow2_tile<NUM_SLICES, BITS>, 0, VectorMode::RC)))
