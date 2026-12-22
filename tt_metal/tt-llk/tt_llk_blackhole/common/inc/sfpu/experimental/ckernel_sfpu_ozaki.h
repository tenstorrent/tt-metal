// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Blackhole SFPU kernels for exact-FP32 Ozaki matrix multiplication and weight slicing.
//
// DEST / SFPU layout on Blackhole:
//   - Each 32x32 FP32 tile occupies 64 rows in DEST (four 16x16 faces x 16 rows/face).
//   - One SFPI vector (LREG) covers 32 elements = 2 DEST rows (8 vectors/face, 32 vectors/tile).
//   - The 8 FP32 DEST tile slots are indexed 0..7 at row offsets `tile_idx * 64`.
//
// Relies on the ADDR_MOD_6 (dest += 2) and ADDR_MOD_7 (zero advance) invariants established
// by `_llk_math_hw_configure_` and `_llk_pack_hw_configure_`.

#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "llk_assert.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_load_config.h"

namespace ckernel
{

namespace sfpu
{

inline constexpr std::uint32_t kOzakiDestRowsPerFp32Tile    = 64u;
inline constexpr std::uint32_t kOzakiSfpiVectorsPerFp32Tile = 32u;
inline constexpr std::uint32_t kOzakiSfpiVectorsPerFace     = 8u;
inline constexpr std::uint32_t kOzakiBinopOpSub             = 0u;
inline constexpr std::uint32_t kOzakiBinopOpAdd             = 1u;
inline constexpr std::uint32_t kOzakiBinopOpMul             = 2u;
inline constexpr std::uint32_t kOzakiBinopReplayStart       = 0u;

#if defined(TRISC_MATH)

// Computes the IEEE-754 "magic rounding constant" `1.5 * 2^(24 - bits_per_slice * (slice_idx + 1))`.
// For any normalized residual `r` in [-1, 1], `(r + c) - c` rounds `r` to the nearest multiple of
// `2^(-bits_per_slice * (slice_idx + 1))` using hardware round-to-nearest-even without crossing
// a power-of-two exponent boundary (guaranteed by setting the MSB mantissa bit `0x400000`).
constexpr float _ozaki_slice_rounding_const_(const std::uint32_t bits_per_slice, const std::uint32_t slice_idx)
{
    constexpr std::uint32_t kFp32ExpBias         = 127u;
    constexpr std::uint32_t kFp32SignificandBits = 24u;
    constexpr std::uint32_t kFp32HalfMantissaBit = 0x400000u; // Encodes 1.5 * 2^exp
    const std::uint32_t biased_exp               = kFp32ExpBias + kFp32SignificandBits - bits_per_slice * (slice_idx + 1u);
    return __builtin_bit_cast(float, (biased_exp << 23) | kFp32HalfMantissaBit);
}

#ifdef DISABLE_SFPLOADMACRO
// Non-macro fallback used when TT_METAL_DISABLE_SFPLOADMACRO=1 (e.g. ttsim).
// Mirrors the SFPLOADMACRO path's op-selection and replay-buffer APIs using plain
// SFPLOAD / SFPMAD|SFPADD|SFPMUL / SFPSTORE instructions.
//
// Ordering requirement: `_ozaki_binop_cfg_` must be followed by `_ozaki_binop_load_replay_`
// before any `_ozaki_binop_d_fast_` call because the fallback bakes the selected op directly
// into the replay buffer, and `_ozaki_binop_d_` overwrites the preloaded replay buffer.
inline constexpr std::uint32_t kOzakiBinopOpUnset = 0xFFFFFFFFu;
inline std::uint32_t g_ozaki_binop_op             = kOzakiBinopOpSub;
#ifdef ENABLE_LLK_ASSERT
inline std::uint32_t g_ozaki_binop_replay_op = kOzakiBinopOpUnset;
#else
extern std::uint32_t g_ozaki_binop_replay_op;
#endif

// Number of Tensix instructions emitted by `_ozaki_binop_emit_one_vec_`
// (2x SFPLOAD + 1x SFPMAD/SFPADD/SFPMUL + 1x SFPNOP + 1x SFPSTORE).
inline constexpr std::uint32_t kOzakiBinopFallbackReplayLen = 5u;

inline void _ozaki_binop_cfg_(const std::uint32_t op)
{
    g_ozaki_binop_op = op;
}

template <int TILE_STRIDE, bool REVERSE>
inline void _ozaki_binop_emit_one_vec_(const std::uint32_t op)
{
    constexpr std::uint32_t kStrideRows       = TILE_STRIDE * kOzakiDestRowsPerFp32Tile;
    constexpr std::uint32_t kSrcOperandOffset = REVERSE ? 0u : kStrideRows;
    constexpr std::uint32_t kDstOperandOffset = REVERSE ? kStrideRows : 0u;

    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kDstOperandOffset);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kSrcOperandOffset);
    if (op == kOzakiBinopOpSub)
    {
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LCONST_neg1, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    }
    else if (op == kOzakiBinopOpAdd)
    {
        TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    }
    else
    {
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    }
    // 1-cycle MAD-pipe writeback latency before SFPSTORE reads LREG0.
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kDstOperandOffset);
}

template <int TILE_STRIDE, bool REVERSE>
inline void _ozaki_binop_d_()
{
    const std::uint32_t op = g_ozaki_binop_op;
    // Overwrites the replay buffer with this call's <TILE_STRIDE, REVERSE>; invalidate any
    // previously preloaded replay so a subsequent `_ozaki_binop_d_fast_` requires reloading.
    LLK_ASSERT_BLOCK(g_ozaki_binop_replay_op = kOzakiBinopOpUnset);
    load_replay_buf<Exec>(
        kOzakiBinopReplayStart /*start*/,
        kOzakiBinopFallbackReplayLen /*len*/,
        [op] { _ozaki_binop_emit_one_vec_<TILE_STRIDE, REVERSE>(op); });
    for (std::uint32_t i = 1u; i < kOzakiSfpiVectorsPerFp32Tile; ++i)
    {
        TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopFallbackReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    }
    // Drain the final SFPSTORE before returning to the SFPU wrapper epilogue.
    TTI_SFPNOP;
}

template <int TILE_STRIDE, bool REVERSE>
inline void _ozaki_binop_load_replay_()
{
    const std::uint32_t op = g_ozaki_binop_op;
    LLK_ASSERT_BLOCK(g_ozaki_binop_replay_op = op);
    load_replay_buf<NoExec>(
        kOzakiBinopReplayStart /*start*/,
        kOzakiBinopFallbackReplayLen /*len*/,
        [op] { _ozaki_binop_emit_one_vec_<TILE_STRIDE, REVERSE>(op); });
}

template <int DUMMY = 0>
inline void _ozaki_binop_d_fast_()
{
    LLK_ASSERT(
        g_ozaki_binop_replay_op == g_ozaki_binop_op,
        "ozaki_binop_load_replay must be called after ozaki_binop_cfg (and after any ozaki_binop_tile) before ozaki_binop_tile_fast");
    for (std::uint32_t i = 0u; i < kOzakiSfpiVectorsPerFp32Tile; ++i)
    {
        TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopFallbackReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    }
    // Drain the final SFPSTORE before returning to the SFPU wrapper epilogue.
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
inline void _ozaki_binop_cfg_(const std::uint32_t op)
{
    constexpr std::uint32_t kMacroInsnSlotSeq2 = 14u;   // Micro-op slot triggered by sequence 2 (uses LREG3)
    constexpr std::uint32_t kMacroInsnSlotSeq3 = 15u;   // Micro-op slot triggered by sequence 3 (uses LREG4)
    constexpr std::uint32_t kMacroSeqCfgBase   = 4u;    // SFPCONFIG reg `4 + seq` configures macro sequence `seq`
    constexpr std::uint32_t kMacroEnableCfgReg = 8u;    // SFPCONFIG reg 8 enables/masks macro sequences
    constexpr std::uint32_t kMacroEnableMask   = 0xff0u; // Enable sequence scheduling on all active lanes

    // Encodings for SFPLOADMACRO sequence descriptors (programmed via SFPLOADI -> SFPCONFIG):
    //   - Lower word selects the MAD instruction slot (6 -> slot 14, 7 -> slot 15) and flags (`0x80` for MUL).
    //   - Upper word encodes pipeline latency (writeback delay 2, store-pipe delay 3).
    constexpr std::uint32_t kSeq2LowerAddSub = (((0u << 3) | 6u) << 8) | 0u;
    constexpr std::uint32_t kSeq3LowerAddSub = (((0u << 3) | 7u) << 8) | 0u;
    constexpr std::uint32_t kSeq2LowerMul    = ((0x80u | (0u << 3) | 6u) << 8) | 0u;
    constexpr std::uint32_t kSeq3LowerMul    = ((0x80u | (0u << 3) | 7u) << 8) | 0u;
    constexpr std::uint32_t kSeqUpperTiming  = (((2u << 3) | 3u) << 8) | 0u;

    _init_sfpu_config_reg();

    if (op == kOzakiBinopOpSub)
    {
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_neg1, p_sfpu::LREG0, kMacroInsnSlotSeq2, 0);
        TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_neg1, p_sfpu::LREG0, kMacroInsnSlotSeq3, 0);
    }
    else if (op == kOzakiBinopOpAdd)
    {
        TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG0, kMacroInsnSlotSeq2, 0);
        TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG0, kMacroInsnSlotSeq3, 0);
    }
    else
    {
        TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG0, p_sfpu::LCONST_0, kMacroInsnSlotSeq2, 0);
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LCONST_0, kMacroInsnSlotSeq3, 0);
    }

    const std::uint32_t seq2_lower = (op == kOzakiBinopOpMul) ? kSeq2LowerMul : kSeq2LowerAddSub;
    const std::uint32_t seq3_lower = (op == kOzakiBinopOpMul) ? kSeq3LowerMul : kSeq3LowerAddSub;

    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, seq2_lower);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, kSeqUpperTiming);
    TTI_SFPCONFIG(0, kMacroSeqCfgBase + 2u, 0);
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, seq3_lower);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, kSeqUpperTiming);
    TTI_SFPCONFIG(0, kMacroSeqCfgBase + 3u, 0);

    TTI_SFPCONFIG(kMacroEnableMask, kMacroEnableCfgReg, 1);
    // 2-cycle SFPCONFIG pipeline visibility hazard before any SFPLOADMACRO executes.
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// Replay lengths for `_ozaki_binop_emit_macro_block_`:
//   - Full block: 12 instructions = 6 vectors (2 instructions/vector).
//   - Tail block:  4 instructions = 2 vectors (5 * 6 + 2 = 32 vectors/tile).
inline constexpr std::uint32_t kOzakiBinopMacroReplayLen     = 12u;
inline constexpr std::uint32_t kOzakiBinopMacroTailReplayLen = 4u;

// Emits the 12-instruction SFPLOADMACRO replay block covering 6 vectors (alternating LREG3/seq2
// and LREG4/seq3 with rotating LREG0..2 targets).
template <int TILE_STRIDE, bool REVERSE>
inline void _ozaki_binop_emit_macro_block_()
{
    constexpr std::uint32_t kStrideRows       = TILE_STRIDE * kOzakiDestRowsPerFp32Tile;
    constexpr std::uint32_t kSrcOperandOffset = REVERSE ? 0u : kStrideRows;
    constexpr std::uint32_t kDstOperandOffset = REVERSE ? kStrideRows : 0u;
    constexpr std::uint32_t kSeq2             = 2u << 2;
    constexpr std::uint32_t kSeq3             = 3u << 2;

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
}

// Executes the previously configured binary op across all 32 vectors of two FP32 DEST tiles
// separated by `TILE_STRIDE` tiles (base tile selected by `_llk_math_eltwise_unary_sfpu_params_`):
//   REVERSE == false: DEST[base]               op= DEST[base + TILE_STRIDE]
//   REVERSE == true:  DEST[base + TILE_STRIDE] op= DEST[base]
// Executing the 12-instruction block 1 + 4 times plus 4 tail instructions covers 6 * 5 + 2 = 32 vectors.
template <int TILE_STRIDE, bool REVERSE>
inline void _ozaki_binop_d_()
{
    load_replay_buf<Exec>(kOzakiBinopReplayStart /*start*/, kOzakiBinopMacroReplayLen /*len*/, [] { _ozaki_binop_emit_macro_block_<TILE_STRIDE, REVERSE>(); });
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroTailReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    // Drain the 3-cycle SFPLOADMACRO deferred store pipeline before subsequent DEST/RWC instructions.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// Preload the 12-instruction binop macro replay buffer once before a loop of `_ozaki_binop_d_fast_()` calls.
template <int TILE_STRIDE, bool REVERSE>
inline void _ozaki_binop_load_replay_()
{
    load_replay_buf<NoExec>(
        kOzakiBinopReplayStart /*start*/,
        kOzakiBinopMacroReplayLen /*len*/,
        [] { _ozaki_binop_emit_macro_block_<TILE_STRIDE, REVERSE>(); });
}

// Executes the preloaded binop macro replay buffer across all 32 vectors of the tile (no reload overhead).
template <int DUMMY = 0>
inline void _ozaki_binop_d_fast_()
{
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    TTI_REPLAY(kOzakiBinopReplayStart /*start_idx*/, kOzakiBinopMacroTailReplayLen /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    // Drain the 3-cycle SFPLOADMACRO deferred store pipeline before subsequent DEST/RWC instructions.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}
#endif // DISABLE_SFPLOADMACRO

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
inline void _ozaki_colmax_abs_bcast_dst0_()
{
    constexpr std::uint32_t kUpperFaceRowBase[4] = {0, 2, 16, 18};
    constexpr std::uint32_t kLowerFaceRowBase[4] = {32, 34, 48, 50};

#pragma GCC unroll 4
    for (int stripe = 0; stripe < 4; ++stripe)
    {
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
template <int ITERATIONS = 8>
inline void _ozaki_pow2_col_scale_from_dst0_()
{
    constexpr int kMinPow2Bits  = 0x00800000; // FP32 bit pattern for 2^-126
    constexpr int kMaxPow2Bits  = 0x7E800000; // FP32 bit pattern for 2^126
    constexpr int kExpMask      = 0x7F800000; // IEEE-754 exponent field
    constexpr int kMantissaMask = 0x007FFFFF; // IEEE-754 mantissa field
    constexpr int kOneExpStep   = 0x00800000; // +1 to IEEE-754 exponent (multiply by 2)
    constexpr int kInvExpBias   = 0x7F000000; // (2 * 127) << 23: exp(1 / 2^e) = 254 - (127 + e)

    for (int vec_idx = 0; vec_idx < ITERATIONS; ++vec_idx)
    {
        sfpi::vFloat col_max   = sfpi::dst_reg[0];
        sfpi::vFloat scale     = 1.0f;
        sfpi::vFloat inv_scale = 1.0f;

        v_if(col_max > 0.0f)
        {
            sfpi::vInt raw_bits = sfpi::as<sfpi::vInt>(col_max);
            v_if(raw_bits < kMinPow2Bits)
            {
                raw_bits = kMinPow2Bits;
            }
            v_endif;
            v_if(raw_bits > kMaxPow2Bits)
            {
                raw_bits = kMaxPow2Bits;
            }
            v_endif;

            // Round up to the next power of two whenever any mantissa bit is set.
            sfpi::vInt exp_bits      = raw_bits & kExpMask;
            sfpi::vInt mantissa_bits = raw_bits & kMantissaMask;
            sfpi::vInt scale_bits    = exp_bits;
            v_if(mantissa_bits != 0)
            {
                scale_bits = exp_bits + kOneExpStep;
            }
            v_endif;
            v_if(scale_bits > kMaxPow2Bits)
            {
                scale_bits = kMaxPow2Bits;
            }
            v_endif;

            sfpi::vInt inv_scale_bits = kInvExpBias - scale_bits;
            scale                     = sfpi::as<sfpi::vFloat>(scale_bits);
            inv_scale                 = sfpi::as<sfpi::vFloat>(inv_scale_bits);
        }
        v_endif;

        sfpi::dst_reg[1 * kOzakiSfpiVectorsPerFp32Tile] = inv_scale;
        sfpi::dst_reg[2 * kOzakiSfpiVectorsPerFp32Tile] = scale;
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
inline void _ozaki_slice_b_pow2_tile_()
{
    static_assert(NUM_SLICES >= 1 && NUM_SLICES <= 6, "NUM_SLICES must be in [1, 6]");

    for (int vec_idx = 0; vec_idx < static_cast<int>(kOzakiSfpiVectorsPerFace); ++vec_idx)
    {
        sfpi::vFloat inv_scale = sfpi::dst_reg[1 * kOzakiSfpiVectorsPerFp32Tile];
        sfpi::vFloat scale     = sfpi::dst_reg[2 * kOzakiSfpiVectorsPerFp32Tile];
        sfpi::vFloat residual  = sfpi::dst_reg[0] * inv_scale;

#pragma GCC unroll 6
        for (int slice_idx = 0; slice_idx < NUM_SLICES; ++slice_idx)
        {
            sfpi::vFloat round_const     = _ozaki_slice_rounding_const_(BITS_PER_SLICE, slice_idx);
            sfpi::vFloat quantized_slice = residual + round_const;
            quantized_slice              = quantized_slice - round_const;
            sfpi::vFloat scaled_slice    = quantized_slice * scale;

            if (slice_idx + 1 < NUM_SLICES)
            {
                sfpi::dst_reg[(3 + slice_idx) * kOzakiSfpiVectorsPerFp32Tile] = scaled_slice;
                residual                                                      = residual - quantized_slice;
            }
            else
            {
                sfpi::dst_reg[0] = scaled_slice;
            }
        }
        sfpi::dst_reg++;
    }
}

#endif // TRISC_MATH

#if defined(TRISC_MATH) || defined(TRISC_PACK)

// Two-phase reciprocal-free minimax polynomial GELU matching CPU FP32 `0.5 * x * (1 + erf(x / sqrt(2)))`:
//   - Phase A (|x| < 2.0):  0.5 * x * erf(x / sqrt(2)) is an even function of x, so
//       GELU(x) = 0.5 * x + u * P_A(u),  where u = x^2 (degree-7 minimax polynomial).
//   - Phase B (|x| >= 2.0): erf(x / sqrt(2)) saturates to +/-1.0 in FP32 by |x| = 5.625, so
//       GELU(x) = x * (0.5 + sign(x) * P_B(min(|x|, 5.625) - 3.8125))
//     where 3.8125 = (2.0 + 5.625) / 2 centers the interval [2.0, 5.625] around 0 (degree-13 polynomial).
//
// Evaluating 3 vectors at a time (`_ozaki_gelu3_rows_<3>`) amortizes loading each polynomial coefficient
// across 3 FMAs, reducing SFPU instruction count on Blackhole.
inline constexpr int kOzakiGeluPhaseACoeffsCount = 8;
inline constexpr int kOzakiGeluPhaseBCoeffsCount = 14;
inline constexpr float kOzakiGeluSplitPoint      = 2.0f;
inline constexpr float kOzakiGeluSaturationX     = 5.625f;
inline constexpr float kOzakiGeluPhaseBCenter    = 3.8125f;

inline constexpr float kOzakiGeluPhaseACoeffs[kOzakiGeluPhaseACoeffsCount] = {
    3.989422619e-01f,
    -6.649030000e-02f,
    9.973166510e-03f,
    -1.186553738e-03f,
    1.146679642e-04f,
    -9.023328857e-06f,
    5.327793815e-07f,
    -1.737863187e-08f,
};

inline constexpr float kOzakiGeluPhaseBCoeffs[kOzakiGeluPhaseBCoeffsCount] = {
    4.999312162e-01f,
    2.783791570e-04f,
    -5.306559615e-04f,
    6.280199741e-04f,
    -5.101613933e-04f,
    2.946656023e-04f,
    -1.191706106e-04f,
    3.000639481e-05f,
    -1.571067742e-06f,
    -2.380849537e-06f,
    1.065696438e-06f,
    -1.249460553e-07f,
    -4.525635688e-08f,
    1.235174363e-08f,
};

template <int NUM_ROWS>
sfpi_inline void _ozaki_gelu3_rows_()
{
    // Phase A: |x| < 2.0  ->  0.5 * x + x^2 * P_A(x^2) via Horner's method.
    {
        sfpi::vFloat x_sq_0 = sfpi::dst_reg[0];
        x_sq_0              = x_sq_0 * x_sq_0;
        sfpi::vFloat x_sq_1 = sfpi::dst_reg[1];
        x_sq_1              = x_sq_1 * x_sq_1;
        sfpi::vFloat x_sq_2 = sfpi::dst_reg[NUM_ROWS > 2 ? 2 : 1];
        if constexpr (NUM_ROWS > 2)
        {
            x_sq_2 = x_sq_2 * x_sq_2;
        }

        sfpi::vFloat poly_0;
        sfpi::vFloat poly_1;
        sfpi::vFloat poly_2;
        {
            sfpi::vFloat coeff_top  = kOzakiGeluPhaseACoeffs[kOzakiGeluPhaseACoeffsCount - 1];
            sfpi::vFloat coeff_next = kOzakiGeluPhaseACoeffs[kOzakiGeluPhaseACoeffsCount - 2];
            poly_0                  = coeff_top * x_sq_0 + coeff_next;
            poly_1                  = coeff_top * x_sq_1 + coeff_next;
            if constexpr (NUM_ROWS > 2)
            {
                poly_2 = coeff_top * x_sq_2 + coeff_next;
            }
        }
#pragma GCC unroll 32
        for (int coeff_idx = kOzakiGeluPhaseACoeffsCount - 3; coeff_idx >= 0; --coeff_idx)
        {
            sfpi::vFloat coeff = kOzakiGeluPhaseACoeffs[coeff_idx];
            poly_0             = poly_0 * x_sq_0 + coeff;
            poly_1             = poly_1 * x_sq_1 + coeff;
            if constexpr (NUM_ROWS > 2)
            {
                poly_2 = poly_2 * x_sq_2 + coeff;
            }
        }

        poly_0 = poly_0 * x_sq_0;
        poly_1 = poly_1 * x_sq_1;
        if constexpr (NUM_ROWS > 2)
        {
            poly_2 = poly_2 * x_sq_2;
        }

        {
            sfpi::vFloat x_val = sfpi::dst_reg[0];
            poly_0             = x_val * 0.5f + poly_0;
            v_if(sfpi::abs(x_val) < kOzakiGeluSplitPoint)
            {
                sfpi::dst_reg[0] = poly_0;
            }
            v_endif;
        }
        {
            sfpi::vFloat x_val = sfpi::dst_reg[1];
            poly_1             = x_val * 0.5f + poly_1;
            v_if(sfpi::abs(x_val) < kOzakiGeluSplitPoint)
            {
                sfpi::dst_reg[1] = poly_1;
            }
            v_endif;
        }
        if constexpr (NUM_ROWS > 2)
        {
            sfpi::vFloat x_val = sfpi::dst_reg[2];
            poly_2             = x_val * 0.5f + poly_2;
            v_if(sfpi::abs(x_val) < kOzakiGeluSplitPoint)
            {
                sfpi::dst_reg[2] = poly_2;
            }
            v_endif;
        }
    }

    // Phase B: |x| >= 2.0  ->  x * (0.5 + sign(x) * P_B(min(|x|, 5.625) - 3.8125)).
    {
        sfpi::vFloat shifted_abs_0 = sfpi::dst_reg[0];
        shifted_abs_0              = sfpi::min(sfpi::abs(shifted_abs_0), kOzakiGeluSaturationX) - kOzakiGeluPhaseBCenter;
        sfpi::vFloat shifted_abs_1 = sfpi::dst_reg[1];
        shifted_abs_1              = sfpi::min(sfpi::abs(shifted_abs_1), kOzakiGeluSaturationX) - kOzakiGeluPhaseBCenter;
        sfpi::vFloat shifted_abs_2 = sfpi::dst_reg[NUM_ROWS > 2 ? 2 : 1];
        if constexpr (NUM_ROWS > 2)
        {
            shifted_abs_2 = sfpi::min(sfpi::abs(shifted_abs_2), kOzakiGeluSaturationX) - kOzakiGeluPhaseBCenter;
        }

        sfpi::vFloat half_erf_0;
        sfpi::vFloat half_erf_1;
        sfpi::vFloat half_erf_2;
        {
            sfpi::vFloat coeff_top  = kOzakiGeluPhaseBCoeffs[kOzakiGeluPhaseBCoeffsCount - 1];
            sfpi::vFloat coeff_next = kOzakiGeluPhaseBCoeffs[kOzakiGeluPhaseBCoeffsCount - 2];
            half_erf_0              = coeff_top * shifted_abs_0 + coeff_next;
            half_erf_1              = coeff_top * shifted_abs_1 + coeff_next;
            if constexpr (NUM_ROWS > 2)
            {
                half_erf_2 = coeff_top * shifted_abs_2 + coeff_next;
            }
        }
#pragma GCC unroll 32
        for (int coeff_idx = kOzakiGeluPhaseBCoeffsCount - 3; coeff_idx >= 0; --coeff_idx)
        {
            sfpi::vFloat coeff = kOzakiGeluPhaseBCoeffs[coeff_idx];
            half_erf_0         = half_erf_0 * shifted_abs_0 + coeff;
            half_erf_1         = half_erf_1 * shifted_abs_1 + coeff;
            if constexpr (NUM_ROWS > 2)
            {
                half_erf_2 = half_erf_2 * shifted_abs_2 + coeff;
            }
        }

        {
            sfpi::vFloat x_val = sfpi::dst_reg[0];
            half_erf_0         = x_val * (sfpi::copysgn(half_erf_0, x_val) + 0.5f);
            v_if(sfpi::abs(x_val) >= kOzakiGeluSplitPoint)
            {
                sfpi::dst_reg[0] = half_erf_0;
            }
            v_endif;
        }
        {
            sfpi::vFloat x_val = sfpi::dst_reg[1];
            half_erf_1         = x_val * (sfpi::copysgn(half_erf_1, x_val) + 0.5f);
            v_if(sfpi::abs(x_val) >= kOzakiGeluSplitPoint)
            {
                sfpi::dst_reg[1] = half_erf_1;
            }
            v_endif;
        }
        if constexpr (NUM_ROWS > 2)
        {
            sfpi::vFloat x_val = sfpi::dst_reg[2];
            half_erf_2         = x_val * (sfpi::copysgn(half_erf_2, x_val) + 0.5f);
            v_if(sfpi::abs(x_val) >= kOzakiGeluSplitPoint)
            {
                sfpi::dst_reg[2] = half_erf_2;
            }
            v_endif;
        }
    }
}

// Applies exact-FP32 GELU to one 16x16 face (8 SFPI vectors = 3 + 3 + 2).
template <int ITERATIONS = 8>
inline void _ozaki_gelu3_fp32_()
{
    static_assert(ITERATIONS == 8);
    _ozaki_gelu3_rows_<3>();
    sfpi::dst_reg += 3;
    _ozaki_gelu3_rows_<3>();
    sfpi::dst_reg += 3;
    _ozaki_gelu3_rows_<2>();
    sfpi::dst_reg += 2;
}

#endif // TRISC_MATH || TRISC_PACK

#if defined(TRISC_PACK)

// Pack-thread (TRISC_PACK / thread 2) GELU helpers used in overlap mode to run SFPU GELU on one
// DEST half while TRISC_MATH executes matmuls on the opposite DEST half.
inline void _ozaki_pack_gelu_begin_()
{
    _init_sfpu_config_reg();
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, 0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

inline void _ozaki_pack_gelu_end_()
{
    // Wait for in-flight pack-thread SFPU writes before restoring DEST offset configuration.
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, 0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// Runs `_ozaki_gelu3_fp32_` across all 4 faces of FP32 DEST tile `tile_idx` from the pack thread.
inline void _ozaki_pack_gelu_tile_(const std::uint32_t tile_idx)
{
    constexpr int kFacesPerTile = 4;

    // Drain any prior pack-thread SFPU tile before reprogramming the DEST base offset.
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, tile_idx * kOzakiDestRowsPerFp32Tile);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (int face_idx = 0; face_idx < kFacesPerTile; ++face_idx)
    {
        _ozaki_gelu3_fp32_<8>();
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

#endif // TRISC_PACK

} // namespace sfpu

} // namespace ckernel
