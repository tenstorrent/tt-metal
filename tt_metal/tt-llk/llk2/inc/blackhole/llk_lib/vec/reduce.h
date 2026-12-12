// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_reduce: each row of a Dest tile reduced (max or sum) on the SFPU at the Dest's full width, the row's result in
// its column 0 (VecFunction::ReduceMax, ReduceSum). The arithmetic and the instruction sequence are 1.0's
// (sfpu_reduce<MAX|SUM, format, REDUCE_ROW> with one tile: perform_reduce_row_tile and its face-pair butterfly), so the
// results are 1.0's bit for bit, the order of the adds included:
//
//   per face pair (tile rows 0..15 at Dest row 0, rows 16..31 at Dest row 32), four 4-row groups A, B, C, D:
//     load each group's four vectors (left face even / odd columns, right face even / odd columns), fold them into
//     one vector per group (max: SFPSWAP min/max; sum: SFPADD in 1.0's tree order), then merge the groups across
//     lanes: A and B by one column (swap the odd columns under a lane mask, rotate by 1, fold), C and D the same, AB
//     and CD by two columns; fold by four; column c then holds group c % 4's row results. Store A, rotate D, C, B
//     into column 0 and store each to its own rows.
//
// Only column 0 of a row is its result: the even columns of faces 0 and 2 hold other rows' results (as 1.0, whose
// callers read column 0 only); the odd columns and faces 1 and 3 keep their input.
//
// Constants: the two lane masks of the merges in the programmable constant registers LREG13 (odd columns) and LREG14
// (columns with bit 1), derived from the lane id register LREG15 (1.0's init_row_merge_masks), written by init on
// every call. The swap direction (LaneConfig bit 8 clear: the max lands in the first operand) is the driver's lane
// config reset. SFPU state this writes: LREG0..7, LREG13, LREG14.
//
// 1.0 replays its sum's first vertical step from replay slots [0, 6) (recorded by sfpu_reduce_init); 2.0 issues the
// six SFPADDs inline: the same instructions in the same order, and no code-issued REPLAY for Ivan's replay pass to
// nest (knowledge/compiler.md). Loads and stores go through ADDR_MOD_7 (no step) at compile-time row offsets from the
// tile's Dest row: the driver calls face once per tile (whole_tile).
//
// Accepted: 32x32 tiles, one tile column (the Resolver refuses more: 1.0's cross-tile combine for ct_dim > 1 is not
// ported), Float32 in a 32-bit Dest (1.0 FP32 loads and stores) or Float16_b in a 16-bit Dest (FP16B). Not ported:
// MIN, AVG, integer formats, the column reduce.

#include <cstdint>

#include "ckernel.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/vec/common.h"

// One SFPU instruction word (opcodes >= 0x80 do not fit an int: cast before the template argument).
#define LLK2_VEC_REDUCE_OP(word) ::llk::platform::issue<static_cast<std::uint32_t>(word)>()

namespace llk::llk_lib
{

namespace vec_reduce_detail
{

using ckernel::p_sfpu;

enum class Fold : std::uint8_t
{
    Max, // SFPSWAP min/max: the larger value stays in the first register
    Sum  // SFPADD: first = first * 1 + second
};

inline constexpr std::uint32_t mod7 = ckernel::ADDR_MOD_7; // no step (the driver's)

// SFPLOAD / SFPSTORE format: FP32 with a 32-bit Dest, FP16B with a 16-bit one (1.0's GetSfpLoadStoreInstrMod).
constexpr std::uint32_t load_mode(const bool dest_fp32)
{
    return dest_fp32 ? 3 : 2;
}

// Instruction modifiers (the ISA's encodings, as sfpi names them).
inline constexpr std::uint32_t swap_min_max = 1;  // SFPSWAP_MOD1_VEC_MIN_MAX
inline constexpr std::uint32_t swap_plain   = 0;  // SFPSWAP_MOD1_SWAP
inline constexpr std::uint32_t setcc_lt0    = 0;  // SFPSETCC_MOD1_LREG_LT0
inline constexpr std::uint32_t shft2_ror1   = 3;  // SFPSHFT2_MOD1_SUBVEC_SHFLROR1: rotate lanes by one column
inline constexpr std::uint32_t shft_imm_vc  = 5;  // SFPSHFT ARG_IMM | ARG_IMM_USE_VC: VD = LREG[VC] << imm
inline constexpr std::uint32_t odd_shift    = 30; // LREG15 lane i = 2i: column bit 0 to the sign
inline constexpr std::uint32_t bit1_shift   = 29; // column bit 1 to the sign
inline constexpr std::uint32_t mask_odd     = p_sfpu::LREG13;
inline constexpr std::uint32_t mask_bit1    = p_sfpu::LREG14;

inline constexpr std::uint32_t odd_columns = 2;  // Dest row offset of a face's odd columns
inline constexpr std::uint32_t right_face  = 16; // Dest row offset of the right face of a face pair
inline constexpr std::uint32_t group_rows  = 4;  // tile rows per vector

template <std::uint32_t Lreg, std::uint32_t Mode, std::uint32_t Row>
inline __attribute__((always_inline)) void load()
{
    LLK2_VEC_REDUCE_OP(TT_OP_SFPLOAD(Lreg, Mode, mod7, Row));
}

template <std::uint32_t Lreg, std::uint32_t Mode, std::uint32_t Row>
inline __attribute__((always_inline)) void store()
{
    LLK2_VEC_REDUCE_OP(TT_OP_SFPSTORE(Lreg, Mode, mod7, Row));
}

// The four vectors of one 4-row group into Base..Base + 3: left face even, odd columns, right face even, odd.
template <std::uint32_t Base, std::uint32_t Mode, std::uint32_t Row>
inline __attribute__((always_inline)) void load_group()
{
    load<Base + 0, Mode, Row>();
    load<Base + 1, Mode, Row + odd_columns>();
    load<Base + 2, Mode, Row + right_face>();
    load<Base + 3, Mode, Row + right_face + odd_columns>();
}

// Dst = Dst op Src.
template <Fold F, std::uint32_t Dst, std::uint32_t Src>
inline __attribute__((always_inline)) void fold()
{
    if constexpr (F == Fold::Max)
    {
        LLK2_VEC_REDUCE_OP(TT_OP_SFPSWAP(0, Dst, Src, swap_min_max));
    }
    else
    {
        LLK2_VEC_REDUCE_OP(TT_OP_SFPADD(Dst, p_sfpu::LCONST_1, Src, Dst, 0));
    }
}

// Swap Keep and Other in the columns whose Mask lane has its sign set.
template <std::uint32_t Mask, std::uint32_t Keep, std::uint32_t Other>
inline __attribute__((always_inline)) void merge_select()
{
    LLK2_VEC_REDUCE_OP(TT_OP_SFPSETCC(0, Mask, 0, setcc_lt0));
    LLK2_VEC_REDUCE_OP(TT_OP_SFPSWAP(0, Keep, Other, swap_plain));
    LLK2_VEC_REDUCE_OP(TT_OP_SFPENCC(0, 0, 0, 0));
}

// Dst = Src rotated by one column.
template <std::uint32_t Src, std::uint32_t Dst>
inline __attribute__((always_inline)) void rotate()
{
    LLK2_VEC_REDUCE_OP(TT_OP_SFPSHFT2(0, Src, Dst, shft2_ror1));
}

// The 16 rows of one face pair at Dest rows Base..Base + 31 (1.0's perform_reduce_row_face_pair).
template <Fold F, std::uint32_t Mode, std::uint32_t Base>
inline __attribute__((always_inline)) void face_pair()
{
    constexpr std::uint32_t a  = Base;
    constexpr std::uint32_t b  = Base + group_rows;
    constexpr std::uint32_t c  = Base + 2 * group_rows;
    constexpr std::uint32_t d  = Base + 3 * group_rows;
    constexpr std::uint32_t L0 = p_sfpu::LREG0, L1 = p_sfpu::LREG1, L2 = p_sfpu::LREG2, L3 = p_sfpu::LREG3;
    constexpr std::uint32_t L4 = p_sfpu::LREG4, L5 = p_sfpu::LREG5, L6 = p_sfpu::LREG6, L7 = p_sfpu::LREG7;

    // A -> LREG0..3, B -> LREG4..7, each folded to one vector (A in LREG0, B in LREG4).
    load_group<L0, Mode, a>();
    load_group<L4, Mode, b>();
    if constexpr (F == Fold::Max)
    {
        fold<F, L0, L2>();
        fold<F, L4, L6>();
        fold<F, L1, L3>();
        fold<F, L5, L7>();
        fold<F, L0, L1>();
        fold<F, L4, L5>();
    }
    else
    {
        // 1.0's replay [0, 6), A and B interleaved: (L0 + (L1 + (L2 + L3))).
        fold<F, L2, L3>();
        fold<F, L6, L7>();
        fold<F, L1, L2>();
        fold<F, L5, L6>();
        fold<F, L0, L1>();
        fold<F, L4, L5>();
    }

    // merge(A, B) by one column -> LREG0.
    merge_select<mask_odd, L0, L4>();
    rotate<L4, L5>();
    fold<F, L0, L5>();

    // C -> LREG4..7 -> LREG4, D -> LREG1, 2, 3, 7 -> LREG1; the D loads between the C folds, as 1.0 orders them.
    load_group<L4, Mode, c>();
    load<L1, Mode, d>();
    load<L2, Mode, d + odd_columns>();
    fold<F, L6, L7>();
    load<L3, Mode, d + right_face>();
    fold<F, L4, L5>();
    load<L7, Mode, d + right_face + odd_columns>();
    fold<F, L1, L2>();
    fold<F, L3, L7>();
    fold<F, L4, L6>();
    fold<F, L1, L3>();

    // merge(C, D) by one column -> LREG4.
    merge_select<mask_odd, L4, L1>();
    rotate<L1, L2>();
    fold<F, L4, L2>();

    // merge(AB, CD) by two columns -> LREG0.
    merge_select<mask_bit1, L0, L4>();
    rotate<L4, L5>();
    rotate<L5, L5>();
    fold<F, L0, L5>();

    // Fold by four columns. An SFPSHFT2 reading an SFPADD result on the next cycle is not covered by the automatic
    // stall: the sum has a NOP in between (1.0).
    if constexpr (F == Fold::Sum)
    {
        LLK2_VEC_REDUCE_OP(TT_OP_SFPNOP);
    }
    rotate<L0, L1>();
    rotate<L1, L1>();
    rotate<L1, L1>();
    rotate<L1, L1>();
    fold<F, L0, L1>();

    // Column c holds group c % 4: store A, then rotate D, C, B into column 0 and store each.
    store<L0, Mode, a>();
    rotate<L0, L1>();
    store<L1, Mode, d>();
    rotate<L1, L1>();
    store<L1, Mode, c>();
    rotate<L1, L1>();
    store<L1, Mode, b>();
}

} // namespace vec_reduce_detail

template <vec_reduce_detail::Fold F>
struct vec_reduce_function
{
    template <vec_params P>
    static constexpr bool whole_tile()
    {
        return true;
    }

    // The merge masks: LREG13 = lane id << 30 (sign set in odd columns), LREG14 = lane id << 29 (columns with bit 1).
    template <vec_params P>
    static void init()
    {
        using namespace vec_reduce_detail;
        static_assert(P.form == VecForm::Exact && P.region == VecRegion::All, "vec_reduce: Exact, All");
        LLK2_VEC_REDUCE_OP(TT_OP_SFPSHFT(odd_shift, p_sfpu::LTILEID, p_sfpu::LREG0, shft_imm_vc));
        LLK2_VEC_REDUCE_OP(TT_OP_SFPCONFIG(0, mask_odd, 0));
        LLK2_VEC_REDUCE_OP(TT_OP_SFPSHFT(bit1_shift, p_sfpu::LTILEID, p_sfpu::LREG0, shft_imm_vc));
        LLK2_VEC_REDUCE_OP(TT_OP_SFPCONFIG(0, mask_bit1, 0));
    }

#if LLK2_SFPU_THREAD
    // One tile at the Dest row the driver set: face pair 0/1 (Dest rows 0..31), then 2/3 (rows 32..63).
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop)
    {
        using namespace vec_reduce_detail;
        static_assert(Loop::iterations == 32, "vec_reduce walks a whole tile per call");
        constexpr std::uint32_t mode = load_mode(P.dest_fp32);
        face_pair<F, mode, 0>();
        face_pair<F, mode, 2 * right_face>();
    }
#endif
};

template <>
struct vec_function<VecFunction::ReduceMax> : vec_reduce_function<vec_reduce_detail::Fold::Max>
{
};

template <>
struct vec_function<VecFunction::ReduceSum> : vec_reduce_function<vec_reduce_detail::Fold::Sum>
{
};

} // namespace llk::llk_lib
