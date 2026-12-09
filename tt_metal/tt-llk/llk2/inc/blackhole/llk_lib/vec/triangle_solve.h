// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: the triangle solve's body (ext.vec_triangle_solve_op, sfpu.triangle_solve). Ported from
// tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_triangle_solve.h (_triangle_solve_tile_), instruction for instruction:
// the same TTI stream, the same RISC loads of L in the same order, so the result is bit-exact against LLK 1.0.
//
//   L X = RHS with L unit lower-triangular:  X[r] = RHS[r] - sum_{c < r} L[r][c] * X[c]
//
// L stays in L1: the RISC reads each strict-lower entry and splats it across the 32 lanes with SFPLOADI (two 16-bit
// immediates for an FP32 entry, with the sign flipped so that the SFPMAD accumulates), so L is never staged in Dest or
// rounded. RHS is the Dest tile at row `in_row`; X is left in the Dest tile at row `out_row` in standard tile layout.
// The unit diagonal is implicit and never read, nor is the upper triangle. The stream carries no SFPNOPs: SFPLOAD and
// SFPLOADI results are ready the next cycle, and the Blackhole scoreboard stalls the SFPMAD -> SFPMAD / SFPSTORE /
// SFPTRANSP dependences (none is in the errata set that needs an explicit NOP).
//
// Dest addressing (32-bit Dest): a 32x32 tile is 64 Dest rows of 16 datums, faces f0..f3 at rows 0, 16, 32, 48. One
// SFPLOAD / SFPSTORE moves 32 lanes, four rows by eight columns of one face: the even columns at an even address, the
// odd columns of the same rows at address + 2. The four blocks of tile rows 4g..4g+3 sit at base + {0, 2, 16, 18}
// (face 0 / face 1, even / odd columns) with base = (g & 3) * 4 for faces 0/1 and 32 + (g & 3) * 4 for faces 2/3.
// Rows are solved in groups of four held in LREG0..3: every already-solved column contributes a rank-1 update to the
// live group, then the group's own triangle is applied. Solved rows are stashed row-oriented in the out tile, one
// block slot each, and transposed back in place at the end.
//
// The Dest offset is 0 for the whole call (llk_lib/vec_triangle_solve.h): in_row and out_row are absolute Dest rows,
// the address fields of the loads and stores. Every load and store names addr_mod_hold (1.0's ADDR_MOD_7 with its
// zero-advance invariant). Writes LREG0..4 and LREG7.
//
// L_NEGATED (vec_triangle_solve_modifiers::l_negated): the tile holds -L below the diagonal; the sign flip is then
// left out. Float16_b L (1.0's other L_FORMAT) is not ported (resolver/vec_triangle_solve.h refuses it).

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "llk_lib/math_common.h" // addr_mod_hold
#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

inline constexpr std::uint32_t vec_ts_tile_dim        = 32;                                // tile rows and columns
inline constexpr std::uint32_t vec_ts_face_dim        = 16;                                // face rows and columns
inline constexpr std::uint32_t vec_ts_rows_per_group  = 4;                                 // rows solved together, LREG0..3
inline constexpr std::uint32_t vec_ts_groups          = vec_ts_tile_dim / vec_ts_rows_per_group;
inline constexpr std::uint32_t vec_ts_groups_per_face = vec_ts_face_dim / vec_ts_rows_per_group;
inline constexpr std::uint32_t vec_ts_faces_per_row   = vec_ts_tile_dim / vec_ts_face_dim;
inline constexpr std::uint32_t vec_ts_face_rows       = vec_ts_face_dim; // Dest rows per face: 16 datums per row
inline constexpr std::uint32_t vec_ts_face_pair_rows  = 2 * vec_ts_face_rows;
inline constexpr std::uint32_t vec_ts_odd_columns     = 2; // the SFPLOAD address step to a face's odd columns of the same rows
/// The four block slots of a row group: face 0 even columns, face 0 odd columns, face 1 even columns, face 1 odd columns.
inline constexpr std::uint32_t vec_ts_block_off[vec_ts_rows_per_group] = {0, vec_ts_odd_columns, vec_ts_face_rows, vec_ts_face_rows + vec_ts_odd_columns};

static_assert(vec_ts_face_dim % vec_ts_rows_per_group == 0, "a row group's columns must not straddle a face boundary");

inline constexpr std::uint32_t vec_ts_imm16_bits     = 16;                             // width of an SFPLOADI immediate
inline constexpr std::uint32_t vec_ts_imm16_mask     = (1u << vec_ts_imm16_bits) - 1;  // a 16-bit SFPLOADI immediate
inline constexpr std::uint32_t vec_ts_imm16_sign_bit = 1u << (vec_ts_imm16_bits - 1);  // its sign bit

/// Element index of (row, col) in a 32x32 tile in standard tile layout: four row-major 16x16 faces [f0, f1, f2, f3].
constexpr std::uint32_t vec_ts_elem(const std::uint32_t row, const std::uint32_t col)
{
    const std::uint32_t face = (row / vec_ts_face_dim) * vec_ts_faces_per_row + col / vec_ts_face_dim;
    return face * vec_ts_face_dim * vec_ts_face_dim + (row % vec_ts_face_dim) * vec_ts_face_dim + col % vec_ts_face_dim;
}

/// Dest offset (within a tile) of the first block of row group `group` (tile rows 4 group .. 4 group + 3).
constexpr std::uint32_t vec_ts_group_base(const std::uint32_t group)
{
    return (group % vec_ts_groups_per_face) * vec_ts_rows_per_group + (group / vec_ts_groups_per_face) * vec_ts_face_pair_rows;
}

/// SFPLOADI into LREG7 with a compile-time XOR folded into the opcode: the RISC builds the word with one XOR.
template <std::uint32_t Mod0, std::uint32_t Flip = 0>
inline void vec_ts_sfploadi_lreg7(const std::uint32_t imm16)
{
    constexpr std::uint32_t opcode = TT_OP_SFPLOADI(p_sfpu::LREG7, Mod0, 0);
    static_assert(Mod0 <= 0xF, "SFPLOADI mod0 is a 4-bit field");
    static_assert((opcode & vec_ts_imm16_mask) == 0, "the immediate must fill the zero low half of the SFPLOADI word");
    static_assert(Flip <= vec_ts_imm16_mask, "the flip must stay within the 16-bit immediate");
    TT_INSN((opcode ^ Flip) ^ imm16);
}

/// SFPLOADI into LREG7 of the low half of `bits`, the word built with one Zbkb `pack` where the ISA has it.
template <std::uint32_t Mod0>
inline void vec_ts_sfploadi_lreg7_lo(const std::uint32_t bits)
{
    constexpr std::uint32_t opcode = TT_OP_SFPLOADI(p_sfpu::LREG7, Mod0, 0);
    static_assert(Mod0 <= 0xF, "SFPLOADI mod0 is a 4-bit field");
    static_assert((opcode & vec_ts_imm16_mask) == 0, "the immediate must fill the zero low half of the SFPLOADI word");
#if defined(__riscv_xttzbkb) || defined(__riscv_zbkb)
    const std::uint32_t opcode_hi = opcode >> vec_ts_imm16_bits;
    std::uint32_t word;
    __asm__("pack %0, %1, %2" : "=r"(word) : "r"(bits), "r"(opcode_hi));
    TT_INSN(word);
#else
    TT_INSN(opcode ^ (bits & vec_ts_imm16_mask));
#endif
}

/// Splat -L (L when Negated: the entry is already -L) into LREG7 from the raw FP32 bits of one L element.
template <bool Negated>
inline void vec_ts_load_l(const std::uint32_t bits)
{
    constexpr std::uint32_t sign_flip = Negated ? 0 : vec_ts_imm16_sign_bit;
    vec_ts_sfploadi_lreg7<sfpi::SFPLOADI_MOD0_UPPER, sign_flip>(bits >> vec_ts_imm16_bits);
    vec_ts_sfploadi_lreg7_lo<sfpi::SFPLOADI_MOD0_LOWER>(bits);
}

/// Rank-1 update of the live row group (LREG0..3) from one solved column: LREG r -= L[row0 + r][col] * X[col]. The four
/// L entries sit one face row apart in L1; their reads issue in the shadow of the SFPU instructions.
template <bool Negated>
inline void vec_ts_apply_prev_col(volatile tt_l1_ptr std::uint32_t* l_col, const std::uint32_t x_addr)
{
    const std::uint32_t b0 = l_col[0 * vec_ts_face_dim];
    TT_SFPLOAD(p_sfpu::LREG4, sfpi::SFPLOAD_MOD0_FMT_SRCB, addr_mod_hold, x_addr);
    const std::uint32_t b1 = l_col[1 * vec_ts_face_dim];
    vec_ts_load_l<Negated>(b0);
    const std::uint32_t b2 = l_col[2 * vec_ts_face_dim];
    TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPMAD_MOD1_OFFSET_NONE);
    vec_ts_load_l<Negated>(b1);
    const std::uint32_t b3 = l_col[3 * vec_ts_face_dim];
    TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG4, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPMAD_MOD1_OFFSET_NONE);
    vec_ts_load_l<Negated>(b2);
    TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG4, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPMAD_MOD1_OFFSET_NONE);
    vec_ts_load_l<Negated>(b3);
    TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG4, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

/// Rank-1 updates of the live row group from `groups` solved groups of columns, in column order. l_blk: &L[row0][col0]
/// of the first group; x_base: Dest row of the first group's stash blocks, four rows apart per group.
template <bool Negated>
inline void vec_ts_apply_prev_groups(volatile tt_l1_ptr std::uint32_t* l_blk, std::uint32_t x_base, const std::uint32_t groups)
{
    for (std::uint32_t src = 0; src < groups; src++)
    {
#pragma GCC unroll 4
        for (std::uint32_t k = 0; k < vec_ts_rows_per_group; k++)
        {
            vec_ts_apply_prev_col<Negated>(l_blk + k, x_base + vec_ts_block_off[k]);
        }
        l_blk += vec_ts_rows_per_group;
        x_base += vec_ts_rows_per_group;
    }
}

/// SFPLOAD the four blocks of a row group (first block at Dest row base) into LREG0..3.
inline void vec_ts_load_blocks(const std::uint32_t base)
{
    TT_SFPLOAD(p_sfpu::LREG0, sfpi::SFPLOAD_MOD0_FMT_SRCB, addr_mod_hold, base + vec_ts_block_off[0]);
    TT_SFPLOAD(p_sfpu::LREG1, sfpi::SFPLOAD_MOD0_FMT_SRCB, addr_mod_hold, base + vec_ts_block_off[1]);
    TT_SFPLOAD(p_sfpu::LREG2, sfpi::SFPLOAD_MOD0_FMT_SRCB, addr_mod_hold, base + vec_ts_block_off[2]);
    TT_SFPLOAD(p_sfpu::LREG3, sfpi::SFPLOAD_MOD0_FMT_SRCB, addr_mod_hold, base + vec_ts_block_off[3]);
}

/// The four rows of a row group into LREG0..3, row-oriented. SFPTRANSP transposes LREG0..3 and LREG4..7 together; the
/// transpose before the loads makes the two permutations of LREG4..7 cancel.
inline void vec_ts_load_group(const std::uint32_t base)
{
    TTI_SFPTRANSP(0, 0, 0, 0); // all arguments are unused
    vec_ts_load_blocks(base);
    TTI_SFPTRANSP(0, 0, 0, 0);
}

/// A row group from its row-oriented stash back to standard tile layout, in place.
inline void vec_ts_restore_group_layout(const std::uint32_t base)
{
    vec_ts_load_blocks(base);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TT_SFPSTORE(p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_SRCB, addr_mod_hold, base + vec_ts_block_off[0]);
    TT_SFPSTORE(p_sfpu::LREG1, sfpi::SFPSTORE_MOD0_FMT_SRCB, addr_mod_hold, base + vec_ts_block_off[1]);
    TT_SFPSTORE(p_sfpu::LREG2, sfpi::SFPSTORE_MOD0_FMT_SRCB, addr_mod_hold, base + vec_ts_block_off[2]);
    TT_SFPSTORE(p_sfpu::LREG3, sfpi::SFPSTORE_MOD0_FMT_SRCB, addr_mod_hold, base + vec_ts_block_off[3]);
}

/// The triangle solve's init: nothing of its own. vec_triangle_solve_configure programs what it needs (lane control,
/// addr_mod_hold, counters), as 1.0's _llk_math_eltwise_binary_sfpu_init_<SfpuType::triangle_solve> does.
inline void vec_triangle_solve_init()
{
}

/// Solves L X = RHS for one 32x32 tile: L an FP32 tile in L1 at byte address l_address (resident for the whole call),
/// RHS the Dest tile at absolute row in_row, X to the Dest tile at absolute row out_row (out_row != in_row).
template <bool Negated>
inline void vec_triangle_solve_tile(const std::uint32_t in_row, const std::uint32_t out_row, const std::uint32_t l_address)
{
    volatile tt_l1_ptr std::uint32_t* const tile = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(l_address);
    const std::uint32_t in_base                  = in_row;
    const std::uint32_t out_base                 = out_row;

    // Running bases per row group (Dest block in the in / out tile, &L[row0][0], &L[row0][row0]): a fixed step within a
    // face row, a fixed jump at the face-row boundary.
    constexpr std::uint32_t face_groups = vec_ts_groups_per_face;
    constexpr std::uint32_t group_rows  = vec_ts_rows_per_group;
    constexpr std::uint32_t face_dim    = vec_ts_face_dim;
    static_assert(vec_ts_groups == 2 * face_groups, "the group walk crosses exactly one face-row boundary");
    constexpr std::uint32_t base_step = vec_ts_group_base(1) - vec_ts_group_base(0);
    constexpr std::uint32_t base_jump = vec_ts_group_base(face_groups) - vec_ts_group_base(face_groups - 1);
    constexpr std::uint32_t row0_step = vec_ts_elem(group_rows, 0) - vec_ts_elem(0, 0);
    constexpr std::uint32_t row0_jump = vec_ts_elem(face_dim, 0) - vec_ts_elem(face_dim - group_rows, 0);
    constexpr std::uint32_t diag_step = vec_ts_elem(group_rows, group_rows) - vec_ts_elem(0, 0);
    constexpr std::uint32_t diag_jump = vec_ts_elem(face_dim, face_dim) - vec_ts_elem(face_dim - group_rows, face_dim - group_rows);
    constexpr std::uint32_t face1_col = vec_ts_elem(0, face_dim) - vec_ts_elem(0, 0); // &L[row][16] - &L[row][0]

    std::uint32_t g_in                               = in_base;
    std::uint32_t g_out                              = out_base;
    volatile tt_l1_ptr std::uint32_t* l_row0         = tile; // &L[row0][0]
    volatile tt_l1_ptr std::uint32_t* l_diag         = tile; // &L[row0][row0]
    for (std::uint32_t group = 0; group < vec_ts_groups; group++)
    {
        vec_ts_load_group(g_in);

        // Previous groups' columns: those in the first face start at &L[row0][0], those in the second at &L[row0][16].
        const std::uint32_t face0_groups = group < face_groups ? group : face_groups;
        vec_ts_apply_prev_groups<Negated>(l_row0, out_base, face0_groups);
        vec_ts_apply_prev_groups<Negated>(l_row0 + face1_col, out_base + vec_ts_group_base(face_groups), group - face0_groups);

        // The group's own triangle: row r uses X[row0 + k], k < r, live in LREG k; L[row0 + r][row0 + k] is l_diag[16 r + k].
        TT_SFPSTORE(p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_SRCB, addr_mod_hold, g_out + vec_ts_block_off[0]);
        {
            vec_ts_load_l<Negated>(l_diag[1 * face_dim + 0]);
            TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPMAD_MOD1_OFFSET_NONE);
            TT_SFPSTORE(p_sfpu::LREG1, sfpi::SFPSTORE_MOD0_FMT_SRCB, addr_mod_hold, g_out + vec_ts_block_off[1]);
        }
        {
            const std::uint32_t b0 = l_diag[2 * face_dim + 0];
            vec_ts_load_l<Negated>(b0);
            const std::uint32_t b1 = l_diag[2 * face_dim + 1];
            TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPMAD_MOD1_OFFSET_NONE);
            vec_ts_load_l<Negated>(b1);
            TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPMAD_MOD1_OFFSET_NONE);
            TT_SFPSTORE(p_sfpu::LREG2, sfpi::SFPSTORE_MOD0_FMT_SRCB, addr_mod_hold, g_out + vec_ts_block_off[2]);
        }
        {
            const std::uint32_t b0 = l_diag[3 * face_dim + 0];
            vec_ts_load_l<Negated>(b0);
            const std::uint32_t b1 = l_diag[3 * face_dim + 1];
            TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPMAD_MOD1_OFFSET_NONE);
            vec_ts_load_l<Negated>(b1);
            const std::uint32_t b2 = l_diag[3 * face_dim + 2];
            TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPMAD_MOD1_OFFSET_NONE);
            vec_ts_load_l<Negated>(b2);
            TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPMAD_MOD1_OFFSET_NONE);
            TT_SFPSTORE(p_sfpu::LREG3, sfpi::SFPSTORE_MOD0_FMT_SRCB, addr_mod_hold, g_out + vec_ts_block_off[3]);
        }

        const bool face_row_jump = (group + 1 == face_groups);
        g_in += face_row_jump ? base_jump : base_step;
        g_out += face_row_jump ? base_jump : base_step;
        l_row0 += face_row_jump ? row0_jump : row0_step;
        l_diag += face_row_jump ? diag_jump : diag_step;
    }

    std::uint32_t r_out = out_base;
    for (std::uint32_t group = 0; group < vec_ts_groups; group++)
    {
        vec_ts_restore_group_layout(r_out);
        r_out += (group + 1 == face_groups) ? base_jump : base_step;
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD
