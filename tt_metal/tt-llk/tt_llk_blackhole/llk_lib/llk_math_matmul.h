// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cstdint>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "llk_matmul_forms.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

#ifndef HF
#define HF 0
#endif

using namespace ckernel;

// The ct_dim / rt_dim the row MOP was built for by _llk_math_matmul_init_, which every _llk_math_matmul_ must pass.
// Only written through LLK_ASSERT_BLOCK and read inside LLK_ASSERT (see llk_assert_fp32_dest_acc_en).
#ifdef ENABLE_LLK_ASSERT
inline std::uint32_t llk_assert_matmul_row_mop_ct_dim = 0;
inline std::uint32_t llk_assert_matmul_row_mop_rt_dim = 0;
#else
extern std::uint32_t llk_assert_matmul_row_mop_ct_dim;
extern std::uint32_t llk_assert_matmul_row_mop_rt_dim;
#endif

/**
 * @brief Program ADDR_MOD_6 with the row MOP's step to the next tile of the reuse row.
 *
 * Resets src and fidelity and steps dest cr (and the counter with it) to the base row of the next tile: the next
 * column when SrcB is reused along a row, the next row when SrcA is reused down a column.
 *
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @note Called by @ref _llk_math_matmul_ at entry of a row-MOP call, which restores the ADDR_MOD_6 invariant
 *       (dest += 2) before returning.
 */
inline void matmul_row_mop_set_next_tile_addrmod(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    const bool reuse_a                   = ct_dim >= rt_dim;
    const std::uint32_t dest_tile_stride = (reuse_a ? 1 : ct_dim) << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
    LLK_ASSERT(dest_tile_stride <= DEST_INCR_MASK, "matmul row MOP: the DEST step to the next tile does not fit the dest increment");
    const addr_mod_t next_tile {
        .srca     = {.incr = 0, .clr = 1, .cr = 1},
        .srcb     = {.incr = 0, .clr = 1, .cr = 1},
        .dest     = {.incr = static_cast<std::int16_t>(dest_tile_stride), .clr = 0, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    };
    // next_tile.set(ADDR_MOD_6), but the dest word via TT_SETC16: its DEST step depends on run-time ct_dim / rt_dim.
    TTI_SETC16(addr_mod_t::addr_mod_src_reg_addr[ADDR_MOD_6], next_tile.srca.val() | (next_tile.srcb.val() << 8));
    TT_SETC16(addr_mod_t::addr_mod_dest_reg_addr[ADDR_MOD_6], next_tile.dest.val() | (next_tile.fidelity.val() << 13));
    TTI_SETC16(addr_mod_t::addr_mod_bias_reg_addr[ADDR_MOD_6], next_tile.bias.val());
}
// Reuse direction (ct_dim >= rt_dim) the math MOP was programmed for; written and read only under LLK asserts.
inline bool math_matmul_init_reuse_a = true;

/**
 * @brief Program the matmul address-mod slots for the given tile shapes, transpose, and fidelity.
 *
 * Sets up the SrcA/SrcB/dest increments and the fidelity-phase reset mod (ADDR_MOD_5). ADDR_MOD_6, which the
 * throttled MOP and the row forms' clear-all row ends use, is programmed by @ref _llk_math_matmul_ for the duration
 * of each call. The increment pattern branches on the in0/in1 face geometry (16x32, 32x16, full 32x32) and transpose.
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level; does not change the slots programmed here.
 * @param transpose: True to transpose in1 faces during the multiply.
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL, bool row_form = false, int in1_order = 0, bool skip_mod5 = false, bool bias_write = false>
inline void matmul_configure_addrmod(
    const bool transpose,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    constexpr std::uint32_t fidelity_increment = is_high_fidelity(math_fidelity) ? 1 : 0;
    // 16x16 inputs not supported - no dedicated math path; falls to 32x32 default which is incorrect for < 4 faces
    LLK_ASSERT(
        !((in0_tile_r_dim == FACE_R_DIM) && (in0_tile_c_dim == FACE_C_DIM) && (in1_tile_r_dim == FACE_R_DIM) && (in1_tile_c_dim == FACE_C_DIM)),
        "16x16 by 16x16 matmul is not supported");

    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);

    // MVMUL does D = B*A

    // Inner Loop --> 32/8 = 4 times for the full 32x16 face
    // DEST -- 8 rows are calculated each time
    // SRCB -- 8 rows are needed
    // SRCA -- full 16x16 gets used -- hardware will pair cols of A with rows of B
    // D[8,16] = B[8,16] * A[16,16]
    addr_mod_t {
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 8, .clr = 0, .cr = 0},
        .dest = {.incr = 8, .clr = 0, .cr = 0},
    }
        .set_with_bias<bias_write>(ADDR_MOD_0);

    if constexpr (skip_mod5)
    {
        // the row MOP writes its own ADDR_MOD_5 and runs on ADDR_MOD_3 and 6, its replay on 0, 1, 2 and 4
    }
    else if constexpr (!row_form)
    {
        // reset all, increment fidelity if we have more fidelity phases
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 1},
            .srcb     = {.incr = 0, .clr = 1, .cr = 1},
            .dest     = {.incr = 0, .clr = 1, .cr = 1},
            .fidelity = {.incr = fidelity_increment, .clr = 0},
        }
            .set_with_bias<bias_write>(ADDR_MOD_5);
    }
    else if constexpr (is_high_fidelity(math_fidelity))
    {
        // the row form's phase end returns to the tile base, which the tile end keeps in the DEST carriage return register
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 1},
            .srcb     = {.incr = 0, .clr = 1, .cr = 1},
            .dest     = {.incr = 0, .clr = 0, .cr = 1},
            .fidelity = {.incr = 1, .clr = 0},
        }
            .set_with_bias<bias_write>(ADDR_MOD_5);
    }

    if ((is_in0_16x32 && (!is_in1_32x16)) || is_in0_32x16)
    {
        if (transpose)
        {
            addr_mod_t {
                .srca = {.incr = 32, .clr = 0, .cr = 0},
                .srcb = {.incr = 0, .clr = 0, .cr = 1}, // cr=16 before
                .dest = {.incr = 8, .clr = 0, .cr = 0},
            }
                .set_with_bias<bias_write>(ADDR_MOD_1);
        }
        else
        {
            addr_mod_t {
                .srca = {.incr = 16, .clr = 0, .cr = 0},
                .srcb = {.incr = 0, .clr = 0, .cr = 1}, // cr=16 before
                .dest = {.incr = 8, .clr = 0, .cr = 0},
            }
                .set_with_bias<bias_write>(ADDR_MOD_1);
        }
    }
    else
    {
        if (is_in1_32x16)
        {
            addr_mod_t {
                .srca = {.incr = 16, .clr = 0, .cr = 0},
                .srcb = {.incr = 8, .clr = 0, .cr = 0},
                .dest = {.incr = 0, .clr = 0, .cr = 1},
            }
                .set_with_bias<bias_write>(ADDR_MOD_1);
        }
        else
        {
            if (transpose)
            {
                addr_mod_t {
                    .srca = {.incr = 32, .clr = 0, .cr = 0},
                    .srcb = {.incr = 0, .clr = 0, .cr = 1},
                    .dest = {.incr = 8, .clr = 0, .cr = 0},
                }
                    .set_with_bias<bias_write>(ADDR_MOD_1);
            }
            else
            {
                addr_mod_t {
                    //.srca = {.incr = srca_increment, .clr = 0, .cr = 0},
                    .srca = {.incr = 16, .clr = 0, .cr = 0},
                    .srcb = {.incr = 0, .clr = 0, .cr = 1},
                    .dest = {.incr = 8, .clr = 0, .cr = 0},
                }
                    .set_with_bias<bias_write>(ADDR_MOD_1);
            }
        }
    }

    if (is_in1_32x16)
    {
        addr_mod_t {
            .srca = {.incr = 16, .clr = 0, .cr = 0}, .srcb = {.incr = 8, .clr = 0, .cr = 0}, .dest = {.incr = 0, .clr = 0, .cr = 1}, // cr=16
        }
            .set_with_bias<bias_write>(ADDR_MOD_2);
    }
    else if (is_in0_16x32 || is_in0_32x16)
    {
        if (partial_face)
        {
            if (transpose)
            {
                addr_mod_t {
                    .srca = {.incr = 32, .clr = 0, .cr = 0},
                    .srcb = {.incr = 0, .clr = 0, .cr = 0},
                    .dest = {.incr = 16, .clr = 0, .cr = 0},
                }
                    .set_with_bias<bias_write>(ADDR_MOD_2);
            }
            else
            {
                addr_mod_t {
                    .srca = {.incr = 16, .clr = 0, .cr = 0},
                    .srcb = {.incr = 0, .clr = 0, .cr = 0},
                    .dest = {.incr = 16, .clr = 0, .cr = 0},
                }
                    .set_with_bias<bias_write>(ADDR_MOD_2);
            }
        }
        else
        {
            if (transpose)
            {
                addr_mod_t {
                    .srca = {.incr = 32, .clr = 0, .cr = 0},
                    .srcb = {.incr = 0, .clr = 0, .cr = 1},
                    .dest = {.incr = 8, .clr = 0, .cr = 0},
                }
                    .set_with_bias<bias_write>(ADDR_MOD_2);
            }
            else
            {
                addr_mod_t {
                    .srca = {.incr = 16, .clr = 0, .cr = 0},
                    .srcb = {.incr = 0, .clr = 0, .cr = 1},
                    .dest = {.incr = 8, .clr = 0, .cr = 0},
                }
                    .set_with_bias<bias_write>(ADDR_MOD_2);
            }
        }
    }
    else
    {
        addr_mod_t {
            .srca = {.incr = 0, .clr = 0, .cr = 1},
            .srcb = {.incr = 32, .clr = 0, .cr = 1},
            .dest = {.incr = 8, .clr = 0, .cr = 0},
        }
            .set_with_bias<bias_write>(ADDR_MOD_2);
    }

    if (is_in0_16x32)
    {
        if (partial_face)
        {
            if (transpose)
            {
                addr_mod_t {
                    .srca = {.incr = 16, .clr = 0, .cr = 1}, // srca=16
                    .srcb = {.incr = 16, .clr = 0, .cr = 0},
                    .dest = {.incr = 0, .clr = 1, .cr = 0},
                }
                    .set_with_bias<bias_write>(ADDR_MOD_4);
            }
            else
            {
                // the row form keeps the tile base in the carriage return register, so the body returns to it instead of to 0
                addr_mod_t {
                    .srca = {.incr = 16, .clr = 0, .cr = 0},
                    .srcb = {.incr = 16, .clr = 0, .cr = 0},
                    .dest = {.incr = 0, .clr = row_form ? 0 : 1, .cr = row_form ? 1 : 0},
                }
                    .set_with_bias<bias_write>(ADDR_MOD_4);
            }
        }
        else
        {
            if (transpose)
            {
                addr_mod_t {
                    .srca = {.incr = 16, .clr = 0, .cr = 1}, // srca=16
                    .srcb = {.incr = 16, .clr = 0, .cr = 1},
                    .dest = {.incr = 0, .clr = 0, .cr = 1},
                }
                    .set_with_bias<bias_write>(ADDR_MOD_4);
            }
            else
            {
                addr_mod_t {
                    .srca = {.incr = 16, .clr = 0, .cr = 0},
                    .srcb = {.incr = 16, .clr = 0, .cr = 1},
                    .dest = {.incr = 0, .clr = 0, .cr = 1},
                }
                    .set_with_bias<bias_write>(ADDR_MOD_4);
            }
        }
    }
    else if (is_in0_32x16)
    {
        addr_mod_t {
            .srca = {.incr = 0, .clr = 0, .cr = 1},
            .srcb = {.incr = 16, .clr = 0, .cr = 1},
            .dest = {.incr = 8, .clr = 0, .cr = 0},
        }
            .set_with_bias<bias_write>(ADDR_MOD_4);
    }
    else if (is_in1_32x16)
    {
        addr_mod_t {
            .srca = {.incr = 0, .clr = 0, .cr = 1},
            .srcb = {.incr = 8, .clr = 0, .cr = 0},
            .dest = {.incr = 16, .clr = 0, .cr = 1},
        }
            .set_with_bias<bias_write>(ADDR_MOD_4);
    }
    else
    {
        if (transpose)
        {
            addr_mod_t {
                .srca = {.incr = 16, .clr = 0, .cr = 1},
                .srcb = {.incr = 48, .clr = 0, .cr = 1}, // cr=32 before, cr+48=16 after wrapping
                .dest = {.incr = 0, .clr = 0, .cr = 1},
            }
                .set_with_bias<bias_write>(ADDR_MOD_4);
        }
        else
        {
            addr_mod_t {
                .srca = {.incr = 32, .clr = 0, .cr = 1},
                //.srca = {.incr = srca_set, .clr = 0, .cr = 1},
                .srcb = {.incr = 48, .clr = 0, .cr = 1}, // cr=32 before, cr+48=16 after wrapping
                .dest = {.incr = 0, .clr = 0, .cr = 1},
            }
                .set_with_bias<bias_write>(ADDR_MOD_4);
        }
    }
}

// The address mod that clears every counter, fidelity included (srca, srcb and dest cleared, the phase reset), written to ADDR_MOD_<index>:
// ADDR_MOD_6 for the throttled HiFi MOP's tile end and the row forms' clear-all row end (the matmul call writes it and restores the SFPU invariant,
// dest += 2, before returning), ADDR_MOD_3 for the last MVMUL of the end fold.
inline void matmul_set_clear_all_addrmod(const std::uint8_t index = ADDR_MOD_6)
{
    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 1},
        .srcb     = {.incr = 0, .clr = 1, .cr = 1},
        .dest     = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 0, .clr = 1},
    }
        .set_no_bias(index);
}

/**
 * @brief Build the matmul MOP: records the per-tile MVMUL sequence into the replay buffer and wraps it in a ckernel_template.
 *
 * The recorded MVMUL order depends on the in0/in1 face geometry; the inner loop count is the number of fidelity
 * phases. For high fidelity the end op clears the reused source register (SrcA or SrcB).
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 */
template <MathFidelity math_fidelity, int in1_order = 0, bool load_only = false, bool end_fold = false, std::uint32_t reuse_dir = 0>
inline void matmul_configure_mop(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    // in0 - loaded to SrcB
    // in1 - loaded to SrcA
    // Unpacker will always load faces in f0,f1,f2,f3 order
    // if in1 is transposed then faces 1&2 need to be swapped during read
    // by changing address increment amount via addr_mods
    // Col major layout in dest only impacts destination address increment
    // if col major layout faces are ordered as f0,f2,f1,f3
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    // main's ROW_MOP is fixed false here and its arms below are compiled out: the row MOP of this stack is built by matmul_configure_row_mop and
    // matmul_configure_mop_rows_tiny (load_only), which direct callers of the LLK reach through the row_mop and tile_mop template arguments of the init
    constexpr bool ROW_MOP = false;

    const bool reuse_a        = matmul_reuse_a<reuse_dir>(ct_dim, rt_dim);
    const std::uint32_t t_dim = reuse_a ? rt_dim : ct_dim;

    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);

    // The row MOP issues the tile's last MVMUL itself (loop_op1 or a last-loop instruction), so it is not replayed
    const std::uint32_t replay_buf_len =
        ((is_in0_16x32 && is_in1_32x16) ? 4 : ((is_in0_16x32 || is_in1_32x16 || is_in0_32x16 || is_in1_16x32) ? (partial_face ? 4 : 8) : 16)) -
        (ROW_MOP ? 1 : 0);

    load_replay_buf(
        ckernel::math::replay_buf_offset,
        replay_buf_len,
        // Lambda function to load reply buffer
        [high_fidelity, reuse_a, partial_face, is_in1_32x16, is_in0_16x32, is_in0_32x16, is_in1_16x32, t_dim]
        {
            if (is_in1_32x16)
            {
                if (is_in0_16x32)
                {
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B0A0 // srca=srca, srcb+=8,  dest+=8
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0); // B0A0 // srca+=16,  srcb+=8,  dest=0
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B1A1 // srca=srca, srcb+=8,  dest=+8, bias=1
                }
                else
                {
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B0A0 // srca=srca, srcb+=8,  dest+=8
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0); // B0A0 // srca+=16,  srcb+=8,  dest=0
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B1A1 // srca=srca, srcb+=8,  dest=+8
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0); // B1A1 // srca=0,    srcb+=8,  dest=16 (addr_mod_4), bias=0

                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B2A0 // srca=srca, srcb+=8,  dest+=8
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0); // B2A0 // srca+=16,  srcb+=8,  dest=16
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B3A1 // srca=srca, srcb+=8,  dest+=8
                }
            }
            else if (is_in0_16x32 || is_in0_32x16)
            {
                if (partial_face)
                {
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0); // B0A0 // srca+=16,  srcb=0,   dest=+16
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0); // B0A1 // srca+=16,  srcb+=16,  dest=0 (addr_mod_4), bias=0
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0); // B1A2 // srca+=16,  srcb=0,  dest=+16
                }
                else
                {
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B0A0 // srca=srca, srcb+=8,  dest+=8
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0); // B0A0 // srca+=16,  srcb=0,   dest+=8
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B0A1 // srca=srca, srcb+=8,  dest+=8
                    TTI_MVMUL(
                        p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0); // B0A1 // srca+=16/=0,  srcb=16,  dest=0/+=8 (addr_mod_4), bias=0 // srca=0 dest+=8 if in0_32x16

                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B1A2 // srca=srca, srcb+=8,  dest+=8
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0); // B1A2 // srca+=16,  srcb=16,  dest+=8/24 // dest+=24 if transposed
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B1A3 // srca=srca, srcb+=8,  dest+=8
                }
            }
            else
            {
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B0A0 // srca=srca, srcb+=8,  dest+=8
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0); // B0A0 // srca+=16/32, srcb=0, dest+=8  // srca+=32 if transposed
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B0A1 // srca=srca, srcb+=8,  dest+=8  // A1 -> A2 if transposed
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0); // B0A1 // srca=0,    srcb=32,  dest+=8  // A1 -> A2 if transposed

                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B2A0 // srca=srca, srcb+=8,  dest+=8
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0); // B2A0 // srca+=16/32, srcb=0, dest+=8 // srca+=32 if transposed
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B2A1 // srca=srca, srcb+=8,  dest+=8 // A1 -> A2 if transposed
                if (!is_in1_16x32)
                {
                    // TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B2A1 // srca=32/16,srcb=16,  dest=0 (addr_mod_4) // A1 -> A2 && srca=16 if transposed
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0); // B2A1 // srca=32/16,srcb=16,  dest=0 (addr_mod_4) // A1 -> A2 && srca=16 if transposed

                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B1A2 // srca=srca, srcb+=8,  dest+=8 // A2 -> A1 if transposed
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0); // B1A2 // srca+=16,  srcb=16,  dest+=8 // A2 -> A1 if transposed
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B1A3 // srca=srca, srcb+=8,  dest+=8
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0); // B1A3 // srca=32,   srcb=48,  dest+=8

                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B3A2 // srca=srca, srcb+=8,  dest+=8 // A2 -> A1 if transposed
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0); // B3A2 // srca+=16,  srcb=0,   dest+=8 // A2 -> A1 if transposed
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0); // B3A3 // srca=srca, srcb+=8,  dest+=8
                }
            }

            // With ROW_MOP the tile's last MVMUL (B3A3) is loop_op1 / a last-loop op of the MOP, not replayed
            if constexpr (!ROW_MOP)
            {
                if constexpr (high_fidelity)
                {
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0); // B3A3 or B3A2 // reset srca/srcb/dest, increment phase (addr_mod_5)
                }
                else if (reuse_a)
                {
                    TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_5, 0); // B3A3 or B3A2 // reset srca/srcb/dest, increment phase (addr_mod_5), clear src A
                }
                else
                {
                    TTI_MVMUL(p_setrwc::CLR_B, 0, ADDR_MOD_5, 0); // B3A3 or B2A1 // reset srca/srcb/dest, increment phase (addr_mod_5), clear src A
                }
            }
        });

    // TODO: can we commonize this?
    constexpr std::uint32_t inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1;

    if constexpr (load_only)
    {
        return;
    }

    ckernel_template tmp(1 /* outer loop */, inner_loops, TT_OP_REPLAY(ckernel::math::replay_buf_offset, replay_buf_len, 0, 0));

    if constexpr (high_fidelity)
    {
        if (reuse_a)
        {
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F));
        }
        else
        {
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F));
        }
    }
    tmp.program();
}

// The ADDR_MOD_6 invariant of hw_configure (dest += 2); no Blackhole writer sets a bias on ADDR_MOD_6, so its bias word stays 0.
inline void matmul_restore_addrmod_6()
{
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set_no_bias(ADDR_MOD_6);
}

// DEST rows of a 32x32 tile; the shift of the fidelity field in the DEST word of an address mod; the packing of a block's dims (ct_dim in the
// high half, rt_dim in the low half) that matmul_row_mop_dims keeps
inline constexpr std::uint32_t matmul_dest_tile_rows              = 64;
inline constexpr std::uint32_t matmul_addrmod_dest_fidelity_shift = 13;
inline constexpr std::uint32_t matmul_dims_ct_shift               = 16;
inline constexpr std::uint32_t matmul_dims_rt_mask                = 0xFFFF;

// Block the row MOP was programmed for (ct_dim << 16 | rt_dim); zero when the row_mop init fell back to the tile MOP.
inline std::uint32_t matmul_row_mop_dims = 0;

// ttsim pushes a whole MOP expansion into its 512-entry instruction FIFO at once, which a row MOP of 8 HiFi4 tiles
// (512 MVMULs) overflows, so there matmul keeps the tile MOP.
#if defined(TT_METAL_TTSIM)
inline constexpr bool matmul_row_mop_supported = false;
#else
inline constexpr bool matmul_row_mop_supported = true;
#endif

constexpr std::uint32_t matmul_block_dims(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    return (ct_dim << matmul_dims_ct_shift) | rt_dim;
}

// DEST rows from one tile of a reuse row to the next: the next tile along ct, or ct_dim tiles on along rt.
constexpr std::uint32_t matmul_row_dest_stride(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    return ((ct_dim >= rt_dim) ? 1 : ct_dim) * matmul_dest_tile_rows;
}

// Program the DEST word of ADDR_MOD_3: the end of a row tile moves DEST on through the carriage return register.
inline void matmul_set_row_tile_end_dest(const std::uint32_t dest_tile_stride)
{
    constexpr addr_mod_t::addr_mod_dest_t dest {.incr = 0, .clr = 0, .cr = 1};
    constexpr addr_mod_t::addr_mod_fidelity_t fidelity {.incr = 0, .clr = 1};
    // the reuse-a rows step one tile (64 DEST rows): an immediate write is 8 cycles of TRISC time cheaper per init than composing the word
    if (dest_tile_stride == matmul_dest_tile_rows)
    {
        TTI_SETC16(
            ADDR_MOD_DST_SEC3_DestIncr_ADDR32, (matmul_dest_tile_rows & DEST_INCR_MASK) | dest.val() | (fidelity.val() << matmul_addrmod_dest_fidelity_shift));
    }
    else
    {
        TT_SETC16(ADDR_MOD_DST_SEC3_DestIncr_ADDR32, (dest_tile_stride & DEST_INCR_MASK) | dest.val() | (fidelity.val() << matmul_addrmod_dest_fidelity_shift));
    }
}

// Record MVMUL 1 to 15 of a full 32x32 tile; the MOP issues the 16th, which ends the phase, the tile or the row. tile_shape adds the
// tile end the row MOP never replays: on main's record shape the SFPI replay optimization leaves the kernel's SFPU loops as main's.
template <bool tile_shape = false>
inline void matmul_load_row_replay([[maybe_unused]] const bool reuse_a = true)
{
    load_replay_buf(
        ckernel::math::replay_buf_offset,
        tile_shape ? 16 : 15,
        [reuse_a]
        {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);

            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);

            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);

            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            if constexpr (tile_shape)
            {
                if (reuse_a)
                {
                    TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_5, 0);
                }
                else
                {
                    TTI_MVMUL(p_setrwc::CLR_B, 0, ADDR_MOD_5, 0);
                }
            }
        });
}

// The row builders (matmul_configure_row_mop, matmul_configure_mop_rows, matmul_configure_mop_rows_tiny and the two _switch copies) repeat the
// tile end source word and the MOP setup: a change to one of them (the row end fold of the reuse_b rows, for example) is made in every copy.
// Build the matmul MOP for a whole reuse row of full 32x32 tiles, the opt-in form of @ref matmul_configure_mop.
template <MathFidelity math_fidelity, int in1_order = 0>
inline void matmul_configure_row_mop(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    const bool full_tiles = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM) && (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);
    if (!full_tiles)
    {
        matmul_row_mop_dims = 0;
        // the tile MOP runs on ADDR_MOD_5, which the row MOP init did not write
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 1},
            .srcb     = {.incr = 0, .clr = 1, .cr = 1},
            .dest     = {.incr = 0, .clr = 1, .cr = 1},
            .fidelity = {.incr = is_high_fidelity(math_fidelity) ? 1u : 0u, .clr = 0},
        }
            .set_no_bias(ADDR_MOD_5);
        matmul_configure_mop<math_fidelity, in1_order>(ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
        return;
    }

    constexpr bool high_fidelity               = is_high_fidelity(math_fidelity);
    constexpr std::uint32_t fidelity_increment = high_fidelity ? 1 : 0;
    const bool reuse_a                         = ct_dim >= rt_dim;

    addr_mod_t {
        .srca     = {.incr = 0, .clr = 1, .cr = 1},
        .srcb     = {.incr = 0, .clr = 1, .cr = 1},
        .dest     = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = fidelity_increment, .clr = 0},
    }
        .set_no_bias(ADDR_MOD_5);
    {
        // the source and bias words of ADDR_MOD_3 are constants; its DEST word carries the run-time stride
        constexpr addr_mod_t tile_end {
            .srca = {.incr = 0, .clr = 1, .cr = 1},
            .srcb = {.incr = 0, .clr = 1, .cr = 1},
        };
        TTI_SETC16(ADDR_MOD_AB_SEC3_SrcAIncr_ADDR32, tile_end.src_val());
    }
    matmul_set_row_tile_end_dest(matmul_row_dest_stride(ct_dim, rt_dim));

    matmul_load_row_replay();

    constexpr std::uint32_t inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1;
    ckernel_template tmp(
        reuse_a ? ct_dim : rt_dim /* outer loop: tiles of the row */,
        inner_loops,
        TT_OP_REPLAY(ckernel::math::replay_buf_offset, 15, 0, 0),
        TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    tmp.set_last_inner_loop_instr(TT_OP_MVMUL(reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B, 0, ADDR_MOD_3, 0));
    tmp.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_6, 0));
    tmp.program();
    matmul_row_mop_dims = matmul_block_dims(ct_dim, rt_dim);
}

// Run a matmul block on the row MOP of @ref matmul_configure_row_mop: one DEST offset and one MOP per reuse row. The block may differ from
// the init's in its dims but not in its reuse direction: the source the row end clears is fixed by the MOP at init, so the call takes the
// direction the init recorded (matmul_init_reuse_a), not its own ct_dim >= rt_dim. A call whose dims point the other way (an LLK_ASSERT in
// _llk_math_matmul_ in assert builds) is clamped to the init's direction in every build.
inline void matmul_run_row_mop(const std::uint32_t dst_index, const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    const std::uint32_t programmed_dims = matmul_row_mop_dims;
    const bool reuse_a                  = matmul_init_reuse_a;
    if (matmul_block_dims(ct_dim, rt_dim) != programmed_dims)
    {
        const std::uint32_t programmed_ct = programmed_dims >> matmul_dims_ct_shift;
        const std::uint32_t programmed_rt = programmed_dims & matmul_dims_rt_mask;
        const std::uint32_t dest_stride   = matmul_row_dest_stride(ct_dim, rt_dim);
        if (dest_stride != matmul_row_dest_stride(programmed_ct, programmed_rt))
        {
            matmul_set_row_tile_end_dest(dest_stride);
        }
        const std::uint32_t row_tiles = reuse_a ? ct_dim : rt_dim;
        if (row_tiles != (reuse_a ? programmed_ct : programmed_rt))
        {
            // the MOP expander reads its outer loop count while it expands
            mop_sync();
            reinterpret_cast<volatile std::uint32_t *>(TENSIX_MOP_CFG_BASE)[0] = row_tiles;
        }
        matmul_row_mop_dims = matmul_block_dims(ct_dim, rt_dim);
    }
    const std::uint32_t t_dim = reuse_a ? rt_dim : ct_dim;
    matmul_set_clear_all_addrmod();
    for (std::uint32_t t = 0; t < t_dim; t++)
    {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + (reuse_a ? ct_dim * t : t));
        ckernel_template::run();
    }
    matmul_restore_addrmod_6();
}

// Whether the default math path should run the row form (tile_mop false) for the keys a kernel fixes at compile time;
// see @ref matmul_default_form.
template <MathFidelity math_fidelity, DstSync dst_sync, bool fp32_dest, std::uint32_t kt_per_section, DataFormat out_format>
constexpr bool matmul_math_row_form()
{
    constexpr char form = matmul_default_form<math_fidelity, dst_sync, fp32_dest, kt_per_section, out_format>();
    return form == 'r' || form == 'R';
}

// DEST stride (rows) the default row form was programmed with; zero when the last matmul init programmed another MOP.
inline std::uint32_t matmul_rows_dest_stride = 0;

// Whether the default row form's last MVMUL of a reuse row also frees the reused source and carries the DEST on, so the rows
// of a block run back to back (reuse_a only: its rows are contiguous in DEST).
inline bool matmul_rows_fold = false;

// Default form for full 32x32 tiles: one MOP per reuse row, its tile count carried in the MOP instruction. The init writes
// ADDR_MOD_3 and ADDR_MOD_5; the reuse_b row end fold's ADDR_MOD_6 is written and restored by each call.
template <MathFidelity math_fidelity, bool row_end_fold = false, bool tile_record = false>
inline void matmul_configure_mop_rows(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    const bool reuse_a           = ct_dim >= rt_dim;

    {
        constexpr addr_mod_t tile_end {
            .srca = {.incr = 0, .clr = 1, .cr = 1},
            .srcb = {.incr = 0, .clr = 1, .cr = 1},
        };
        TTI_SETC16(ADDR_MOD_AB_SEC3_SrcAIncr_ADDR32, tile_end.src_val());
    }
    const std::uint32_t dest_stride = matmul_row_dest_stride(ct_dim, rt_dim);
    matmul_set_row_tile_end_dest(dest_stride);
    matmul_load_row_replay<tile_record>(reuse_a);

    constexpr std::uint32_t inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1;
    const std::uint32_t tile_end        = TT_OP_MVMUL(reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B, 0, ADDR_MOD_3, 0);
    ckernel_template tmp(
        reuse_a ? ct_dim : rt_dim, inner_loops, TT_OP_REPLAY(ckernel::math::replay_buf_offset, 15, 0, 0), TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    tmp.set_last_inner_loop_instr(tile_end);
    // LoFi rows are unpack or pack bound and ran no faster, a few slower
    const bool fold   = reuse_a && high_fidelity;
    const bool fold_b = row_end_fold && !reuse_a;
    // fold_b clears all counters and the DEST position of the column through ADDR_MOD_6, which matmul_run_mop_rows programs
    tmp.set_last_outer_loop_instr(
        fold ? TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0) : fold_b ? TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_6, 0) : tile_end);
    tmp.program();
    matmul_rows_dest_stride = dest_stride;
    if constexpr (high_fidelity)
    {
        matmul_rows_fold = fold;
    }
}

// Whether the row form serves the in0 tiles of at most 16 rows by 32 columns, and the in1 32x16 bodies: one MOP per
// reuse row, the body of @ref matmul_configure_mop without its phase end, which the MOP issues (the phase end of every
// phase, the tile end on the last). The 8 MVMUL in1 32x16 body (in0 32x32) moves the DEST carriage return to row 16 half way, so it keeps
// the tile MOP; only the 4 MVMUL body (in0 16x32) is served.
inline bool matmul_tiny_rows_supported(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const std::uint32_t transpose,
    const bool allow_16_rows,
    const int in1_order = 0)
{
    const bool is_in0_16x32 = (in0_tile_r_dim <= (allow_16_rows ? FACE_R_DIM : FACE_R_DIM / 2)) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    static_cast<void>(in1_order);
    return !transpose && ((is_in0_16x32 && !is_in1_32x16) || (is_in1_32x16 && is_in0_16x32));
}

template <MathFidelity math_fidelity, int in1_order = 0, bool row_end_fold = false>
inline void matmul_configure_mop_rows_tiny(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    const bool reuse_a           = ct_dim >= rt_dim;

    matmul_configure_mop<math_fidelity, in1_order, true /*load_only*/>(
        ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    {
        constexpr addr_mod_t tile_end {
            .srca = {.incr = 0, .clr = 1, .cr = 1},
            .srcb = {.incr = 0, .clr = 1, .cr = 1},
        };
        TTI_SETC16(ADDR_MOD_AB_SEC3_SrcAIncr_ADDR32, tile_end.src_val());
    }
    const std::uint32_t dest_stride = matmul_row_dest_stride(ct_dim, rt_dim);
    matmul_set_row_tile_end_dest(dest_stride);

    constexpr std::uint32_t inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1;
    const bool is_in1_32x16             = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_32x32             = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const std::uint32_t replay_words    = is_in1_32x16 ? (is_in0_32x32 ? 7 : 3) : (partial_face ? 3 : 7);
    const std::uint32_t tile_end        = TT_OP_MVMUL(reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B, 0, ADDR_MOD_3, 0);
    ckernel_template tmp(
        reuse_a ? ct_dim : rt_dim,
        inner_loops,
        TT_OP_REPLAY(ckernel::math::replay_buf_offset, replay_words, 0, 0),
        TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    tmp.set_last_inner_loop_instr(tile_end);
    // reuse_b rows with row_end_fold end on a MVMUL that frees both sources and clears the counters through ADDR_MOD_6, as in
    // matmul_configure_mop_rows: matmul_run_mop_rows then skips the row's SETRWC, so the row end must free the held source itself
    const bool fold_b = row_end_fold && !reuse_a;
    tmp.set_last_outer_loop_instr(fold_b ? TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_6, 0) : tile_end);
    tmp.program();
    matmul_rows_dest_stride = dest_stride;
    if constexpr (high_fidelity)
    {
        matmul_rows_fold = false;
    }
}

// Run a matmul block on the MOP of matmul_configure_mop_rows, one MOP per reuse row. The block may differ from the init's in its dims but not
// in its reuse direction: the source the row end clears is fixed at init, so the call takes the direction the init recorded
// (matmul_init_reuse_a), not its own ct_dim >= rt_dim. A call whose dims point the other way (an LLK_ASSERT in _llk_math_matmul_ in assert
// builds) is clamped to the init's direction in every build.
template <MathFidelity math_fidelity, bool row_end_fold = false>
inline void matmul_run_mop_rows(std::uint32_t dst_index, const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    const bool reuse_a = matmul_init_reuse_a;
    // with reuse_a the stride is one tile whatever the block, as the init programmed it
    if (!reuse_a && (ct_dim * matmul_dest_tile_rows != matmul_rows_dest_stride))
    {
        matmul_rows_dest_stride = ct_dim * matmul_dest_tile_rows;
        matmul_set_row_tile_end_dest(matmul_rows_dest_stride);
    }
    const std::uint32_t t_dim  = reuse_a ? rt_dim : ct_dim;
    const std::uint32_t t_step = reuse_a ? ct_dim : 1;
    const bool fold_b          = row_end_fold && !reuse_a;
    if (fold_b)
    {
        matmul_set_clear_all_addrmod();
    }
    // a non-zero count in bits 10 to 19 of a math MOP replaces the programmed outer loop (tt_mop_decode.sv)
    const std::uint32_t row_mop = TT_OP_MOP(1, 0, (reuse_a ? ct_dim : rt_dim) << 10);
    if (is_high_fidelity(math_fidelity) && matmul_rows_fold)
    {
        // each row ends on the DEST carriage return of the next, so one base and back to back MOPs serve the block
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
        for (std::uint32_t t = 0; t < t_dim; t++)
        {
            TT_INSN(row_mop);
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        return;
    }
    for (std::uint32_t t = 0; t < t_dim; t++, dst_index += t_step)
    {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
        TT_INSN(row_mop);
        // freeing the held source on the row's last MVMUL, a cycle earlier, slowed unpack-bound blocks; with fold_b the row's last MVMUL
        // freed both sources and cleared the counters (the full and the tiny builder both end a reuse_b row that way)
        if (!fold_b)
        {
            if (reuse_a)
            {
                TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
            }
            else
            {
                TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
            }
        }
    }
    if (fold_b)
    {
        matmul_restore_addrmod_6();
    }
}

/**
 * @brief Emit one throttled MVMUL sequence for a full 32x32 tile, interleaving NOPs to cap matmul throughput.
 *
 * Each Level specialization (1..5) uses a different NOP-to-MVMUL ratio, yielding progressively lower throughput
 * (Level 1 ~73% of max down to Level 5 ~33%).
 *
 * @tparam Level: Throttle level, values = <1/2/3/4/5>
 */
template <int Level>
void run_throttled_sequence();

template <>
void run_throttled_sequence<1>()
{
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
}

template <>
void run_throttled_sequence<2>()
{
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
}

template <>
void run_throttled_sequence<3>()
{
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_NOP;
}

template <>
void run_throttled_sequence<4>()
{
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_NOP;
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_NOP;
    TTI_NOP;
}

template <>
void run_throttled_sequence<5>()
{
    TTI_NOP;
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_NOP;
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
    TTI_NOP;
    TTI_NOP;
    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    TTI_NOP;
    TTI_NOP;
}

/**
 * @brief Whether the throttled matmul MOP supports this operand geometry.
 *
 * Its replay sequences are hand-written for a full 32x32 tile; on any other geometry the recorded
 * window and the emitted sequence disagree. Single source of truth for both the assert inside
 * matmul_configure_mop_throttled and the dispatch guard in _llk_math_matmul_init_.
 *
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 * @return True when the throttled MOP may be used for this geometry.
 */
inline constexpr bool matmul_throttle_supports_tile(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    return (in0_tile_r_dim == TILE_R_DIM) && (in0_tile_c_dim == TILE_C_DIM) && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM) &&
           !partial_face;
}

/**
 * @brief Whether the throttled MOP needs the execute path to issue one MOP run per fidelity phase.
 *
 * Above throttle level 3 at high fidelity, the throttled MOP covers a single fidelity phase, so
 * @ref _llk_math_matmul_ drives the phases itself; the unthrottled MOP walks them in its own inner
 * loop. The execute path applies this only while @ref ckernel::math::matmul_mop_throttle_level is non-zero.
 *
 * @tparam math_fidelity: Math fidelity the matmul is configured for.
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level.
 * @return True when the throttled MOP runs once per fidelity phase.
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL>
inline constexpr bool matmul_throttle_drives_phases()
{
    return (THROTTLE_LEVEL > 3) && is_high_fidelity(math_fidelity);
}

namespace ckernel::math
{
// Throttle level of the MOP the last _llk_math_matmul_init_ programmed; 0 when it programmed the unthrottled MOP.
// Only that init programs the matmul MOP, so an op that reprograms the MOP needs a fresh init before _llk_math_matmul_.
static std::uint32_t matmul_mop_throttle_level = 0;
} // namespace ckernel::math

/**
 * @brief Whether the matmul runs one MOP per reuse row rather than one per tile.
 *
 * True iff the caller asked for the row MOP and THROTTLE_LEVEL is 0 (throttling owns the MOP and ADDR_MOD_6). The row
 * MOP runs the same MVMULs into the same DEST rows as the per-tile MOP, so results are bit-identical. Full 32x32 tiles
 * only. The live row MOP is the row_mop form (@ref matmul_configure_row_mop), whose execute reprograms the row MOP for a block of other
 * dims; this function only decides the ROW_MOP path of main, which is compiled out here (see ROW_MOP in @ref matmul_configure_mop). See
 * @ref matmul_configure_mop and @ref matmul_configure_addrmod for the loop structure and address mods. Single source
 * of truth for the init and execute sides.
 *
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level.
 * @tparam ROW_MOP: Whether the caller asked for the row MOP.
 * @return True when init builds, and execute runs, the row MOP.
 */
template <int THROTTLE_LEVEL, bool ROW_MOP>
inline constexpr bool matmul_runs_row_mop()
{
    return ROW_MOP && (THROTTLE_LEVEL == 0);
}

/**
 * @brief Whether the row MOP supports this operand geometry.
 *
 * The row MOP holds the tile's base row in the DEST CR, so every MVMUL of a tile must address DEST relative to it.
 * The full 32x32 sequence does (its only DEST reset is ADDR_MOD_4's return to the CR); the partial-face sequence
 * clears DEST mid-tile, and the other tiny-tile sequences are not covered.
 *
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 * @return True when the row MOP may be used for this geometry.
 */
inline constexpr bool matmul_row_mop_supports_tile(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    return (in0_tile_r_dim == TILE_R_DIM) && (in0_tile_c_dim == TILE_C_DIM) && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM) &&
           !partial_face;
}

/**
 * @brief Build the throttled matmul MOP, inserting NOPs between MVMULs to cap compute throughput.
 *
 * Records a per-level @ref run_throttled_sequence into the replay buffer and wraps it in a ckernel_template.
 * Each THROTTLE_LEVEL caps throughput at a fixed fraction of max: 1 -> 73%, 2 -> 67%, 3 -> 50%, 4 -> 40%, 5 -> 33%.
 * Only supported for full 32x32 tiles (asserts on partial faces or smaller tiles).
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Throttle level, values = <1/2/3/4/5>
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL, std::uint32_t reuse_dir = 0>
inline void matmul_configure_mop_throttled(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    // in0 - loaded to SrcB
    // in1 - loaded to SrcA
    // Unpacker will always load faces in f0,f1,f2,f3 order
    // if in1 is transposed then faces 1&2 need to be swapped during read
    // by changing address increment amount via addr_mods
    // Col major layout in dest only impacts destination address increment
    // if col major layout faces are ordered as f0,f2,f1,f3
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    static_assert((THROTTLE_LEVEL > 0) && (THROTTLE_LEVEL <= 5), "MM throttling only enabled for THROTTLE_LEVEL={1,2,3,4,5}");
    LLK_ASSERT(
        matmul_throttle_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face),
        "MM throttling only enabled for full 32x32 tile size");

    const bool reuse_a = matmul_reuse_a<reuse_dir>(ct_dim, rt_dim);

    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);

    constexpr std::uint32_t replay_buff_len_throttle = (THROTTLE_LEVEL > 3) ? (1 + THROTTLE_LEVEL * 2) : ((THROTTLE_LEVEL > 1) ? (3 + THROTTLE_LEVEL * 4) : 10);
    const std::uint32_t replay_buf_len =
        (is_in0_16x32 && is_in1_32x16) ? 4
                                       : ((is_in0_16x32 || is_in1_32x16 || is_in0_32x16 || is_in1_16x32) ? (partial_face ? 4 : 8) : replay_buff_len_throttle);

    load_replay_buf(
        ckernel::math::replay_buf_offset,
        replay_buf_len,
        // Lambda function to load reply buffer
        [is_in1_32x16, is_in1_16x32, is_in0_32x16, is_in0_16x32]
        {
            if (!is_in1_32x16 && !is_in1_16x32 && !is_in0_32x16 && !is_in0_16x32)
            {
                run_throttled_sequence<THROTTLE_LEVEL>();
            }
        });

    constexpr std::uint32_t outer_loops        = (THROTTLE_LEVEL > 3) ? 2 : (high_fidelity ? to_underlying(math_fidelity) : 1);
    const std::uint32_t inner_loops            = (!is_in1_16x32) ? 2 : 1;
    constexpr std::uint8_t addr_mod_inner_loop = (THROTTLE_LEVEL > 3) ? ADDR_MOD_2 : ADDR_MOD_4;
    ckernel_template tmp(
        outer_loops,
        inner_loops,
        TT_OP_REPLAY(ckernel::math::replay_buf_offset, replay_buf_len, 0, 0),
        TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, addr_mod_inner_loop, 0));

    if (!is_in1_32x16 && !is_in1_16x32 && !is_in0_32x16 && !is_in0_16x32)
    {
        if constexpr (high_fidelity && THROTTLE_LEVEL > 3)
        {
            tmp.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0));
            tmp.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
        }
        else if constexpr (high_fidelity)
        {
            tmp.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
            tmp.set_last_outer_loop_instr(TT_OP_MVMUL(reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B, 0, ADDR_MOD_6, 0));
        }
        else
        {
            if constexpr (THROTTLE_LEVEL > 3)
            {
                tmp.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0));
            }
            tmp.set_last_outer_loop_instr(TT_OP_MVMUL(reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B, 0, ADDR_MOD_5, 0));
        }
    }

    tmp.program();
}

/**
 * @brief Configure the math (FPU/matrix engine) thread for a matmul: programs address mods and the MVMUL MOP.
 *
 * Computes D = in0 * in1, where in0 is loaded to SrcB and in1 to SrcA. When THROTTLE_LEVEL > 0, builds the
 * throttled MOP variant that inserts NOPs between MVMULs to cap matmul throughput -- except where
 * @ref matmul_throttle_supports_tile rejects the geometry and the fallback below applies.
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level; 0 disables throttling, valid throttled range is {1,2,3,4,5}.
 *         Init records the MOP it programmed in @ref ckernel::math::matmul_mop_throttle_level.
 * @param in0_tensor_shape: Tile shape of in0 (loaded to SrcB). in0 faces shorter than 16 rows (1/2/4/8x32 tiles)
 *        use the partial-face MVMUL sequence.
 * @param in1_tensor_shape: Tile shape of in1 (loaded to SrcA).
 * @param transpose: Non-zero to transpose in1 faces during the multiply.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param held_a: The operand a reuse_dir 3 block holds, 0 in1 (SrcA) or 1 in0 (SrcB); read only with reuse_dir 3. It is kept for this
 *        thread's calls (matmul_runtime_reuse_a), and the unpack thread's init must be given the same value.
 * @tparam row_mop: One MOP per reuse row with THROTTLE_LEVEL 0 and full 32x32 tiles; _llk_math_matmul_ must pass the same value.
 * @tparam tile_mop: True (the default, main's form): one MOP and one DEST offset write per output tile. False opts into the default row form,
 *         one MOP per reuse row for full 32x32 tiles at THROTTLE_LEVEL 0; _llk_math_matmul_ must pass the same value.
 * @tparam tiny_16_rows: Lets the row form serve 16 row in0 tiles (8 rows and fewer always); false at DestSync.Half with a 32-bit DEST, where it is slower.
 * @tparam row_end_fold: Ends each row of the default row form with reuse_b (rt_dim > ct_dim) on a MVMUL that frees both sources and clears
 *         the counters through ADDR_MOD_6, one SETRWC less per row; the matmul call programs ADDR_MOD_6 and restores its invariant.
 * @tparam size: True in LLK_SIZE_MODE kernels: no row form runs there, so the tile MOP init keeps the row form's DEST stride tracker untouched.
 * @param held_a: The operand a reuse_dir 3 block holds, 0 in1 (SrcA) or 1 in0 (SrcB); read only with reuse_dir 3. It is kept for this
 *        thread's calls (matmul_runtime_reuse_a), and the unpack thread's init must be given the same value.
 * @note Asserts the in0 x in1 pair with @ref matmul_supports_tensor_shapes (when LLK asserts are on).
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_matmul_init_ which feeds SrcA/SrcB.
 * @note @ref _llk_math_matmul_ runs the configured matmul with matching template args.
 * @note Establishes the operand-driven DEFAULT Src zero-substitution state; @ref
 *       _llk_math_matmul_ asserts this precondition under LLK asserts, so a prior op that left PRESERVE
 *       must be followed by this init (or a format-changing reconfig) before the matmul.
 */
template <
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL      = 0,
    bool row_mop            = false,
    bool tile_mop           = true,
    int in1_order           = 0,
    bool tiny_16_rows       = false,
    bool end_fold           = false,
    std::uint32_t reuse_dir = 0,
    bool row_end_fold       = false,
    std::uint32_t key_ct    = 0,
    std::uint32_t key_rt    = 0,
    bool bias_write         = false,
    bool size               = false>
inline void _llk_math_matmul_init_(
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const std::uint32_t transpose               = 0,
    const std::uint32_t ct_dim                  = 1,
    const std::uint32_t rt_dim                  = 1,
    const matmul_held_a_arg<reuse_dir> held_a   = {})
{
    LLK_ASSERT(reuse_dir != 3 || held_a <= 1, "matmul: a reuse_dir 3 init is given the held operand as held_a (0 holds in1, 1 holds in0)");
    matmul_init_held_a<reuse_dir>(held_a);
    // the block keys, when given, fold the dimension dependent work of the init (strides, MOP words) into constants
    constexpr bool run_end_fold = end_fold && !(key_ct == 1 && key_rt == 1);
    constexpr bool fold_keys   = key_ct != 0 && key_rt != 0 && !(key_ct == 1 && key_rt == 1);
    const std::uint32_t blk_ct = fold_keys ? key_ct : ct_dim;
    const std::uint32_t blk_rt = fold_keys ? key_rt : rt_dim;
    LLK_ASSERT(key_ct == 0 || key_ct == ct_dim, "matmul: the ct_dim key differs from ct_dim");
    LLK_ASSERT(key_rt == 0 || key_rt == rt_dim, "matmul: the rt_dim key differs from rt_dim");
    static_assert(reuse_dir == 0 || reuse_dir == matmul_reuse_dir_per_call || (!row_mop && (tile_mop || THROTTLE_LEVEL > 0)), "a forced reuse direction runs on the tile MOP");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_matmul_init_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_matmul_init_", in1_tensor_shape);
    LLK_ASSERT(matmul_supports_tensor_shapes(in0_tensor_shape, in1_tensor_shape), "matmul does not support this in0 x in1 tile-shape pair");
    const std::uint32_t in0_tile_r_dim = in0_tensor_shape.total_row_dim();
    const std::uint32_t in0_tile_c_dim = in0_tensor_shape.total_col_dim();
    const std::uint32_t in1_tile_r_dim = in1_tensor_shape.total_row_dim();
    const std::uint32_t in1_tile_c_dim = in1_tensor_shape.total_col_dim();
    const bool partial_face            = in0_tensor_shape.face_r_dim < FACE_R_DIM;

    // in1=32x16 NOT supported with transpose (no addr_mod handling)
    LLK_ASSERT(!(transpose && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == FACE_C_DIM)), "Transpose with input 1 dimensions 32x16 not supported");
    // in1=16x32 with transpose: K is in1 columns, so the pair passes matmul_supports_tensor_shapes, but the addr mods
    // step SrcA by 32 rows past the 16 the tile fills (stale SrcA, silently wrong)
    LLK_ASSERT(!(transpose && (in1_tile_r_dim == FACE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM)), "Transpose with input 1 dimensions 16x32 not supported");

    if constexpr (THROTTLE_LEVEL > 0)
    {
        matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, false /*row_form*/, in1_order, false /*skip_mod5*/, bias_write>(
            transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
        // The throttled replay sequence is written for full 32x32 tiles and wedges the math thread on any
        // other geometry; throttling is only a throughput cap, so those tiles take the unthrottled MOP.
        if (matmul_throttle_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face))
        {
            matmul_configure_mop_throttled<math_fidelity, THROTTLE_LEVEL, reuse_dir>(
                blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            math::matmul_mop_throttle_level = THROTTLE_LEVEL;
        }
        else
        {
            matmul_configure_mop<math_fidelity, in1_order, false /*load_only*/, false /*end_fold*/, reuse_dir>(blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            math::matmul_mop_throttle_level = 0;
        }
    }
    else if constexpr (row_mop)
    {
        matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, false /*row_form*/, in1_order, true /*skip_mod5*/, bias_write>(
            transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
        matmul_configure_row_mop<math_fidelity, in1_order>(blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    }
    else if constexpr (tile_mop || !matmul_row_mop_supported)
    {
        matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, false /*row_form*/, in1_order, false /*skip_mod5*/, bias_write>(
            transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
        // a call built for the row form (matmul_plain_row_form) checks the stride, so a tile init after a row init clears it; size mode runs no row form
        if constexpr (!size)
        {
            matmul_rows_dest_stride = 0;
        }
        matmul_configure_mop<math_fidelity, in1_order, false /*load_only*/, run_end_fold, reuse_dir>(blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    }
    else
    {
        if ((in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM) && (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM))
        {
            matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, true /*row_form*/, 0 /*in1_order*/, false /*skip_mod5*/, bias_write>(transpose);
            matmul_configure_mop_rows<math_fidelity, row_end_fold>(blk_ct, blk_rt);
        }
        else if (matmul_tiny_rows_supported(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, transpose, tiny_16_rows, in1_order))
        {
            matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, true /*row_form*/, in1_order, false /*skip_mod5*/, bias_write>(
                transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            matmul_configure_mop_rows_tiny<math_fidelity, in1_order, row_end_fold>(blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
        }
        else
        {
            matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, false /*row_form*/, in1_order, false /*skip_mod5*/, bias_write>(
                transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            matmul_rows_dest_stride = 0;
            matmul_configure_mop<math_fidelity, in1_order, false /*load_only*/, false /*end_fold*/, reuse_dir>(blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
        }
    }
    if constexpr (THROTTLE_LEVEL == 0)
    {
        math::matmul_mop_throttle_level = 0;
    }
    matmul_record_init_reuse_a<reuse_dir>(blk_ct, blk_rt);
    LLK_ASSERT_BLOCK(math_matmul_init_reuse_a = matmul_reuse_a<reuse_dir>(blk_ct, blk_rt));
    math::reset_counters(p_setrwc::SET_ABD_F);

    // Matmul never sets the Src zero-substitution flag itself, so
    // re-establish the operand-driven DEFAULT here. A preceding copy_init/datacopy op may have left the flag in
    // PRESERVE. Relying on a reconfig_data_format to clear it is not enough: the metal wrapper
    // llk_math_reconfig_data_format_srca(old, new) skips the LLK reconfig entirely when old == new format, so on a
    // same-format reconfig the reset never runs. Without this line MVMUL would inherit a stale keep-denormals flag
    // (denormal Src results differ). Mirrors what reduce/transpose/datacopy inits already do.
    math::_configure_default_zero_flag_state_();
}

// The row form of @ref _llk_math_matmul_init_ for full 32x32 tiles at no throttle, inlined whole: out of line, its record no longer
// shapes the caller's SFPU code.
template <MathFidelity math_fidelity, bool row_end_fold, std::uint32_t key_ct, std::uint32_t key_rt, bool bias_write>
__attribute__((always_inline, flatten)) inline void _llk_math_matmul_init_rows_(
    const std::uint32_t transpose, const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    constexpr bool fold_keys   = key_ct != 0 && key_rt != 0 && !(key_ct == 1 && key_rt == 1);
    const std::uint32_t blk_ct = fold_keys ? key_ct : ct_dim;
    const std::uint32_t blk_rt = fold_keys ? key_rt : rt_dim;
    matmul_configure_addrmod<math_fidelity, 0, true /*row_form*/, 0 /*in1_order*/, false /*skip_mod5*/, bias_write>(transpose);
    matmul_configure_mop_rows<math_fidelity, row_end_fold, true>(blk_ct, blk_rt);
    math::matmul_mop_throttle_level = 0;
    matmul_init_reuse_a = matmul_reuse_a<0>(blk_ct, blk_rt);
    LLK_ASSERT_BLOCK(math_matmul_init_reuse_a = matmul_reuse_a<0>(blk_ct, blk_rt));
    math::reset_counters(p_setrwc::SET_ABD_F);
    math::_configure_default_zero_flag_state_();
}

// The throttle switch of a running kernel (matmul_block_math_dynamic_throttle) re-programs only what the throttled MOP changes. The
// throttled and the other form share ADDR_MOD_0, 1, 2 and 4 and the zero flag state, and the throttled MOP leaves ADDR_MOD_3 and 7, so
// the switch writes ADDR_MOD_5, the replay buffer and the MOP (ADDR_MOD_6 is the matmul call's). Only the throttle switch calls these;
// the inits above are unchanged.

// ADDR_MOD_5 of matmul_configure_addrmod
template <MathFidelity math_fidelity, int THROTTLE_LEVEL, bool row_form>
inline void matmul_configure_addrmod_switch()
{
    constexpr std::uint32_t fidelity_increment = is_high_fidelity(math_fidelity) ? 1 : 0;
    if constexpr (!row_form)
    {
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 1},
            .srcb     = {.incr = 0, .clr = 1, .cr = 1},
            .dest     = {.incr = 0, .clr = 1, .cr = 1},
            .fidelity = {.incr = fidelity_increment, .clr = 0},
        }
            .set_no_bias(ADDR_MOD_5);
    }
    else if constexpr (is_high_fidelity(math_fidelity))
    {
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 1},
            .srcb     = {.incr = 0, .clr = 1, .cr = 1},
            .dest     = {.incr = 0, .clr = 0, .cr = 1},
            .fidelity = {.incr = 1, .clr = 0},
        }
            .set_no_bias(ADDR_MOD_5);
    }
}

// matmul_configure_row_mop without the source and bias words of ADDR_MOD_3, which the init left; the DEST word is written again, since the
// trackers record the stride it carries. The fidelity step ADDR_MOD_5 is written again (the throttled form uses it)
template <MathFidelity math_fidelity, int in1_order = 0>
inline void matmul_configure_row_mop_switch(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    const bool full_tiles = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM) && (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);
    if (!full_tiles)
    {
        matmul_configure_row_mop<math_fidelity, in1_order>(ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
        return;
    }
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    const bool reuse_a           = ct_dim >= rt_dim;
    matmul_set_row_tile_end_dest(matmul_row_dest_stride(ct_dim, rt_dim));
    if constexpr (high_fidelity)
    {
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 1},
            .srcb     = {.incr = 0, .clr = 1, .cr = 1},
            .dest     = {.incr = 0, .clr = 0, .cr = 1},
            .fidelity = {.incr = 1, .clr = 0},
        }
            .set_no_bias(ADDR_MOD_5);
    }
    matmul_load_row_replay();
    constexpr std::uint32_t inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1;
    ckernel_template tmp(
        reuse_a ? ct_dim : rt_dim, inner_loops, TT_OP_REPLAY(ckernel::math::replay_buf_offset, 15, 0, 0), TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    tmp.set_last_inner_loop_instr(TT_OP_MVMUL(reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B, 0, ADDR_MOD_3, 0));
    tmp.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_6, 0));
    tmp.program();
    matmul_row_mop_dims = matmul_block_dims(ct_dim, rt_dim);
}

// matmul_configure_mop_rows without the source word of ADDR_MOD_3, which the init left; the DEST word is written again, since
// matmul_rows_dest_stride records the stride it carries
template <MathFidelity math_fidelity, bool row_end_fold = false>
inline void matmul_configure_mop_rows_switch(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    constexpr bool high_fidelity    = is_high_fidelity(math_fidelity);
    const bool reuse_a              = ct_dim >= rt_dim;
    const std::uint32_t dest_stride = matmul_row_dest_stride(ct_dim, rt_dim);
    matmul_set_row_tile_end_dest(dest_stride);
    matmul_load_row_replay();

    constexpr std::uint32_t inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1;
    const std::uint32_t tile_end        = TT_OP_MVMUL(reuse_a ? p_setrwc::CLR_A : p_setrwc::CLR_B, 0, ADDR_MOD_3, 0);
    ckernel_template tmp(
        reuse_a ? ct_dim : rt_dim, inner_loops, TT_OP_REPLAY(ckernel::math::replay_buf_offset, 15, 0, 0), TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
    tmp.set_last_inner_loop_instr(tile_end);
    const bool fold   = reuse_a && high_fidelity;
    const bool fold_b = row_end_fold && !reuse_a;
    tmp.set_last_outer_loop_instr(
        fold ? TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0) : fold_b ? TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_6, 0) : tile_end);
    tmp.program();
    matmul_rows_dest_stride = dest_stride;
    if constexpr (high_fidelity)
    {
        matmul_rows_fold = fold;
    }
}

// matmul_configure_mop with the end fold's ADDR_MOD_3 left as the last init set it
template <MathFidelity math_fidelity, int in1_order, bool end_fold, std::uint32_t reuse_dir>
inline void matmul_configure_mop_switch(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    matmul_configure_mop<math_fidelity, in1_order, false, end_fold, reuse_dir>(ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
}

/**
 * @brief Re-initialize the matmul for a throttle switch, writing only what the throttled form and the other form differ in.
 *
 * Programs ADDR_MOD_5, the replay buffer and the MOP of the form switched to; ADDR_MOD_6 is the matmul call's.
 *
 * @tparam math_fidelity: Math fidelity, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Throttle level of the form switched to; 0 for the unthrottled form.
 * @tparam row_mop, tile_mop, in1_order, tiny_16_rows, end_fold, reuse_dir, row_end_fold, key_ct, key_rt, bias_write: Form
 *         selectors, as for @ref _llk_math_matmul_init_ and its MOP arms.
 * @param in0_tensor_shape, in1_tensor_shape: Tile shapes of the operands (in0 loaded to SrcB, in1 to SrcA).
 * @param transpose: Operand transpose flag.
 * @param ct_dim: Block width in tiles.
 * @param rt_dim: Block height in tiles.
 * @param held_a: As in @ref _llk_math_matmul_init_ (the operand a reuse_dir 3 block holds).
 * @note Run @ref _llk_math_matmul_init_ for the other form with the same operands first, and do not rewrite ADDR_MOD_0, 1, 2
 *       or 4 between the two inits: this function leaves them as that init set them.
 */
template <
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL      = 0,
    bool row_mop            = false,
    bool tile_mop           = true,
    int in1_order           = 0,
    bool tiny_16_rows       = false,
    bool end_fold           = false,
    std::uint32_t reuse_dir = 0,
    bool row_end_fold       = false,
    std::uint32_t key_ct    = 0,
    std::uint32_t key_rt    = 0,
    bool bias_write         = false>
inline void _llk_math_matmul_init_switch_(
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const std::uint32_t transpose               = 0,
    const std::uint32_t ct_dim                  = 1,
    const std::uint32_t rt_dim                  = 1,
    const matmul_held_a_arg<reuse_dir> held_a   = {})
{
    LLK_ASSERT(reuse_dir != 3 || held_a <= 1, "matmul: a reuse_dir 3 init is given the held operand as held_a (0 holds in1, 1 holds in0)");
    matmul_init_held_a<reuse_dir>(held_a);
    // the shapes were checked by the _llk_math_matmul_init_ this switch follows (same operands)
    const std::uint32_t in0_tile_r_dim = in0_tensor_shape.total_row_dim();
    const std::uint32_t in0_tile_c_dim = in0_tensor_shape.total_col_dim();
    const std::uint32_t in1_tile_r_dim = in1_tensor_shape.total_row_dim();
    const std::uint32_t in1_tile_c_dim = in1_tensor_shape.total_col_dim();
    const bool partial_face            = in0_tensor_shape.face_r_dim < FACE_R_DIM;
    // the block keys, when given, fold the dimension dependent work of the init (strides, MOP words) into constants
    constexpr bool run_end_fold = end_fold && !(key_ct == 1 && key_rt == 1);
    constexpr bool fold_keys   = key_ct != 0 && key_rt != 0 && !(key_ct == 1 && key_rt == 1);
    const std::uint32_t blk_ct = fold_keys ? key_ct : ct_dim;
    const std::uint32_t blk_rt = fold_keys ? key_rt : rt_dim;
    LLK_ASSERT(key_ct == 0 || key_ct == ct_dim, "matmul: the ct_dim key differs from ct_dim");
    LLK_ASSERT(key_rt == 0 || key_rt == rt_dim, "matmul: the rt_dim key differs from rt_dim");
    static_assert(reuse_dir == 0 || (!row_mop && (tile_mop || THROTTLE_LEVEL > 0)), "a forced reuse direction runs on the tile MOP");
    if constexpr (THROTTLE_LEVEL > 0)
    {
        matmul_configure_addrmod_switch<math_fidelity, THROTTLE_LEVEL, false>();
        // The throttled replay sequence is written for full 32x32 tiles and wedges the math thread on any
        // other geometry; throttling is only a throughput cap, so those tiles take the unthrottled MOP.
        if (matmul_throttle_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face))
        {
            matmul_configure_mop_throttled<math_fidelity, THROTTLE_LEVEL, reuse_dir>(
                blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            math::matmul_mop_throttle_level = THROTTLE_LEVEL;
        }
        else
        {
            matmul_configure_mop<math_fidelity, in1_order, false /*load_only*/, false /*end_fold*/, reuse_dir>(blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            math::matmul_mop_throttle_level = 0;
        }
    }
    else if constexpr (row_mop)
    {
        matmul_configure_addrmod_switch<math_fidelity, THROTTLE_LEVEL, false>();
        matmul_configure_row_mop_switch<math_fidelity, in1_order>(blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    }
    else if constexpr (tile_mop || !matmul_row_mop_supported)
    {
        matmul_configure_addrmod_switch<math_fidelity, THROTTLE_LEVEL, false>();
        matmul_configure_mop_switch<math_fidelity, in1_order, run_end_fold, reuse_dir>(blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    }
    else
    {
        if ((in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM) && (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM))
        {
            matmul_configure_addrmod_switch<math_fidelity, THROTTLE_LEVEL, true>();
            matmul_configure_mop_rows_switch<math_fidelity, row_end_fold>(blk_ct, blk_rt);
        }
        else if (matmul_tiny_rows_supported(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, transpose, tiny_16_rows, in1_order))
        {
            matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, true /*row_form*/, in1_order, false /*skip_mod5*/, bias_write>(
                transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            matmul_configure_mop_rows_tiny<math_fidelity, in1_order, row_end_fold>(blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
        }
        else
        {
            matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, false /*row_form*/, in1_order, false /*skip_mod5*/, bias_write>(
                transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            matmul_rows_dest_stride = 0;
            matmul_configure_mop<math_fidelity, in1_order, false /*load_only*/, run_end_fold, reuse_dir>(blk_ct, blk_rt, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
        }
    }
    if constexpr (THROTTLE_LEVEL == 0)
    {
        math::matmul_mop_throttle_level = 0;
    }
    matmul_record_init_reuse_a<reuse_dir>(blk_ct, blk_rt);
    LLK_ASSERT_BLOCK(math_matmul_init_reuse_a = matmul_reuse_a<reuse_dir>(blk_ct, blk_rt));
    math::reset_counters(p_setrwc::SET_ABD_F);
}

/**
 * @brief Uninitialize/cleanup after matmul operations, restoring any modified state to defaults.
 *
 * @note Reverses @ref _llk_math_matmul_init_; currently a no-op since all state is transient.
 */
inline void _llk_math_matmul_uninit_()
{
    // No state to restore - all states are transient or default
}

/**
 * @brief Perform a matmul block, accumulating in0 * in1 into the destination register.
 *
 * Iterates over the output block reusing SrcA or SrcB (whichever dimension is larger) to minimize reloads,
 * clearing the reused source register at the end of each reuse row.
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level; must match the value used at init.
 * @tparam reuse_dir: The reuse direction the init was built with (see llk_matmul_forms.h). 0 holds in0 in SrcB when ct_dim >= rt_dim, whichever
 *         block dimension is larger decides only in this direction; the direction of a call must match the init's (asserted), and a forced
 *         direction (not 0) runs on the tile MOP.
 * @tparam row_mop: True when the init built the one MOP per reuse row form of @ref matmul_configure_row_mop (full 32x32 tiles, THROTTLE_LEVEL 0);
 *         the call then also reprograms the row MOP for a block of other dims. Must be the value passed to @ref _llk_math_matmul_init_.
 * @tparam tile_mop: True (the default) when the init built the tile MOP, one MOP and one DEST offset write per output tile; false when it built
 *         one MOP per reuse row for full 32x32 tiles at THROTTLE_LEVEL 0. Must be the value passed to @ref _llk_math_matmul_init_.
 * @param dst_index: Base tile index into the destination register for the output block.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param k_steps: Number of consecutive inner-dimension (K) steps to accumulate into the same output block, one unpacked in0/in1 set
 *        (one @ref _llk_unpack_AB_matmul_ call) per step. The same as k_steps calls with k_steps = 1.
 * @param held_a: Which operand the reuse row holds, read only with reuse_dir 3 (other directions fold it away): 0 holds in1 (SrcA),
 *        1 holds in0 (SrcB), matmul_held_a_init (the default) the one the reuse_dir 3 init chose. The unpack thread must be given the same
 *        value.
 * @note Call @ref _llk_math_matmul_init_ with matching template args before this
 *       function, and @ref _llk_math_matmul_uninit_ after it to restore modified state.
 * @note With a MOP that ends on ADDR_MOD_6 (the row MOP, the row form's reuse_b row end, the throttled HiFi MOP at levels
 *       1 to 3), programs ADDR_MOD_6 at entry and restores its dest += 2 invariant before returning, so SFPU ops can follow.
 * @note On the unpack thread, @ref _llk_unpack_AB_matmul_ must feed the operand tiles into SrcA/SrcB.
 * @note reuse_dir 0 runs the direction the init programmed (matmul_init_reuse_a, written by every init), not the one of this call's ct_dim >= rt_dim;
 *       a call whose block picks the other direction is reported by an LLK assert
 *       (against math_matmul_init_reuse_a, which only the asserts write).
 */
template <
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL      = 0,
    bool row_mop            = false,
    bool tile_mop           = true,
    std::uint32_t reuse_dir = 0,
    bool row_end_fold       = false,
    bool half_base          = false>
inline void _llk_math_matmul_(
    std::uint32_t dst_index,
    const std::uint32_t ct_dim  = 1,
    const std::uint32_t rt_dim  = 1,
    const std::uint32_t k_steps = 1,
    const std::uint32_t held_a  = matmul_held_a_init)
{
    // Zero-flag leak guard. MVMUL reads ALU_ACC_CTRL_Zero_Flag_disabled_src, which for
    // denormal Src operands changes the result (flush vs keep — measured on WH n150 / BH p150b). Matmul is
    // a "runs-in-DEFAULT" op: it never sets the flag itself and relies on hw_configure / a format-changing
    // reconfig having established the format-driven DEFAULT. If a prior copy_init/datacopy op left the flag in
    // PRESERVE and no format-changing reconfig ran before this matmul, MVMUL silently
    // keeps denormals. This assert catches exactly that leak (fires only under LLK asserts).
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "matmul: Src zero-substitution flag does not hold the operand-driven value — a prior op (copy_init/datacopy) left "
        "a keep flag before MVMUL without a format-changing reconfig; denormal Src results will differ");

    if constexpr (THROTTLE_LEVEL)
    {
        // The throttled MOP's last MVMUL resets all counters, including fidelity, through ADDR_MOD_6.
        addr_mod_t {
            .srca     = {.incr = 0, .clr = 1, .cr = 1},
            .srcb     = {.incr = 0, .clr = 1, .cr = 1},
            .dest     = {.incr = 0, .clr = 1, .cr = 1},
            .fidelity = {.incr = 0, .clr = 1},
        }
            .set(ADDR_MOD_6);
    }

    static_assert(reuse_dir == 0 || reuse_dir == matmul_reuse_dir_per_call || (!row_mop && (tile_mop || THROTTLE_LEVEL > 0)), "a forced reuse direction runs on the tile MOP");
    // main's ROW_MOP is fixed false here and its path below is compiled out: the row form of this call is row_mop's (matmul_run_row_mop),
    // which direct callers of the LLK reach through the row_mop template argument; the compute API passes false
    constexpr bool ROW_MOP = false;
    const bool reuse_a          = matmul_call_reuse_a<reuse_dir>(ct_dim, rt_dim, held_a);
    const std::uint32_t t_dim   = reuse_a ? rt_dim : ct_dim;
    const std::uint32_t rut_dim = reuse_a ? ct_dim : rt_dim; // reuse-dim
    LLK_ASSERT(matmul_call_block_reuse_a<reuse_dir>(ct_dim, rt_dim, held_a) == math_matmul_init_reuse_a, "matmul: ct_dim >= rt_dim differs from the init's; re-init for a block of the other reuse direction");

    LLK_ASSERT(
        (math::matmul_mop_throttle_level == 0) || (math::matmul_mop_throttle_level == static_cast<std::uint32_t>(THROTTLE_LEVEL)),
        "matmul: THROTTLE_LEVEL differs from the throttled MOP _llk_math_matmul_init_ programmed");
    // The unthrottled MOP walks the fidelity phases itself; drive them here only while the throttled MOP is live.
    const bool drive_phases = matmul_throttle_drives_phases<math_fidelity, THROTTLE_LEVEL>() && (math::matmul_mop_throttle_level != 0);

    if constexpr (matmul_runs_row_mop<THROTTLE_LEVEL, ROW_MOP>())
    {
        LLK_ASSERT(
            ct_dim == llk_assert_matmul_row_mop_ct_dim && rt_dim == llk_assert_matmul_row_mop_rt_dim,
            "matmul row MOP: ct_dim / rt_dim must match the init's, which set the MOP's tile count");
        matmul_row_mop_set_next_tile_addrmod(ct_dim, rt_dim);
        // One MOP run per reuse row: it steps DEST from tile to tile, clears both sources and leaves every counter
        // reset at the block base, so consecutive runs need only the row's DEST offset
        if (t_dim == 1)
        {
            // A single reuse row: every K step accumulates into the same DEST tiles, so the offset is written once
            math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
            for (std::uint32_t k = 0; k < k_steps; k++)
            {
                ckernel_template::run();
            }
        }
        else
        {
            for (std::uint32_t k = 0; k < k_steps; k++)
            {
                for (std::uint32_t t = 0; t < t_dim; t++)
                {
                    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + (reuse_a ? ct_dim * t : t));
                    ckernel_template::run();
                }
            }
        }
        // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
        return;
    }

    if constexpr (row_mop && THROTTLE_LEVEL == 0)
    {
        if (matmul_row_mop_dims != 0)
        {
            for (std::uint32_t k = 0; k < k_steps; k++)
            {
                matmul_run_row_mop(dst_index, ct_dim, rt_dim);
            }
            return;
        }
    }
    else if constexpr (!tile_mop && matmul_row_mop_supported && THROTTLE_LEVEL == 0)
    {
        if (matmul_rows_dest_stride != 0)
        {
            for (std::uint32_t k = 0; k < k_steps; k++)
            {
                matmul_run_mop_rows<math_fidelity, row_end_fold>(dst_index, ct_dim, rt_dim);
            }
            return;
        }
    }

    for (std::uint32_t k = 0; k < k_steps; k++)
    {
        for (std::uint32_t t = 0; t < t_dim; t++)
        {
            for (std::uint32_t rut = 0; rut < rut_dim; rut++)
            {
                math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + (reuse_a ? ct_dim * t + rut : t + rut * ct_dim));

                if (drive_phases)
                {
                    for (std::uint32_t phase = 0; phase < to_underlying(math_fidelity); phase++)
                    {
                        ckernel_template::run();
                    }
                    if (reuse_a)
                    {
                        TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
                    }
                    else
                    {
                        TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
                    }
                }
                else
                {
                    ckernel_template::run();
                }

                // Clear srcB or srcA at end of reuse (once per u block row)
                if (rut == (rut_dim - 1))
                {
                    if (reuse_a)
                    {
                        TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
                    }
                    else
                    {
                        TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
                    }
                }
            }
        }
    }

    if constexpr (THROTTLE_LEVEL)
    {
        // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    }
}
