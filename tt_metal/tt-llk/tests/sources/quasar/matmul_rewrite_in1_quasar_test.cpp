// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Matmul whose input 1 tiles are unpacked once a K step and handed back to the math thread (Quasar, experimental).
//
// Input 0 (A, RT_DIM x KT_DIM tiles) lies row-major in L1 and is tilized as it is loaded. Input 1 (B, KT_DIM x 2 tiles)
// is tiled: K step k's tile of output column c is tile IN1_TILE0 + k * IN1_K_STEP + c of its buffer. A PASS is a Dest
// section of PASS_ROWS output rows x the two output columns. Its products run in the order of the conv2d codegen
// kernels' sweep (conv2d_sweep.hpp): of every K step one product for each Dest tile, down the rows, across the columns
// as SWEEP_LEAD, other, other, SWEEP_LEAD, ... A row's first product releases SrcA, and the math thread goes on to
// SrcA's other bank, which holds the K step's other input 1 tile; its second product releases SrcB, whose other bank
// holds the next row's input 0 tile. So a K step's two input 1 tiles are loaded once: a product that takes one of them
// after its bank was released finds the bank handed back by the unpack thread
// (_llk_unpack_matmul_tilize_in0_rewrite_in1_), one hand-back for every row of a pass after its first.
//
// The unpack thread's loads and hand-backs each wait for a release, and stand in the order of the releases
// (conv2d_sweep::loads_of): the hand-back of the bank a row's first product released, then the input 0 tile of the row
// two on, and the next K step's input 1 tiles behind the K step's last hand-back and the input 0 tile after it. With
// IN1_FIRST that input 0 tile follows the next K step's input 1 tiles (loads_of's weights_first), as in the kernels
// whose input 0 tile is several unpacks.
//
// The math thread writes the Dest address of every product (_llk_math_matmul_reuse_tile_), or with
// MATMUL_REWRITE_IN1_NEXT_TILE none: a product's closing instruction releases the source registers and moves the Dest
// address on, as in the kernels (_llk_math_matmul_reuse_next_tile_).
//
// The output equals the ordinary matmul of A and B, so the golden is MatmulGolden.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

// The output columns: the two input 1 tiles that a K step's products take in turn.
constexpr std::uint32_t PASS_COLS = 2;

// Product q of a K step goes to Dest tile q: the accumulator of the pass's row q / PASS_COLS and, of the two columns in
// the sweep's order (0 the lead one), column sweep_col(q): 0, 1, 1, 0, 0, 1, ... So product q + 1 shares input 0 (same
// row) or input 1 (next row, same column) with product q.
inline std::uint32_t sweep_col(const std::uint32_t q)
{
    return (q ^ (q >> 1)) & 1;
}

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "experimental/llk_unpack_matmul_tilize_in0.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t RT_DIM = params.RT_DIM;
    const std::uint32_t KT_DIM = params.KT_DIM;
    const Operand& buffer_A    = params.buffer_A;
    const Operand& buffer_B    = params.buffer_B;

    const std::uint32_t PASS_ROWS  = params.PASS_ROWS;
    const std::uint32_t SWEEP_LEAD = params.SWEEP_LEAD;
    const std::uint32_t IN1_FIRST  = params.IN1_FIRST;
    const std::uint32_t IN1_TILE0  = params.IN1_TILE0;
    const std::uint32_t IN1_K_STEP = params.IN1_K_STEP;
#endif
    const std::uint32_t num_passes = RT_DIM / PASS_ROWS;

    set_ttsync_enables<TRACK_ALL>(ckernel::TRISC_ID);

    // Matmul flips the unpacker roles: input 0 (A) goes through UNPACKER1 into SrcB, input 1 (B) through UNPACKER0 into
    // SrcA.
    const ckernel::TensorShape shape = ckernel::tensor_shape_from_num_faces(FACE_R_DIM, 4 /*num_faces*/);
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
    constexpr std::uint8_t bfd_in0 = ckernel::trisc::BFD_ID_UNP1;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
    constexpr std::uint8_t bfd_in1 = ckernel::trisc::BFD_ID_UNP0;
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst));
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_B_dst));

    // A is dense: its rows are KT_DIM tiles wide.
    _llk_unpack_matmul_tilize_in0_init_(shape, shape, KT_DIM * shape.num_faces_c_dim);

    // A K step's hand-backs: one for every row of the pass after its first (PASS_ROWS is 2 or more).
    const std::uint32_t hand_backs = PASS_ROWS - 1;
    // The input 0 tiles of the stream, counted from a K step's first, that stand ahead of the next K step's input 1
    // tiles: up to the next K step's first one, or with IN1_FIRST the K step's own alone.
    const std::uint32_t in0_ahead_of_in1 = IN1_FIRST != 0 ? PASS_ROWS : PASS_ROWS + 1;

    for (std::uint32_t pass = 0; pass < num_passes; pass++)
    {
        const std::uint32_t r0 = pass * PASS_ROWS;
        // K step k's input 1 tile of the sweep's column col.
        const auto in1_tile = [&](const std::uint32_t k, const std::uint32_t col) { return IN1_TILE0 + k * IN1_K_STEP + (col ^ SWEEP_LEAD); };
        const auto load_in1 = [&](const std::uint32_t k)
        {
            _llk_unpack_matmul_tilize_in0_load_in1_(bfd_in1, in1_tile(k, 0));
            _llk_unpack_matmul_tilize_in0_load_in1_(bfd_in1, in1_tile(k, 1));
        };
        // Input 0 tile m of the stream from K step k's first on: its own PASS_ROWS, then the next K step's. Tile (r, k)
        // of A starts r * TILE_R_DIM * KT_DIM + k rows one tile wide into A's buffer.
        const auto load_in0 = [&](const std::uint32_t k, const std::uint32_t m)
        {
            const std::uint32_t step = m < PASS_ROWS ? k : k + 1;
            const std::uint32_t row  = m < PASS_ROWS ? m : m - PASS_ROWS;
            if (step < KT_DIM)
            {
                _llk_unpack_matmul_tilize_in0_load_in0_(shape, bfd_in0, (r0 + row) * KT_DIM * ckernel::TILE_R_DIM + step);
            }
        };

        // Fault injection, not setup: UNP_A's face and row counters as an earlier operation can leave them. The loads
        // and the hand-backs take them clear, so every pass checks that
        // _llk_unpack_matmul_tilize_in0_rewrite_in1_init_ clears them.
        TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::FACE_SEL, ckernel::p_unpacr::UNP_A, 1 /*Value*/);
        TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::ROW_SEL, ckernel::p_unpacr::UNP_A, 1 /*Value*/);
        TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::FACE_SEL, ckernel::p_unpacr::UNP_A, 1 /*Value*/);
        TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::ROW_SEL, ckernel::p_unpacr::UNP_A, 1 /*Value*/);

        _llk_unpack_matmul_tilize_in0_rewrite_in1_init_();
        load_in1(0);
        load_in0(0, 0);
        load_in0(0, 1);
        for (std::uint32_t k = 0; k < KT_DIM; k++)
        {
            // Hand-back j is of the tile that row j's first product released: the lead column's, the other's, ...
            for (std::uint32_t j = 0; j < hand_backs; j++)
            {
                _llk_unpack_matmul_tilize_in0_rewrite_in1_(bfd_in1, in1_tile(k, sweep_col(j * PASS_COLS)));
                if (j + 2 < in0_ahead_of_in1)
                {
                    load_in0(k, j + 2);
                }
            }
            if (k + 1 < KT_DIM)
            {
                load_in1(k + 1);
            }
            for (std::uint32_t m = in0_ahead_of_in1; m < PASS_ROWS + 2; m++)
            {
                load_in0(k, m);
            }
        }
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_matmul_reuse.h"
#include "llk_math_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t RT_DIM    = params.RT_DIM;
    const std::uint32_t KT_DIM    = params.KT_DIM;
    const std::uint32_t PASS_ROWS = params.PASS_ROWS;
#endif
    const std::uint32_t num_passes   = RT_DIM / PASS_ROWS;
    const std::uint32_t num_products = PASS_ROWS * PASS_COLS;

    set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();

    const DataFormat src_format = static_cast<DataFormat>(formats.math);
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);

    _llk_math_matmul_reuse_init_<(ckernel::MathFidelity)MATH_FIDELITY>(src_format, src_format);
#ifdef MATMUL_REWRITE_IN1_NEXT_TILE
    _llk_math_matmul_reuse_block_init_<is_fp32_dest_acc_en>();
    // The Dest section base, which these products do not write, at the section's first tile: where a K step starts.
    ckernel::math::_set_dst_write_addr_by_rows_(0 /*tile_index*/);
#endif
    for (std::uint32_t pass = 0; pass < num_passes; pass++)
    {
        for (std::uint32_t k = 0; k < KT_DIM; k++)
        {
            for (std::uint32_t q = 0; q < num_products; q++)
            {
                // A row's first product releases input 1 (SrcA), its second input 0 (SrcB), the K step's last both.
                const bool last               = q + 1 == num_products;
                const std::uint32_t clear_src = last ? p_setrwc::CLR_AB : (q % PASS_COLS != 0) ? p_setrwc::CLR_B : p_setrwc::CLR_A;
#ifdef MATMUL_REWRITE_IN1_NEXT_TILE
                _llk_math_matmul_reuse_next_tile_<(ckernel::MathFidelity)MATH_FIDELITY>(src_format, src_format, clear_src, last);
#else
                _llk_math_matmul_reuse_tile_(q, clear_src);
#endif
            }
        }
        _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_matmul.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t RT_DIM     = params.RT_DIM;
    const std::uint32_t num_faces  = params.num_faces;
    const Operand& buffer_Res      = params.buffer_Res;
    const std::uint32_t PASS_ROWS  = params.PASS_ROWS;
    const std::uint32_t SWEEP_LEAD = params.SWEEP_LEAD;
#endif
    const std::uint32_t num_passes   = RT_DIM / PASS_ROWS;
    const std::uint32_t num_products = PASS_ROWS * PASS_COLS;

    set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::tensor_shape_from_num_faces(FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    // The packer reads Dest from its first section on, whichever section the program before left it at.
    _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    // One tile a pack: the Dest tiles lie in the order of the products, not of the output.
    _llk_pack_matmul_init_(bfd_pack, 1 /*subblock_r_dim*/, 1 /*subblock_c_dim*/, 1 /*num_subblocks_c_dim*/);

    for (std::uint32_t pass = 0; pass < num_passes; pass++)
    {
        // Dest tile q: the output tile of the pass's row q / PASS_COLS and output column sweep_col(q) ^ SWEEP_LEAD.
        for (std::uint32_t q = 0; q < num_products; q++)
        {
            const std::uint32_t row = pass * PASS_ROWS + q / PASS_COLS;
            _llk_pack_matmul_(q, row * PASS_COLS + (sweep_col(q) ^ SWEEP_LEAD));
        }
        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif
