// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Matmul by blocks of products with no Dest address written between two of them (Quasar, experimental).
//
// Input 0 (A, row-major in L1) and input 1 (B, KT_DIM x CT_DIM tiles, tiled) are loaded as in
// matmul_tilize_in0_quasar_test.cpp: UNPACKER1 tilizes A's tiles into SrcB, and an operand is loaded when it changes.
//
// The output's tile-rows are computed in NUM_SECTIONS Dest sections, section s the next BLOCK_ROWS[s % 2] of them: with
// dest_sync Half the halves of Dest in turn, with Full the whole of Dest each. A section's accumulators are a BLOCK:
// its rows x CT_DIM output tiles in consecutive Dest tiles, from Dest tile BLOCK_FIRST_TILE[s % 2] of the section on,
// in the order of a serpentine over them (snake_col). For each K tile the math thread runs the block's products in
// that order with _llk_math_matmul_reuse_next_tile_, each into the Dest tile the one before left the Dest counter at;
// a product's closing instruction releases the source register(s) the next product reloads.
//
// BLOCK_ADDRESSING is how the Dest counter comes back to a block's first tile and how a section is handed to the pack
// thread:
//   AT_SECTION_BASE: _llk_math_matmul_reuse_block_init_. A K tile's last product closes the block, which clears the
//     counter, so a block starts at its section's first tile. _llk_math_dest_section_done_ hands the section over and,
//     with dest_sync Half, moves the Dest section base to the other half.
//   AT_DEST_ROW: _llk_math_matmul_reuse_block_rel_init_, once, for blocks of MODIFIER_TILES tiles. The Dest section
//     base stays at Dest's first row and _llk_math_matmul_reuse_block_at_ points the counter at a block, wherever its
//     section lies. A block of MODIFIER_TILES tiles closes with its K tile's last product; one of another size ends as
//     any tile does and the counter is pointed at it again after every K tile. _llk_math_dest_section_post_<true>
//     hands a section over (with dest_sync Full no section base moves, and it does what _llk_math_dest_section_done_
//     does).
//   AT_DEST_ROW_REPROGRAMMED: as AT_DEST_ROW, but the modifier is programmed again ahead of every section after the
//     first, for that section's block, so every block closes. That call waits for the products issued before it, and
//     the hand-over behind it takes no wait of its own: _llk_math_dest_section_post_<false>.
//
// The pack thread packs a block's tiles one at a time into their output tiles. The output equals the ordinary matmul
// of A and B, so the golden is MatmulGolden.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

// The values of BLOCK_ADDRESSING, as test_matmul_block_walk_quasar.py passes them.
constexpr std::uint32_t AT_SECTION_BASE          = 0;
constexpr std::uint32_t AT_DEST_ROW              = 1;
constexpr std::uint32_t AT_DEST_ROW_REPROGRAMMED = 2;

// Output column of a block's tile p, which is of the block's row p / ct_dim: the columns run forward on even rows and
// backward on odd ones, so product p + 1 shares input 0 (same row) or input 1 (same column, next row) with product p.
inline std::uint32_t snake_col(const std::uint32_t p, const std::uint32_t ct_dim)
{
    const std::uint32_t row = p / ct_dim;
    const std::uint32_t col = p % ct_dim;
    return (row % 2 == 0) ? col : ct_dim - 1 - col;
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
    const std::uint32_t CT_DIM       = params.CT_DIM;
    const std::uint32_t KT_DIM       = params.KT_DIM;
    const std::uint32_t NUM_SECTIONS = params.NUM_SECTIONS;
    const auto& BLOCK_ROWS           = params.BLOCK_ROWS;
    const Operand& buffer_A          = params.buffer_A;
    const Operand& buffer_B          = params.buffer_B;
#endif

    set_ttsync_enables<TRACK_ALL>(ckernel::TRISC_ID);

    // Matmul flips the unpacker roles: input 0 (A) goes through UNPACKER1 into SrcB, input 1 (B) through UNPACKER0 into
    // SrcA.
    constexpr ckernel::TensorShape shape = ckernel::DEFAULT_TENSOR_SHAPE;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
    constexpr std::uint8_t bfd_in0 = ckernel::trisc::BFD_ID_UNP1;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
    constexpr std::uint8_t bfd_in1 = ckernel::trisc::BFD_ID_UNP0;
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst));
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_B_dst));

    // A's rows are KT_DIM tiles wide, so its tile (r, k) starts r * in0_tile_row_rows + k rows one tile wide in.
    const std::uint32_t in0_tile_row_rows = KT_DIM * TILE_R_DIM;
    _llk_unpack_matmul_tilize_in0_init_(shape, shape, KT_DIM * shape.num_faces_c_dim);

    std::uint32_t r0 = 0; // the section's first tile-row of the output
    for (std::uint32_t section = 0; section < NUM_SECTIONS; section++)
    {
        const std::uint32_t rows         = BLOCK_ROWS[section % 2];
        const std::uint32_t num_products = rows * CT_DIM;
        for (std::uint32_t k = 0; k < KT_DIM; k++)
        {
            for (std::uint32_t p = 0; p < num_products; p++)
            {
                // What the product before p released: input 1 along a row, input 0 at a row change, both ahead of a K
                // tile's first product.
                const bool new_row = p % CT_DIM == 0;
                if (p == 0 || !new_row)
                {
                    _llk_unpack_matmul_tilize_in0_load_in1_(bfd_in1, k * CT_DIM + snake_col(p, CT_DIM));
                }
                if (new_row)
                {
                    _llk_unpack_matmul_tilize_in0_load_in0_(shape, bfd_in0, (r0 + p / CT_DIM) * in0_tile_row_rows + k);
                }
            }
        }
        r0 += rows;
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_dest_section_post.h"
#include "experimental/llk_math_matmul_reuse.h"
#include "llk_math_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CT_DIM           = params.CT_DIM;
    const std::uint32_t KT_DIM           = params.KT_DIM;
    const std::uint32_t BLOCK_ADDRESSING = params.BLOCK_ADDRESSING;
    const std::uint32_t MODIFIER_TILES   = params.MODIFIER_TILES;
    const std::uint32_t NUM_SECTIONS     = params.NUM_SECTIONS;
    const auto& BLOCK_ROWS               = params.BLOCK_ROWS;
    const auto& BLOCK_FIRST_TILE         = params.BLOCK_FIRST_TILE;
#endif
    constexpr std::uint32_t tile_rows = ckernel::trisc::NUM_FACES * ckernel::trisc::FACE_R_DIM;
    const bool at_dest_row            = BLOCK_ADDRESSING != AT_SECTION_BASE;
    const bool reprogrammed           = BLOCK_ADDRESSING == AT_DEST_ROW_REPROGRAMMED;

    const DataFormat src_format = static_cast<DataFormat>(formats.math);
    _llk_math_pack_sync_init_<dest_sync>();
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);

    _llk_math_matmul_reuse_init_<MATH_FIDELITY>(src_format, src_format);
    if (at_dest_row)
    {
        _llk_math_matmul_reuse_block_rel_init_<is_fp32_dest_acc_en>(MODIFIER_TILES);
    }
    else
    {
        _llk_math_matmul_reuse_block_init_<is_fp32_dest_acc_en>();
    }

    for (std::uint32_t section = 0; section < NUM_SECTIONS; section++)
    {
        const std::uint32_t num_products = BLOCK_ROWS[section % 2] * CT_DIM;
        // Whether a K tile's last product takes the Dest counter back to the block's first tile.
        const bool closes = !at_dest_row || reprogrammed || num_products == MODIFIER_TILES;
        // Dest row of the block's first tile, from Dest's first row on: the sections of dest_sync Half are Dest's
        // halves in turn.
        const std::uint32_t section_row = (dest_sync == ckernel::DstSync::SyncHalf) ? (section % 2) * ckernel::trisc::DEST_REGISTER_HALF_SIZE : 0;
        const std::uint32_t dest_row    = section_row + BLOCK_FIRST_TILE[section % 2] * tile_rows;

        if (at_dest_row)
        {
            if (reprogrammed && section != 0)
            {
                _llk_math_matmul_reuse_block_rel_init_<is_fp32_dest_acc_en>(num_products);
            }
            _llk_math_matmul_reuse_block_at_(dest_row);
            // The section before is handed over ahead of the wait for this one. Behind the modifier's programming,
            // which waits for that section's products, the post takes no wait of its own.
            if (section != 0)
            {
                if (reprogrammed)
                {
                    _llk_math_dest_section_post_<false /*DRAIN*/>();
                }
                else
                {
                    _llk_math_dest_section_post_<true /*DRAIN*/>();
                }
            }
        }
        _llk_math_wait_for_dest_available_();

        for (std::uint32_t k = 0; k < KT_DIM; k++)
        {
            for (std::uint32_t p = 0; p < num_products; p++)
            {
                // Release what product p + 1 reloads: input 0 (SrcB) when it starts a row, else input 1 (SrcA).
                const bool last               = p + 1 == num_products;
                const std::uint32_t clear_src = last ? p_setrwc::CLR_AB : ((p + 1) % CT_DIM == 0) ? p_setrwc::CLR_B : p_setrwc::CLR_A;
                _llk_math_matmul_reuse_next_tile_<MATH_FIDELITY>(src_format, src_format, clear_src, last && closes /*block_done*/);
            }
            if (!closes)
            {
                _llk_math_matmul_reuse_block_at_(dest_row);
            }
        }

        if (!at_dest_row)
        {
            _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
    }
    // The last section: nothing behind its products waits for the math unit.
    if (at_dest_row && NUM_SECTIONS != 0)
    {
        _llk_math_dest_section_post_<true /*DRAIN*/>();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CT_DIM       = params.CT_DIM;
    const std::uint32_t NUM_SECTIONS = params.NUM_SECTIONS;
    const auto& BLOCK_ROWS           = params.BLOCK_ROWS;
    const auto& BLOCK_FIRST_TILE     = params.BLOCK_FIRST_TILE;
    const Operand& buffer_Res        = params.buffer_Res;
#endif

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(ckernel::DEFAULT_TENSOR_SHAPE, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE);
    _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();

    std::uint32_t r0 = 0; // the section's first tile-row of the output
    for (std::uint32_t section = 0; section < NUM_SECTIONS; section++)
    {
        const std::uint32_t rows       = BLOCK_ROWS[section % 2];
        const std::uint32_t first_tile = BLOCK_FIRST_TILE[section % 2];
        _llk_packer_wait_for_math_done_();
        for (std::uint32_t p = 0; p < rows * CT_DIM; p++)
        {
            _llk_pack_(first_tile + p, (r0 + p / CT_DIM) * CT_DIM + snake_col(p, CT_DIM), ckernel::DEFAULT_TENSOR_SHAPE);
        }
        _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
        r0 += rows;
    }
}

#endif
