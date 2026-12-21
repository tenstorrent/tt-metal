// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Row broadcast by two rows into the accumulators of a matmul (Quasar, experimental).
//
// The matmul of matmul_tilize_in0_quasar_test.cpp: input 0 (A, RT_DIM x KT_DIM tiles) row-major in L1 and tilized by
// UNPACKER1 as it loads a tile, input 1 (B, KT_DIM x CT_DIM tiles) tiled. Its accumulators are taken in BLOCKS, as the
// conv2d codegen kernels take them: a block is BLOCK_ROWS output tile-rows by two output columns in consecutive Dest
// tiles, in the order of a K step's products. Dest tile q of a block is of its tile-row q / 2 and of the column
// column_of(q) of its two, counted from the block's lead column: lead, other, other, lead, ... Consecutive products
// then share one operand, and each runs into the Dest tile the one before it left the Dest counter at
// (_llk_math_matmul_reuse_next_tile_).
//
// Every accumulator starts from a row of buffer C, its output column's, copied down its 32 rows. ONE load puts the rows
// of a block's two columns into SrcB, the lead column's into row 0: the first rows of two tiles of C
// (_llk_unpack_matmul_tilize_in0_load_bcast_rows_), or four rows of one face of one tile that holds the two rows packed
// (_llk_unpack_matmul_tilize_in0_load_packed_bcast_rows_). The math thread copies either row into each Dest tile of the
// block, in the tiles' order (_llk_math_matmul_reuse_bcast_rows_tile_). The output is the matmul plus the rows.
//
// BLOCK_AT is the form of the row broadcast and of the blocks:
//   0: a block is the first tiles of a Dest section: _llk_math_matmul_reuse_bcast_rows_start_ and _done_ point the Dest
//      counter there, and the section base moves from half to half of Dest. A section's last product closes as any
//      other, which leaves the counter behind the block: the next section's start takes it back.
//   1: a block starts at any Dest tile, where _llk_math_matmul_reuse_block_at_ points the counter:
//      _llk_math_matmul_reuse_bcast_rows_wait_ leaves it there and _done_at_ takes it back for the products. A Dest
//      section holds SECTION_BLOCKS blocks, each with a load of its own. The section base stays at Dest row 0: the
//      sections are the halves of Dest in turn, handed over without the base (_llk_math_dest_section_post_).
//
// C holds two tiles a block. Block b's rows are the first rows of its tiles (tile 2 b + d for its column d) or, where
// bit b % 2 of PACKED_BLOCKS is set, lie packed in its second tile: column d's row as rows r and r + 1 of face
// (PACKED_FACE + b) % 4, r = (PACKED_ROW + 4 b) % 13 + 2 d. Odd blocks lead with their second column. With ROWS_IN1 those
// tiles lie behind B's in B's buffer and the loads name input 1's buffer descriptor; buffer C then holds other values.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr std::uint32_t BLOCK_COLS = 2; // a block's output columns: one load holds a row for each

// Rows packed in a tile of C: a row is two rows of a face, and a block's second column's two follow its first's.
constexpr std::uint32_t PACKED_ROW_HALVES = 2;
constexpr std::uint32_t PACKED_BLOCK_ROWS = PACKED_ROW_HALVES * BLOCK_COLS;
constexpr std::uint32_t PACKED_ROW_STARTS = ckernel::FACE_R_DIM - PACKED_BLOCK_ROWS + 1; // the rows a block's can start at

// The column, of a block's two from its lead one, of the accumulator at the block's Dest tile q. It is also the row of
// SrcB that the tile starts from.
constexpr std::uint32_t column_of(const std::uint32_t q)
{
    return (q ^ (q >> 1)) & 1;
}

// Block b of the walk: the blocks go row group after row group and of a row group column pair after column pair.
struct Block
{
    std::uint32_t row0;    // its first output tile-row
    std::uint32_t col0;    // its first output column
    std::uint32_t lead;    // the column, of its two, of its first Dest tile
    std::uint32_t section; // its Dest section
    std::uint32_t first;   // its first Dest tile in the section

    Block(const std::uint32_t b, const std::uint32_t ct_dim, const std::uint32_t block_rows, const std::uint32_t section_blocks)
    {
        const std::uint32_t pairs = ct_dim / BLOCK_COLS;
        row0                      = (b / pairs) * block_rows;
        col0                      = (b % pairs) * BLOCK_COLS;
        lead                      = b % 2;
        section                   = b / section_blocks;
        first                     = (b % section_blocks) * block_rows * BLOCK_COLS;
    }

    // The output column of the accumulator at the block's Dest tile q.
    std::uint32_t col(const std::uint32_t q) const
    {
        return col0 + (column_of(q) ^ lead);
    }
};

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
    const std::uint32_t CT_DIM = params.CT_DIM;
    const std::uint32_t RT_DIM = params.RT_DIM;
    const std::uint32_t KT_DIM = params.KT_DIM;
    const Operand& buffer_A    = params.buffer_A;
    const Operand& buffer_B    = params.buffer_B;
    const Operand& buffer_C    = params.buffer_C;

    const std::uint32_t BLOCK_ROWS     = params.BLOCK_ROWS;
    const std::uint32_t SECTION_BLOCKS = params.SECTION_BLOCKS;
    const std::uint32_t PACKED_BLOCKS  = params.PACKED_BLOCKS;
    const std::uint32_t PACKED_FACE    = params.PACKED_FACE;
    const std::uint32_t PACKED_ROW     = params.PACKED_ROW;
    const std::uint32_t ROWS_IN1       = params.ROWS_IN1;
#endif
    const std::uint32_t block_tiles = BLOCK_ROWS * BLOCK_COLS;
    const std::uint32_t num_blocks  = (RT_DIM / BLOCK_ROWS) * (CT_DIM / BLOCK_COLS);

    set_ttsync_enables<TRACK_ALL>(ckernel::TRISC_ID);

    // Matmul flips the unpacker roles: input 0 (A) goes through UNPACKER1 into SrcB, input 1 (B) through UNPACKER0 into
    // SrcA. C is on UNPACKER1's second buffer descriptor: no descriptor is programmed again between the blocks.
    const ckernel::TensorShape shape = ckernel::tensor_shape_from_num_faces(FACE_R_DIM, 4 /*num_faces*/);
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
    constexpr std::uint8_t bfd_in0 = ckernel::trisc::BFD_ID_UNP1;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
    constexpr std::uint8_t bfd_in1 = ckernel::trisc::BFD_ID_UNP0;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1_ALT>(shape, L1_ADDRESS(buffer_C[0]), formats.unpack_A_src);
    // The rows' tiles: buffer C or, behind B's tiles, input 1's buffer. UNPACKER1 loads them through either descriptor.
    const std::uint32_t bfd_rows   = ROWS_IN1 ? bfd_in1 : ckernel::trisc::BFD_ID_UNP1_ALT;
    const std::uint32_t rows_tile0 = ROWS_IN1 ? KT_DIM * CT_DIM : 0;
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst));
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_B_dst));

    // A is dense: its rows are KT_DIM tiles wide, two face rows a tile.
    _llk_unpack_matmul_tilize_in0_init_(shape, shape, KT_DIM * shape.num_faces_c_dim);

    for (std::uint32_t b = 0; b < num_blocks; b++)
    {
        const Block block(b, CT_DIM, BLOCK_ROWS, SECTION_BLOCKS);
        const std::uint32_t tile0 = rows_tile0 + b * BLOCK_COLS; // the first of the block's two tiles
        // The block's two rows in one load, the lead column's first.
        if ((PACKED_BLOCKS >> (b % 2)) & 1)
        {
            const std::uint32_t row = (PACKED_ROW + PACKED_BLOCK_ROWS * b) % PACKED_ROW_STARTS;
            _llk_unpack_matmul_tilize_in0_load_packed_bcast_rows_<is_fp32_dest_acc_en>(
                bfd_rows,
                tile0 + 1,
                (PACKED_FACE + b) % ckernel::trisc::NUM_FACES,
                row + PACKED_ROW_HALVES * block.lead,
                row + PACKED_ROW_HALVES * (block.lead ^ 1));
        }
        else
        {
            _llk_unpack_matmul_tilize_in0_load_bcast_rows_<is_fp32_dest_acc_en>(bfd_rows, tile0 + block.lead, tile0 + (block.lead ^ 1));
        }
        _llk_unpack_matmul_tilize_in0_bcast_row_done_();

        for (std::uint32_t k = 0; k < KT_DIM; k++)
        {
            for (std::uint32_t q = 0; q < block_tiles; q++)
            {
                // A tile-row's two products share its A tile; the product after them shares their second B tile.
                const bool new_row = q % BLOCK_COLS == 0;
                if (q == 0 || !new_row)
                {
                    _llk_unpack_matmul_tilize_in0_load_in1_(bfd_in1, k * CT_DIM + block.col(q));
                }
                if (new_row)
                {
                    _llk_unpack_matmul_tilize_in0_load_in0_(shape, bfd_in0, (block.row0 + q / BLOCK_COLS) * TILE_R_DIM * KT_DIM + k);
                }
            }
        }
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
    const std::uint32_t CT_DIM = params.CT_DIM;
    const std::uint32_t RT_DIM = params.RT_DIM;
    const std::uint32_t KT_DIM = params.KT_DIM;

    const std::uint32_t BLOCK_ROWS     = params.BLOCK_ROWS;
    const std::uint32_t SECTION_BLOCKS = params.SECTION_BLOCKS;
    const std::uint32_t BLOCK_AT       = params.BLOCK_AT;
#endif
    const std::uint32_t block_tiles   = BLOCK_ROWS * BLOCK_COLS;
    const std::uint32_t num_blocks    = (RT_DIM / BLOCK_ROWS) * (CT_DIM / BLOCK_COLS);
    constexpr std::uint32_t tile_rows = ckernel::trisc::NUM_FACES * FACE_R_DIM; // Dest rows of a tile

    const DataFormat src_format = static_cast<DataFormat>(formats.math);
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);
    _llk_math_pack_sync_init_<dest_sync>();

    _llk_math_matmul_reuse_init_<(ckernel::MathFidelity)MATH_FIDELITY>(src_format, src_format);
    if (BLOCK_AT)
    {
        _llk_math_matmul_reuse_block_rel_init_<is_fp32_dest_acc_en>(block_tiles);
    }
    else
    {
        _llk_math_matmul_reuse_block_init_<is_fp32_dest_acc_en>();
    }
    _llk_math_matmul_reuse_bcast_rows_init_<is_fp32_dest_acc_en>();

    for (std::uint32_t b = 0; b < num_blocks; b++)
    {
        const Block block(b, CT_DIM, BLOCK_ROWS, SECTION_BLOCKS);
        const std::uint32_t dest_row = (block.section % 2) * ckernel::trisc::DEST_REGISTER_HALF_SIZE + block.first * tile_rows;

        // The Dest section, and the wait for the block's rows in SrcB.
        if (BLOCK_AT)
        {
            _llk_math_matmul_reuse_block_at_(dest_row);
            if (block.first == 0)
            {
                if (block.section != 0)
                {
                    _llk_math_dest_section_post_<true /*DRAIN*/>();
                }
                _llk_math_wait_for_dest_available_();
            }
            _llk_math_matmul_reuse_bcast_rows_wait_<is_fp32_dest_acc_en>();
        }
        else
        {
            _llk_math_wait_for_dest_available_();
            _llk_math_matmul_reuse_bcast_rows_start_<is_fp32_dest_acc_en>();
        }

        // Each Dest tile of the block starts from the row of its column: SrcB row 0 is the lead column's.
        for (std::uint32_t q = 0; q < block_tiles; q++)
        {
            if (column_of(q) == 0)
            {
                _llk_math_matmul_reuse_bcast_rows_tile_<is_fp32_dest_acc_en, 0>();
            }
            else
            {
                _llk_math_matmul_reuse_bcast_rows_tile_<is_fp32_dest_acc_en, 1>();
            }
        }

        if (BLOCK_AT)
        {
            _llk_math_matmul_reuse_bcast_rows_done_at_<is_fp32_dest_acc_en>(dest_row);
        }
        else
        {
            _llk_math_matmul_reuse_bcast_rows_done_<is_fp32_dest_acc_en>();
        }

        for (std::uint32_t k = 0; k < KT_DIM; k++)
        {
            for (std::uint32_t q = 0; q < block_tiles; q++)
            {
                // Release what the next product reloads: input 1 (SrcA) behind a tile-row's first product, input 0
                // (SrcB) behind its second, both at the end of the K step.
                const bool last               = q + 1 == block_tiles;
                const std::uint32_t clear_src = last ? p_setrwc::CLR_AB : (q % BLOCK_COLS == 0) ? p_setrwc::CLR_A : p_setrwc::CLR_B;
                // The K step's last product takes the Dest counter back to the block's first tile. Without BLOCK_AT
                // the section's last one does not: the next section's start has to.
                const bool block_done = last && (BLOCK_AT || k + 1 != KT_DIM);
                _llk_math_matmul_reuse_next_tile_<(ckernel::MathFidelity)MATH_FIDELITY>(src_format, src_format, clear_src, block_done);
            }
        }

        if (!BLOCK_AT)
        {
            _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
    }
    if (BLOCK_AT)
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
    const std::uint32_t CT_DIM    = params.CT_DIM;
    const std::uint32_t RT_DIM    = params.RT_DIM;
    const std::uint32_t num_faces = params.num_faces;
    const Operand& buffer_Res     = params.buffer_Res;

    const std::uint32_t BLOCK_ROWS     = params.BLOCK_ROWS;
    const std::uint32_t SECTION_BLOCKS = params.SECTION_BLOCKS;
#endif
    const std::uint32_t block_tiles = BLOCK_ROWS * BLOCK_COLS;
    const std::uint32_t num_blocks  = (RT_DIM / BLOCK_ROWS) * (CT_DIM / BLOCK_COLS);

    const ckernel::TensorShape shape = ckernel::tensor_shape_from_num_faces(FACE_R_DIM, num_faces);
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    _llk_pack_init_(bfd_pack, shape, 1 /*num_tiles*/);
    _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();

    for (std::uint32_t b = 0; b < num_blocks; b++)
    {
        const Block block(b, CT_DIM, BLOCK_ROWS, SECTION_BLOCKS);
        if (block.first == 0)
        {
            _llk_packer_wait_for_math_done_();
        }
        // The packer's Dest tiles count from its half of Dest: the block's tile q is output tile (its tile-row, col(q)).
        for (std::uint32_t q = 0; q < block_tiles; q++)
        {
            _llk_pack_(block.first + q, (block.row0 + q / BLOCK_COLS) * CT_DIM + block.col(q), shape);
        }
        if ((b + 1) % SECTION_BLOCKS == 0)
        {
            _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
        }
    }
}

#endif
