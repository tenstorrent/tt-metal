// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Matmul with input 0 tilized from row-major L1 (Quasar, experimental).
//
// Input 0 (A, RT_DIM x KT_DIM tiles) lies row-major in L1, input 1 (B, KT_DIM x CT_DIM tiles) tiled. UNPACKER1 tilizes
// each A tile into SrcB as it loads it (llk_unpack_matmul_tilize_in0.h), so A is never staged through Dest and the
// packer. Tile (r, k) of A starts IN0_COL0 + r * IN0_TILE_ROW_ROWS + k * IN0_K_STEP_ROWS rows one tile wide (32 datums)
// into A's buffer and its rows are IN0_ROW_PITCH_FACES face rows apart: a dense A has a pitch of 2 KT_DIM, but the pitch
// and the tile positions need not follow K, as in the conv2d windows this unpack reads. The products run one at a time over a Dest section's rows x CT_DIM
// tiles in a serpentine order, so consecutive products share one operand: the math releases only the source register the next product reloads
// (_llk_math_matmul_reuse_tile_: SrcA along a row, SrcB at a row change, both at the end of the K step), and every A
// tile is loaded at its L1 row.
// The output equals the ordinary matmul of A and B, so the golden is MatmulGolden.
//
// With MATMUL_TILIZE_IN0_BCAST_ROW a Dest section's accumulators do not start from zero: the first row of buffer C's
// tile c (C, 1 x CT_DIM tiles, tiled) is copied down every row of the section's tiles of output column c before its
// products, by the row broadcast that runs under the matmul's set-up (_llk_unpack_matmul_tilize_in0_load_bcast_row_
// and _llk_math_matmul_reuse_bcast_row_: one load of the tile for all of the column's tiles, and no matmul init after
// it). The output is then the matmul plus that row in every output row.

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

// Product p of a section's rt_block x ct_dim serpentine: row p / ct_dim, the columns forward on even rows and backward
// on odd ones, so product p + 1 shares input 0 (same row) or input 1 (same column, next row) with product p.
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
    const std::uint32_t CT_DIM = params.CT_DIM;
    const std::uint32_t RT_DIM = params.RT_DIM;
    const std::uint32_t KT_DIM = params.KT_DIM;
    const Operand& buffer_A    = params.buffer_A;
    const Operand& buffer_B    = params.buffer_B;
#ifdef MATMUL_TILIZE_IN0_BCAST_ROW
    const Operand& buffer_C = params.buffer_C;
#endif

    const std::uint32_t IN0_ROW_PITCH_FACES = params.IN0_ROW_PITCH_FACES;
    const std::uint32_t IN0_TILE_ROW_ROWS   = params.IN0_TILE_ROW_ROWS;
    const std::uint32_t IN0_K_STEP_ROWS     = params.IN0_K_STEP_ROWS;
    const std::uint32_t IN0_COL0            = params.IN0_COL0;
#endif
    const std::uint32_t rt_block   = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks = RT_DIM / rt_block;

    set_ttsync_enables<TRACK_ALL>(ckernel::TRISC_ID);

    // Matmul flips the unpacker roles: input 0 (A) goes through UNPACKER1 into SrcB, input 1 (B) through UNPACKER0 into
    // SrcA. A's descriptor carries the 32x32 tile shape of the tiles the tilize produces.
    const ckernel::TensorShape shape = ckernel::tensor_shape_from_num_faces(FACE_R_DIM, 4 /*num_faces*/);
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
    constexpr std::uint8_t bfd_in0 = ckernel::trisc::BFD_ID_UNP1;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
    constexpr std::uint8_t bfd_in1 = ckernel::trisc::BFD_ID_UNP0;
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst));
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_B_dst));

#ifdef MATMUL_TILIZE_IN0_BCAST_ROW
    // C on a buffer descriptor of its own beside A's: neither is programmed again between the sections.
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1_ALT>(shape, L1_ADDRESS(buffer_C[0]), formats.unpack_A_src);
    constexpr std::uint8_t bfd_rows = ckernel::trisc::BFD_ID_UNP1_ALT;
#endif

    _llk_unpack_matmul_tilize_in0_init_(shape, shape, IN0_ROW_PITCH_FACES);

    const std::uint32_t num_products = rt_block * CT_DIM;
    for (std::uint32_t block = 0; block < num_blocks; block++)
    {
        const std::uint32_t r0 = block * rt_block;
#ifdef MATMUL_TILIZE_IN0_BCAST_ROW
        // The section's rows: UNPACKER1 reads C's tiles through its second buffer descriptor, one load an output
        // column, then A again through its first.
        for (std::uint32_t c = 0; c < CT_DIM; c++)
        {
            _llk_unpack_matmul_tilize_in0_load_bcast_row_<is_fp32_dest_acc_en>(bfd_rows, c);
        }
        _llk_unpack_matmul_tilize_in0_bcast_row_done_();
#endif
        for (std::uint32_t k = 0; k < KT_DIM; k++)
        {
            for (std::uint32_t p = 0; p < num_products; p++)
            {
                const std::uint32_t r = p / CT_DIM;
                const bool new_row    = p % CT_DIM == 0;
                if (p == 0 || !new_row)
                {
                    _llk_unpack_matmul_tilize_in0_load_in1_(bfd_in1, k * CT_DIM + snake_col(p, CT_DIM));
                }
                if (new_row)
                {
                    _llk_unpack_matmul_tilize_in0_load_in0_(shape, bfd_in0, IN0_COL0 + (r0 + r) * IN0_TILE_ROW_ROWS + k * IN0_K_STEP_ROWS);
                }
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
    const std::uint32_t CT_DIM = params.CT_DIM;
    const std::uint32_t RT_DIM = params.RT_DIM;
    const std::uint32_t KT_DIM = params.KT_DIM;
#endif
    const std::uint32_t rt_block   = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks = RT_DIM / rt_block;

    set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();

    const DataFormat src_format = static_cast<DataFormat>(formats.math);
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);

    _llk_math_matmul_reuse_init_<(ckernel::MathFidelity)MATH_FIDELITY>(src_format, src_format);
#ifdef MATMUL_TILIZE_IN0_BCAST_ROW
    _llk_math_matmul_reuse_bcast_row_init_<is_fp32_dest_acc_en>();
#endif
    const std::uint32_t num_products = rt_block * CT_DIM;
    for (std::uint32_t block = 0; block < num_blocks; block++)
    {
#ifdef MATMUL_TILIZE_IN0_BCAST_ROW
        // C's row of output column c into the section's tiles of that column: c, c + CT_DIM, ...
        for (std::uint32_t c = 0; c < CT_DIM; c++)
        {
            _llk_math_matmul_reuse_bcast_row_<is_fp32_dest_acc_en>(c, CT_DIM, rt_block);
        }
#endif
        for (std::uint32_t k = 0; k < KT_DIM; k++)
        {
            for (std::uint32_t p = 0; p < num_products; p++)
            {
                // Release what product p + 1 reloads: input 0 (SrcB) when it starts a row, else input 1 (SrcA).
                const std::uint32_t clear_src = (p + 1 == num_products) ? p_setrwc::CLR_AB : ((p + 1) % CT_DIM == 0) ? p_setrwc::CLR_B : p_setrwc::CLR_A;
                _llk_math_matmul_reuse_tile_((p / CT_DIM) * CT_DIM + snake_col(p, CT_DIM), clear_src);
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
    const std::uint32_t CT_DIM    = params.CT_DIM;
    const std::uint32_t RT_DIM    = params.RT_DIM;
    const std::uint32_t num_faces = params.num_faces;
    const Operand& buffer_Res     = params.buffer_Res;
#endif
    const std::uint32_t rt_block   = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks = RT_DIM / rt_block;

    set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::tensor_shape_from_num_faces(FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    // The packer reads Dest from its first section on, whichever section the program before left it at.
    _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    _llk_pack_matmul_init_(bfd_pack, rt_block, CT_DIM, 1 /*num_subblocks_c_dim*/);

    for (std::uint32_t block = 0; block < num_blocks; block++)
    {
        _llk_pack_matmul_(0 /*start_math_dest_tile_idx*/, block * rt_block * CT_DIM /*start_l1_tile_idx*/);
        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif
