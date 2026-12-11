// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Matmul with input 0 tilized from row-major L1 (Quasar, experimental).
//
// Input 0 (A, RT_DIM x KT_DIM tiles) lies row-major in L1, input 1 (B, KT_DIM x CT_DIM tiles) tiled. UNPACKER1 tilizes
// each A tile into SrcB as it loads it (llk_unpack_matmul_tilize_in0.h), so A is never staged through Dest and the
// packer. MATMUL_TILIZE_IN0_WALK picks how the products are issued:
//   * Block: one [1, CT_DIM] block a K step, the unpack MOP of _llk_unpack_matmul_tilize_in0_block_ with the ordinary
//     matmul math (_llk_math_matmul_block_). One output tile-row a Dest section.
//   * Snake / SnakeZ: one product at a time over a Dest section's rows x CT_DIM tiles in a serpentine order, so
//     consecutive products share one operand: the math releases only the source register the next product reloads
//     (_llk_math_matmul_reuse_tile_: SrcA along a row, SrcB at a row change, both at the end of the K step). Snake
//     loads every A tile at its L1 row; SnakeZ sets the K step's first row once and steps UNPACKER1's Z counter one
//     tile-row of A a load, rewinding after the section's last row.
// The output equals the ordinary matmul of A and B, so the golden is MatmulGolden.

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

// MATMUL_TILIZE_IN0_WALK values.
constexpr std::uint32_t WALK_BLOCK   = 0;
constexpr std::uint32_t WALK_SNAKE   = 1;
constexpr std::uint32_t WALK_SNAKE_Z = 2;

// Output tile-rows a Dest section: the block walk writes Dest from tile 0 for every block, so one row a section.
template <std::uint32_t WALK, ckernel::DstSync DST_SYNC, bool EN_32BIT_DEST>
inline std::uint32_t walk_rows_per_dest_section(const std::uint32_t rt_dim, const std::uint32_t ct_dim)
{
    if constexpr (WALK == WALK_BLOCK)
    {
        return 1;
    }
    return matmul_rows_per_dest_section<DST_SYNC, EN_32BIT_DEST>(rt_dim, ct_dim);
}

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
#include "llk_unpack_tilize.h"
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
#endif
    const std::uint32_t rt_block   = walk_rows_per_dest_section<MATMUL_TILIZE_IN0_WALK, dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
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

    // A row of A is KT_DIM tiles wide: 2 KT_DIM face rows apart in L1. Positions are in L1 rows one tile wide: tile
    // (r, k) of A starts at row r * rows_per_tile_row + k.
    const std::uint32_t row_pitch_faces   = KT_DIM * shape.num_faces_c_dim;
    const std::uint32_t tile_rows         = shape.num_faces_r_dim * shape.face_r_dim;
    const std::uint32_t rows_per_tile_row = tile_rows * KT_DIM;
    // SnakeZ steps one tile-row of A a load: tile_rows rows of A, in face rows.
    const std::uint32_t z_stride_faces = (MATMUL_TILIZE_IN0_WALK == WALK_SNAKE_Z) ? tile_rows * row_pitch_faces : shape.num_faces_c_dim;
    _llk_unpack_matmul_tilize_in0_init_(shape, row_pitch_faces, z_stride_faces);

    if constexpr (MATMUL_TILIZE_IN0_WALK == WALK_BLOCK)
    {
        _llk_unpack_matmul_tilize_in0_mop_config_(bfd_in0, bfd_in1, CT_DIM);
        for (std::uint32_t r = 0; r < RT_DIM; r++)
        {
            for (std::uint32_t k = 0; k < KT_DIM; k++)
            {
                _llk_unpack_matmul_tilize_in0_block_(shape, r * rows_per_tile_row + k, k * CT_DIM);
            }
        }
        return;
    }

    const std::uint32_t num_products = rt_block * CT_DIM;
    for (std::uint32_t block = 0; block < num_blocks; block++)
    {
        const std::uint32_t r0 = block * rt_block;
        for (std::uint32_t k = 0; k < KT_DIM; k++)
        {
            if constexpr (MATMUL_TILIZE_IN0_WALK == WALK_SNAKE_Z)
            {
                // UNPACKER1's Z counter is zero here: after the init, or rewound by the last K step's last load.
                _llk_unpack_tilize_set_src_offset_<ckernel::p_unpacr::UNP_B>(shape, r0 * rows_per_tile_row + k);
            }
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
                    if constexpr (MATMUL_TILIZE_IN0_WALK == WALK_SNAKE_Z)
                    {
                        _llk_unpack_matmul_tilize_in0_load_in0_z_(bfd_in0, r + 1 == rt_block /*rewind*/);
                    }
                    else
                    {
                        _llk_unpack_matmul_tilize_in0_load_in0_(shape, bfd_in0, (r0 + r) * rows_per_tile_row + k);
                    }
                }
            }
        }
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_matmul_reuse.h"
#include "llk_math_common.h"
#include "llk_math_matmul.h"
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
    const std::uint32_t rt_block   = walk_rows_per_dest_section<MATMUL_TILIZE_IN0_WALK, dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks = RT_DIM / rt_block;

    set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();

    const DataFormat src_format = static_cast<DataFormat>(formats.math);
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);

    if constexpr (MATMUL_TILIZE_IN0_WALK == WALK_BLOCK)
    {
        _llk_math_matmul_init_<(ckernel::MathFidelity)MATH_FIDELITY>(src_format, src_format, CT_DIM, 1 /*rt_dim*/);
        for (std::uint32_t block = 0; block < num_blocks; block++)
        {
            for (std::uint32_t k = 0; k < KT_DIM; k++)
            {
                _llk_math_matmul_block_(CT_DIM, 1 /*rt_dim*/);
            }
            _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
        }
        return;
    }

    _llk_math_matmul_reuse_init_<(ckernel::MathFidelity)MATH_FIDELITY>(src_format, src_format);
    const std::uint32_t num_products = rt_block * CT_DIM;
    for (std::uint32_t block = 0; block < num_blocks; block++)
    {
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
    const std::uint32_t rt_block   = walk_rows_per_dest_section<MATMUL_TILIZE_IN0_WALK, dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t num_blocks = RT_DIM / rt_block;

    set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::tensor_shape_from_num_faces(FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    _llk_pack_matmul_init_(bfd_pack, rt_block, CT_DIM, 1 /*num_subblocks_c_dim*/);

    for (std::uint32_t block = 0; block < num_blocks; block++)
    {
        _llk_pack_matmul_(0 /*start_math_dest_tile_idx*/, block * rt_block * CT_DIM /*start_l1_tile_idx*/);
        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif
