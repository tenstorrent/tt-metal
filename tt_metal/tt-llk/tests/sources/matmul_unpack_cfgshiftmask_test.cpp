// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;
    const std::uint32_t CT_DIM             = params.CT_DIM;
    const std::uint32_t RT_DIM             = params.RT_DIM;
    const std::uint32_t KT_DIM             = params.KT_DIM;
    const Operand& buffer_A                = params.buffer_A;
    const Operand& buffer_B                = params.buffer_B;
#endif

    constexpr ckernel::TensorShape in0_tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
    constexpr ckernel::TensorShape in1_tensor_shape = ckernel::tensor_shape_from_tile_dims(in1_tile_r_dim, in1_tile_c_dim);

    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src,
        formats.unpack_B_src,
        formats.unpack_A_dst,
        formats.unpack_B_dst,
        in1_tensor_shape,
        in0_tensor_shape,
        TILE_SIZE_UNPACK_B,
        TILE_SIZE_UNPACK_B);
    _llk_unpack_AB_matmul_init_<KERNEL_BROADCAST_A, KERNEL_BROADCAST_B, dest_sync>(
        0 /*transpose*/, CT_DIM, RT_DIM, KT_DIM, in0_tensor_shape, in1_tensor_shape, formats.unpack_B_src, formats.unpack_A_src);
    if (CT_DIM < RT_DIM)
    {
        // in1 is not streamed here, so its column stride must leave the in0 step alone. KT_DIM + 1 differs from that step.
        _llk_unpack_AB_matmul_set_in1_column_stride_<dest_sync>(TILE_SIZE_UNPACK_B, KT_DIM + 1);
    }

    LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_A[RT_DIM * KT_DIM - 1])), "unpack A buffer top address is outside L1");
    LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_B[KT_DIM * CT_DIM - 1])), "unpack B buffer top address is outside L1");

    const std::uint32_t addr_a = L1_ADDRESS(buffer_A[0]);
    const std::uint32_t addr_b = L1_ADDRESS(buffer_B[0]);
    for (std::uint32_t j = 0; j < KT_DIM; j++)
    {
        _llk_unpack_AB_matmul_<KERNEL_BROADCAST_A, KERNEL_BROADCAST_B, dest_sync>(
            addr_a,
            addr_b,
            j /*tile_index_a*/,
            j * CT_DIM /*tile_index_b*/,
            TILE_SIZE_UNPACK_B,
            TILE_SIZE_UNPACK_B,
            in0_tensor_shape,
            in1_tensor_shape,
            CT_DIM,
            RT_DIM,
            KT_DIM);
    }
    _llk_unpack_AB_matmul_uninit_();
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_matmul.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const std::uint32_t CT_DIM             = params.CT_DIM;
    const std::uint32_t RT_DIM             = params.RT_DIM;
    const std::uint32_t KT_DIM             = params.KT_DIM;
#endif

    constexpr ckernel::TensorShape in0_tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
    constexpr ckernel::TensorShape in1_tensor_shape = ckernel::tensor_shape_from_tile_dims(in1_tile_r_dim, in1_tile_c_dim);

    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
    _llk_math_matmul_init_<MATH_FIDELITY, 0 /*THROTTLE_LEVEL*/, false /*ROW_MOP*/, dest_sync>(
        in0_tensor_shape, in1_tensor_shape, 0 /*transpose*/, CT_DIM, RT_DIM);

    _llk_math_wait_for_dest_available_<dest_sync>();
    LLK_ASSERT(
        (NUM_TILES_IN_BLOCK <= get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()), "Matmul block exceeds destination capacity");
    for (std::uint32_t j = 0; j < KT_DIM; j++)
    {
        _llk_math_matmul_<MATH_FIDELITY, 0 /*THROTTLE_LEVEL*/>(0 /*dst_index*/, CT_DIM, RT_DIM);
    }
    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    _llk_math_matmul_uninit_();
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_SIZE_PACK     = params.TILE_SIZE_PACK;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_Res              = params.buffer_Res;
#endif

    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
        formats.pack_src,
        formats.pack_dst,
        TILE_SIZE_PACK,
        ckernel::make_tensor_shape_from_legacy(in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM, num_faces),
        PARTIAL_FACE_PACK);
    _llk_pack_init_wrapper_<PackMode::Default, false /*zero_output*/>(
        formats.pack_dst, ckernel::make_tensor_shape_from_legacy(in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM, num_faces));
    _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();

    LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_Res[NUM_TILES_IN_BLOCK - 1])), "pack result buffer top address is outside L1");
    _llk_packer_wait_for_math_done_();
    for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
    {
        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile, L1_ADDRESS(buffer_Res[tile]));
    }
    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
}

#endif
