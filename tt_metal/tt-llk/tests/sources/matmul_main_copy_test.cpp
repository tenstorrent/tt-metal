// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "llk_defs.h"

// One block of a matmul run twice on the same cell: from the namespace copies of the matmul LLK (MAIN_COPY 1: mm_main for the unpack, mm_main_rm for the
// math, with the row MOP when COPY_ROW_MOP is 1) and from llk_unpack_AB_matmul.h / llk_math_matmul.h with their default template arguments (MAIN_COPY 0).
// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common.h"
#include "params.h"

#if MAIN_COPY
#include "llk_unpack_AB_matmul_main_lib.h"
#define MATMUL_UNPACK mm_main::
#define MATMUL_UNPACK_ARGS
#else
#define MATMUL_UNPACK
// <kernel_broadcast_a, kernel_broadcast_b, auto_ttsync, dest_max_tiles, hoist_rows> of the call; max_row_tiles keeps its default (the DEST capacity)
#define MATMUL_UNPACK_ARGS 0, 0, false, get_dest_max_tiles<DstSync::SyncHalf, is_fp32_dest_acc_en, DstTileShape::Tile32x32>(), false
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src,
        formats.unpack_B_src,
        formats.unpack_A_dst,
        formats.unpack_B_dst,
        FACE_R_DIM,
        FACE_R_DIM,
        params.num_faces_A,
        params.num_faces_B,
        params.TILE_SIZE_UNPACK_A,
        params.TILE_SIZE_UNPACK_B);
    MATMUL_UNPACK _llk_unpack_AB_matmul_init_<>(
        0 /* transpose */, params.CT_DIM, params.RT_DIM, params.KT_DIM, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE);
    for (std::uint32_t j = 0; j < params.KT_DIM; j++)
    {
        MATMUL_UNPACK _llk_unpack_AB_matmul_<MATMUL_UNPACK_ARGS>(
            L1_ADDRESS(params.buffer_A[0]),
            L1_ADDRESS(params.buffer_B[0]),
            j,
            j * params.CT_DIM,
            params.TILE_SIZE_UNPACK_A,
            params.TILE_SIZE_UNPACK_B,
            ckernel::DEFAULT_TENSOR_SHAPE /* in0 */,
            ckernel::DEFAULT_TENSOR_SHAPE /* in1 */,
            params.CT_DIM,
            params.RT_DIM,
            params.KT_DIM);
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_matmul.h"
#include "params.h"
#if MAIN_COPY
#include "llk_math_matmul_main_rm_lib.h"
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#if MAIN_COPY
    mm_main_rm::_llk_math_matmul_init_<MATH_FIDELITY, THROTTLE_LEVEL, COPY_ROW_MOP>(
        ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, 0 /* transpose */, params.CT_DIM, params.RT_DIM);
#else
    // <fidelity, throttle, row_mop, tile_mop>: the tile MOP, one MOP per output tile
    _llk_math_matmul_init_<MATH_FIDELITY, THROTTLE_LEVEL, false, true>(
        ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, 0 /* transpose */, params.CT_DIM, params.RT_DIM);
#endif
    _llk_math_pack_sync_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    _llk_math_wait_for_dest_available_<DstSync::SyncHalf>();
#if MAIN_COPY
    mm_main_rm::_llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL, COPY_ROW_MOP>(0 /* dst_index */, params.CT_DIM, params.RT_DIM, params.KT_DIM);
#else
    for (std::uint32_t j = 0; j < params.KT_DIM; j++)
    {
        _llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL, false, true>(0 /* dst_index */, params.CT_DIM, params.RT_DIM);
    }
#endif
    _llk_math_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
    _llk_math_matmul_uninit_();
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, params.TILE_SIZE_PACK);
    _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst);
    _llk_pack_dest_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
    _llk_packer_wait_for_math_done_();
    for (std::uint32_t i = 0; i < params.RT_DIM * params.CT_DIM; i++)
    {
        _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::PackMode::Default>(i, L1_ADDRESS(params.buffer_Res[i]));
    }
    _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
}

#endif
