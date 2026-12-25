// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Standalone Quasar LLK test for the TopK-XL partial-tile copy pair:
//   * ckernel::_llk_unpack_topk_xl_copy_init_ / _llk_unpack_topk_xl_copy_
//   * ckernel::_llk_math_topk_xl_copy_init_ / _llk_math_topk_xl_copy_
//
// Supports both 16-bit/TF32 SrcA copy paths and 32-bit unpack-to-dest (Float32 / Int32) paths.
// Copies TOPK_XL_NUM_CHUNKS chunks (each TILES_PER_SEQ = 1 or 2 tiles) into Dest using standard
// semaphore synchronization (SyncFull or SyncHalf) and packs each chunk back out so every copied
// lane (active values and hardware -inf padding) is verified bit-for-bit.
//
// Chunk active-element schedule:
//   * TOPK_XL_NUM_CHUNKS == 2: chunk 0 = K, chunk 1 = TOPK_XL_TAIL_ELEMENTS
//   * TOPK_XL_NUM_CHUNKS == 3: chunk 0 = TOPK_XL_TAIL_ELEMENTS, chunk 1 = K, chunk 2 = 0
//     (exercises partial -> full -> zero transitions to verify zero stale stride-mask state).

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"
#include "profiler.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

constexpr std::uint32_t ELEMENTS_PER_TILE = 1024;
constexpr std::uint32_t TILES_PER_SEQ     = TOPK_XL_K == 2048 ? 2 : 1;

constexpr std::uint32_t chunk_active_elements(const std::uint32_t chunk)
{
    if constexpr (TOPK_XL_NUM_CHUNKS == 3)
    {
        if (chunk == 0)
        {
            return TOPK_XL_TAIL_ELEMENTS;
        }
        if (chunk == 1)
        {
            return TOPK_XL_K;
        }
        return 0;
    }
    return (chunk + 1 == TOPK_XL_NUM_CHUNKS) ? TOPK_XL_TAIL_ELEMENTS : TOPK_XL_K;
}

constexpr std::uint32_t tile_active_elements(const std::uint32_t chunk_active, const std::uint32_t t)
{
    if (t == 0)
    {
        return chunk_active < ELEMENTS_PER_TILE ? chunk_active : ELEMENTS_PER_TILE;
    }
    return chunk_active > ELEMENTS_PER_TILE ? (chunk_active - ELEMENTS_PER_TILE) : 0;
}

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "experimental/llk_unpack_topk_xl_copy.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_A = params.buffer_A;
#endif
    const DataFormat unpack_dst_fmt = static_cast<DataFormat>(formats.unpack_A_dst);

    set_up_zero_dest_dvalid_handshake_for_unpack();

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(ckernel::DEFAULT_TENSOR_SHAPE, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
    constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;

    if (ckernel::_llk_unpack_topk_xl_copy_is_32bit_format_(unpack_dst_fmt))
    {
        _llk_unpack_configure_unary_<p_unpacr::UNP_DEST>(unpack_dst_fmt);
    }
    else
    {
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(unpack_dst_fmt, unpack_dst_fmt);
    }
    ckernel::_llk_unpack_topk_xl_copy_init_<is_fp32_dest_acc_en>(bfd_unpack, unpack_dst_fmt);

    for (std::uint32_t chunk = 0; chunk < TOPK_XL_NUM_CHUNKS; ++chunk)
    {
        const std::uint32_t active = chunk_active_elements(chunk);
        for (std::uint32_t t = 0; t < TILES_PER_SEQ; ++t)
        {
            const std::uint32_t l1_tile_idx = chunk * TILES_PER_SEQ + t;
            ckernel::_llk_unpack_topk_xl_copy_<is_fp32_dest_acc_en>(bfd_unpack, l1_tile_idx, tile_active_elements(active, t), unpack_dst_fmt);
        }
    }
}

#endif // LLK_TRISC_UNPACK

#ifdef LLK_TRISC_MATH

#include "cmath_common.h"
#include "experimental/llk_math_topk_xl_copy.h"
#include "llk_math_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const DataFormat math_fmt = static_cast<DataFormat>(formats.math);

    _llk_math_pack_sync_init_<dest_sync>();
    if (!ckernel::_llk_math_topk_xl_copy_is_32bit_format_(math_fmt))
    {
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_fmt, math_fmt);
    }
    ckernel::_llk_math_topk_xl_copy_init_<is_fp32_dest_acc_en>(math_fmt);

    for (std::uint32_t chunk = 0; chunk < TOPK_XL_NUM_CHUNKS; ++chunk)
    {
        _llk_math_wait_for_dest_available_();
        if constexpr (TOPK_XL_REINIT_AFTER_COPY)
        {
            if (chunk > 0 && !ckernel::_llk_math_topk_xl_copy_is_32bit_format_(math_fmt))
            {
                // Simulate a TopK-XL SFPU phase programming MOV_OPS_EXPLICIT_FORMAT between copies.
                _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, is_fp32_dest_acc_en>(math_fmt, math_fmt);
            }
        }
        const std::uint32_t active = chunk_active_elements(chunk);
        for (std::uint32_t t = 0; t < TILES_PER_SEQ; ++t)
        {
            ckernel::_llk_math_topk_xl_copy_<is_fp32_dest_acc_en>(t, math_fmt, tile_active_elements(active, t));
        }
        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
    ckernel::wait_fpu_idle();
    ckernel::wait_mop_idle();
}

#endif // LLK_TRISC_MATH

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_Res = params.buffer_Res;
#endif
    const DataFormat pack_dst_fmt = static_cast<DataFormat>(formats.pack_dst);
    // Raw 32-bit word readback uses Int32 as both src and dst; formatted pack uses formats.pack_src
    // (Float32 when is_fp32_dest_acc_en, 16-bit otherwise).
    const DataFormat pack_src_fmt = (pack_dst_fmt == DataFormat::Int32) ? DataFormat::Int32 : static_cast<DataFormat>(formats.pack_src);

    _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(ckernel::DEFAULT_TENSOR_SHAPE, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;

    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(pack_src_fmt, ckernel::ReluConfig::none());
    _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, TILES_PER_SEQ);

    for (std::uint32_t chunk = 0; chunk < TOPK_XL_NUM_CHUNKS; ++chunk)
    {
        _llk_packer_wait_for_math_done_();
        _llk_pack_(0 /*dest_tile_idx*/, chunk * TILES_PER_SEQ /*l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
        _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
    }
    ckernel::wait_pack_idle();
}

#endif // LLK_TRISC_PACK
