// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// TEST ONLY. LLK 1.0 building blocks for the LLK1-only and hybrid variants of the LLK 2.0 Compute API tests.
//
// A test source keeps ONE kernel body for all three threads (as an LLK 2.0 kernel does); each block below runs its
// LLK 1.0 code only on the thread it belongs to and is empty elsewhere, so the body reads like a tt-metal compute
// kernel: configure, acquire Dest, op, commit, pack, release. The call sequences are the ones the tt-llk harness's
// own LLK 1.0 tests use (tests/sources/eltwise_unary_datacopy_test.cpp, matmul_test.cpp, ...), with Dest in half
// sync (DstSync::SyncHalf, two sections), which is what tt-metal's tile_regs_* protocol runs.
//
// Includes params.h first (formats, is_fp32_dest_acc_en, unpack_to_dest, RUNTIME_PARAMETERS). Every source that
// includes this header uses compile_time_formats=True, so `formats` is a constexpr FormatConfig.

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"

#ifdef LLK_TRISC_UNPACK
#include "llk_lib_unpack_wrappers.h"
#include "llk_unpack_A.h"
#include "llk_unpack_AB.h"
#include "llk_unpack_common.h"
#endif
#ifdef LLK_TRISC_MATH
#include "llk_lib_math_wrappers.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#endif
#ifdef LLK_TRISC_PACK
#include "llk_lib_pack_wrappers.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#endif

namespace llk1_ref
{

using namespace ckernel;

inline constexpr DstSync sync = DstSync::SyncHalf;

#if defined(LLK_TRISC_UNPACK)
inline constexpr bool on_unpack = true;
#else
inline constexpr bool on_unpack = false;
#endif
#if defined(LLK_TRISC_MATH)
inline constexpr bool on_math = true;
#else
inline constexpr bool on_math = false;
#endif
#if defined(LLK_TRISC_PACK)
inline constexpr bool on_pack = true;
#else
inline constexpr bool on_pack = false;
#endif

// ---------------------------------------------------------------------------------------------------------------
// Hardware configure (LLK1 compute_kernel_hw_startup): once per kernel, before any op.
// ---------------------------------------------------------------------------------------------------------------

/// unpack + math + pack hw configure for a one- or two-operand kernel; tile_size_pack in bytes.
inline void hw_configure(std::uint32_t tile_size_pack)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, 4, 4);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_pack_sync_init_<sync, is_fp32_dest_acc_en>();
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
#endif
#ifdef LLK_TRISC_PACK
    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, tile_size_pack);
    _llk_pack_init_wrapper_<PackMode::Default, false>(formats.pack_dst);
    _llk_pack_dest_init_<sync, is_fp32_dest_acc_en>();
#endif
    (void)tile_size_pack;
}

// ---------------------------------------------------------------------------------------------------------------
// Dest protocol (tile_regs_acquire / commit on math, tile_regs_wait / release on pack).
// ---------------------------------------------------------------------------------------------------------------

/// Dest rows of one half-sync section: 512 in a 16-bit Dest (8 tiles), 256 in a 32-bit one (4 tiles).
inline constexpr std::uint32_t section_rows = is_fp32_dest_acc_en ? 256 : 512;

/// The first Dest row of the section LLK1's half sync gives the n-th acquire (sections alternate from 0). A hybrid
/// variant hands this to an LLK 2.0 op as the Dest tensor's address (CONTRACT.md "Hybrid interop").
constexpr std::uint32_t section_row(std::uint32_t n)
{
    return (n % 2) * section_rows;
}

inline void tile_regs_acquire()
{
#ifdef LLK_TRISC_MATH
    _llk_math_wait_for_dest_available_<sync>();
#endif
}

inline void tile_regs_commit()
{
#ifdef LLK_TRISC_MATH
    _llk_math_dest_section_done_<sync, is_fp32_dest_acc_en>();
#endif
}

inline void tile_regs_wait()
{
#ifdef LLK_TRISC_PACK
    _llk_packer_wait_for_math_done_();
#endif
}

inline void tile_regs_release()
{
#ifdef LLK_TRISC_PACK
    _llk_pack_dest_section_done_<sync, is_fp32_dest_acc_en>();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// copy_tile (LLK1 copy_init + copy_tile): L1 tile -> Dest tile, A2D datacopy (unpack to Dest for 32-bit data in a
// 32-bit Dest, as tt-metal does), optional transpose (LLK1 transpose_wh_tile: unpack transposes faces and within
// faces on the way to SrcA).
// ---------------------------------------------------------------------------------------------------------------

template <bool transpose = false>
inline void copy_init()
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
        transpose ? 1 : 0, transpose ? 1 : 0, ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, 4), formats.unpack_A_src, formats.unpack_A_dst);
#endif
#ifdef LLK_TRISC_MATH
    constexpr bool is_int = formats.math == ckernel::to_underlying(DataFormat::Int32) || formats.math == ckernel::to_underlying(DataFormat::UInt32) ||
                            formats.math == ckernel::to_underlying(DataFormat::UInt16);
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, is_int>(
        ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, 4), formats.math);
#endif
}

/// One tile from the L1 byte address src (harness buffer address) into Dest tile dst_index.
inline void copy_tile(std::uint32_t src, std::uint32_t dst_index)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(L1_ADDRESS(src), formats.unpack_A_src, formats.unpack_A_dst);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
        dst_index, formats.math, formats.math, ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, 4));
#endif
    (void)src;
    (void)dst_index;
}

// ---------------------------------------------------------------------------------------------------------------
// pack_tile (LLK1 pack_tile): Dest tile -> L1 byte address dst.
// ---------------------------------------------------------------------------------------------------------------

inline void pack_tile(std::uint32_t dst_index, std::uint32_t dst)
{
#ifdef LLK_TRISC_PACK
    _llk_pack_<sync, is_fp32_dest_acc_en, PackMode::Default>(dst_index, L1_ADDRESS(dst));
#endif
    (void)dst_index;
    (void)dst;
}

// ---------------------------------------------------------------------------------------------------------------
// read_tile_value (tt-metal compute cb_api.h): unpack reads the uint32 word `element_offset` of the tile at L1 byte
// address tile_byte_addr and mails it to math and pack; every thread returns the same value.
// ---------------------------------------------------------------------------------------------------------------

inline std::uint32_t read_tile_value(std::uint32_t tile_byte_addr, std::uint32_t element_offset)
{
    std::uint32_t value = 0;
#ifdef LLK_TRISC_UNPACK
    value = reinterpret_cast<volatile std::uint32_t*>(tile_byte_addr)[element_offset];
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, value);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, value);
#endif
#if defined(LLK_TRISC_MATH) || defined(LLK_TRISC_PACK)
    value = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
#endif
    (void)tile_byte_addr;
    (void)element_offset;
    return value;
}

} // namespace llk1_ref
