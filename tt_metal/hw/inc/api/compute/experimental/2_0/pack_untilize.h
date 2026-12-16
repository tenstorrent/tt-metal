// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "experimental/2_0/llk_formats.h"  // per-arch operand legality (llk_*_format)

#ifdef TRISC_MATH
#include "experimental/2_0/llk_math_unary_datacopy.h"
#endif

#ifdef TRISC_UNPACK
#include "experimental/2_0/llk_unpack_A.h"
#endif

#ifdef TRISC_PACK
#include "experimental/2_0/llk_pack_untilize.h"
#endif

namespace ckernel {
namespace experimental {

namespace detail {

// The caller picks the path, as copy_src_to_dest_* / copy_direct_to_dest_*: Src (unpack to SrcA, then an A2D datacopy
// into Dest) for any register format that is not 32-bit, direct (unpack straight into Dest) for a 32-bit one.
template <
    bool direct,
    std::uint32_t block_ct_dim,
    std::uint32_t full_ct_dim,
    bool is_fp32_dest_acc_en,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape>
ALWI void pack_untilize_init(LLKOperand<InFormat, InShape> in, LLKOperand<OutFormat, OutShape> out) {
    static_assert(is_legal_tile_shape(InShape), "pack_untilize_init: illegal input tile shape.");
    static_assert(is_legal_tile_shape(OutShape), "pack_untilize_init: illegal output tile shape.");
    static_assert(
        block_ct_dim > 0 && full_ct_dim % block_ct_dim == 0,
        "pack_untilize_init: full_ct_dim must be a positive multiple of block_ct_dim.");
    static_assert(
        direct || llk_src_path_format<InFormat, is_fp32_dest_acc_en>(),
        "pack_untilize_src_to_dest: a 32-bit register format (Float32 at fp32 Dest, Int32, UInt32) does not fit the "
        "19-bit SrcA; use pack_untilize_direct_to_dest_*.");
    static_assert(
        !direct || llk_direct_path_format<InFormat, is_fp32_dest_acc_en>(),
        "pack_untilize_direct_to_dest: unpack-to-Dest takes only a 32-bit register format (Float32 at fp32 Dest, "
        "Int32, UInt32); use pack_untilize_src_to_dest_*.");
    // UNPACK + MATH: configure the CB -> DEST datacopy (input format drives the SrcA/Dest register format).
    UNPACK((llk_unpack_A_init<
            LLKOperand<InFormat, InShape>::descriptor,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            false /*acc_to_dest*/,
            EltwiseBinaryReuseDestType::NONE,
            direct>(0 /*transpose_of_faces*/, 0 /*within_face_16x16_transpose*/, in.l1_address)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          LLKOperand<InFormat, InShape>::descriptor,
          DataCopyType::A2D,
          is_fp32_dest_acc_en,
          BroadcastType::NONE,
          false /*is_int_en*/,
          PackMode::Default>()));

    // PACK: (re)configure the DEST remap (Blackhole), then the packer output formats, untilize MOP/strides and the
    // untilize dest-offset registers (all inside llk_pack_untilize_init).
    MATH((llk_math_reconfig_remap(true /*remap_enable*/)));
    PACK((llk_pack_untilize_init<
          LLKOperand<OutFormat, OutShape>::descriptor,
          is_fp32_dest_acc_en,
          block_ct_dim,
          full_ct_dim>(out.l1_address)));
}

template <
    bool direct,
    std::uint32_t block_ct_dim,
    std::uint32_t full_ct_dim,
    bool is_fp32_dest_acc_en,
    std::uint32_t block_rt_dim,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape>
ALWI void pack_untilize_block(
    LLKOperand<InFormat, InShape> in, LLKOperand<OutFormat, OutShape> out, std::uint32_t block_c_index = 0) {
    static_assert(is_legal_tile_shape(InShape), "pack_untilize_block: illegal input tile shape.");
    static_assert(is_legal_tile_shape(OutShape), "pack_untilize_block: illegal output tile shape.");
    static_assert(
        block_ct_dim > 0 && full_ct_dim % block_ct_dim == 0,
        "pack_untilize_block: full_ct_dim must be a positive multiple of block_ct_dim.");
    static_assert(
        block_rt_dim == 1,
        "pack_untilize_block: block_rt_dim > 1 is not supported (no in/out row stride; would re-read "
        "and overwrite the first row).");
    for (std::uint32_t r = 0; r < block_rt_dim; ++r) {
        tile_regs_acquire();
        for (std::uint32_t c = 0; c < block_ct_dim; ++c) {
            UNPACK((llk_unpack_A<
                    LLKOperand<InFormat, InShape>::descriptor,
                    is_fp32_dest_acc_en,
                    BroadcastType::NONE,
                    false /*acc_to_dest*/,
                    EltwiseBinaryReuseDestType::NONE,
                    direct>(detail::tile_address(in, c), c)));
            MATH((llk_math_eltwise_unary_datacopy<
                  LLKOperand<InFormat, InShape>::descriptor,
                  DataCopyType::A2D,
                  is_fp32_dest_acc_en,
                  BroadcastType::NONE,
                  direct>(c)));
        }
        tile_regs_commit<is_fp32_dest_acc_en>();
        tile_regs_wait();
        PACK((llk_pack_untilize<
              LLKOperand<OutFormat, OutShape>::descriptor,
              is_fp32_dest_acc_en,
              block_ct_dim,
              full_ct_dim>(1 /*block_rt_dim*/, detail::tile_address(out, 0), block_c_index)));
        tile_regs_release<is_fp32_dest_acc_en>();
    }
}

}  // namespace detail

// clang-format off
/**
 * Id-free pack-untilize init, Src path (unpack to SrcA, A2D datacopy). Takes an input and an output LLKOperand (data format + tile geometry as
 * NTTPs) instead of CB ids. Initializes all three threads (UNPACK/MATH/PACK) to move tilized tiles from the input
 * into DEST and pack them out row-major; register formats are derived inside the LLK. DEST remap is (re)configured
 * here. Input register format: not 32-bit (compile-time checked). Blackhole only.
 * Quasar: not exercised by a Quasar test yet (the Quasar tests untilize from Dest with pack_untilize_dest_*).
 *
 * | Param Type | Name                     | Description                               | Type       | Valid Range | Required |
 * |------------|--------------------------|-------------------------------------------|------------|-------------|----------|
 * | Template   | block_ct_dim/full_ct_dim | Block width / full input width in tiles   | uint32_t   |             | False    |
 * | Template   | is_fp32_dest_acc_en      | Whether DEST is in fp32 accumulation mode | bool       |             | False    |
 * | Function   | in                       | Input operand (tilized; format+geometry)  | LLKOperand |             | True     |
 * | Function   | out                      | Output operand (row-major destination)    | LLKOperand |             | True     |
 */
// clang-format on
template <
    std::uint32_t block_ct_dim = 8,
    std::uint32_t full_ct_dim = block_ct_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape>
ALWI void pack_untilize_src_to_dest_init(LLKOperand<InFormat, InShape> in, LLKOperand<OutFormat, OutShape> out) {
    detail::pack_untilize_init<false, block_ct_dim, full_ct_dim, is_fp32_dest_acc_en>(in, out);
}

// clang-format off
/**
 * Id-free pack-untilize of one block. Pair with pack_untilize_src_to_dest_init. Owns the column loop and self-syncs DEST. Reads from
 * in.l1_address (unpack base; offset per column tile by InShape's stride) and writes the block's first row-major
 * output tile to out.l1_address. block_rt_dim must be 1 (no in/out row stride). Blackhole only.
 *
 * | Param Type | Name                     | Description                                          | Type       | Valid Range | Required |
 * |------------|--------------------------|------------------------------------------------------|------------|-------------|----------|
 * | Template   | block_ct_dim/full_ct_dim | Block width / full input width in tiles              | uint32_t   |             | False    |
 * | Template   | is_fp32_dest_acc_en      | Whether DEST is in fp32 accumulation mode            | bool       |             | False    |
 * | Template   | block_rt_dim             | Height of the block in tiles (rows to pack)          | uint32_t   | 1           | False    |
 * | Function   | in                       | Input operand (tilized; unpack base)                 | LLKOperand |             | True     |
 * | Function   | out                      | Output operand (first row-major tile address)        | LLKOperand |             | True     |
 * | Function   | block_c_index            | Block column index (when full_ct_dim > block_ct_dim) | uint32_t   | >= 0        | False    |
 */
// clang-format on
template <
    std::uint32_t block_ct_dim = 8,
    std::uint32_t full_ct_dim = block_ct_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    std::uint32_t block_rt_dim = 1,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape>
ALWI void pack_untilize_src_to_dest_block(
    LLKOperand<InFormat, InShape> in, LLKOperand<OutFormat, OutShape> out, std::uint32_t block_c_index = 0) {
    detail::pack_untilize_block<false, block_ct_dim, full_ct_dim, is_fp32_dest_acc_en, block_rt_dim>(
        in, out, block_c_index);
}

// clang-format off
/**
 * Id-free pack-untilize init, direct path (unpack straight into Dest). Takes an input and an output LLKOperand (data format + tile geometry as
 * NTTPs) instead of CB ids. Initializes all three threads (UNPACK/MATH/PACK) to move tilized tiles from the input
 * into DEST and pack them out row-major; register formats are derived inside the LLK. DEST remap is (re)configured
 * here. Input register format: 32-bit only (Float32 at fp32 Dest, Int32, UInt32) (compile-time checked). Blackhole only.
 * Quasar: not exercised by a Quasar test yet (the Quasar tests untilize from Dest with pack_untilize_dest_*).
 *
 * | Param Type | Name                     | Description                               | Type       | Valid Range | Required |
 * |------------|--------------------------|-------------------------------------------|------------|-------------|----------|
 * | Template   | block_ct_dim/full_ct_dim | Block width / full input width in tiles   | uint32_t   |             | False    |
 * | Template   | is_fp32_dest_acc_en      | Whether DEST is in fp32 accumulation mode | bool       |             | False    |
 * | Function   | in                       | Input operand (tilized; format+geometry)  | LLKOperand |             | True     |
 * | Function   | out                      | Output operand (row-major destination)    | LLKOperand |             | True     |
 */
// clang-format on
template <
    std::uint32_t block_ct_dim = 8,
    std::uint32_t full_ct_dim = block_ct_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape>
ALWI void pack_untilize_direct_to_dest_init(LLKOperand<InFormat, InShape> in, LLKOperand<OutFormat, OutShape> out) {
    detail::pack_untilize_init<true, block_ct_dim, full_ct_dim, is_fp32_dest_acc_en>(in, out);
}

// clang-format off
/**
 * Id-free pack-untilize of one block. Pair with pack_untilize_direct_to_dest_init. Owns the column loop and self-syncs DEST. Reads from
 * in.l1_address (unpack base; offset per column tile by InShape's stride) and writes the block's first row-major
 * output tile to out.l1_address. block_rt_dim must be 1 (no in/out row stride). Blackhole only.
 *
 * | Param Type | Name                     | Description                                          | Type       | Valid Range | Required |
 * |------------|--------------------------|------------------------------------------------------|------------|-------------|----------|
 * | Template   | block_ct_dim/full_ct_dim | Block width / full input width in tiles              | uint32_t   |             | False    |
 * | Template   | is_fp32_dest_acc_en      | Whether DEST is in fp32 accumulation mode            | bool       |             | False    |
 * | Template   | block_rt_dim             | Height of the block in tiles (rows to pack)          | uint32_t   | 1           | False    |
 * | Function   | in                       | Input operand (tilized; unpack base)                 | LLKOperand |             | True     |
 * | Function   | out                      | Output operand (first row-major tile address)        | LLKOperand |             | True     |
 * | Function   | block_c_index            | Block column index (when full_ct_dim > block_ct_dim) | uint32_t   | >= 0        | False    |
 */
// clang-format on
template <
    std::uint32_t block_ct_dim = 8,
    std::uint32_t full_ct_dim = block_ct_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    std::uint32_t block_rt_dim = 1,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape>
ALWI void pack_untilize_direct_to_dest_block(
    LLKOperand<InFormat, InShape> in, LLKOperand<OutFormat, OutShape> out, std::uint32_t block_c_index = 0) {
    detail::pack_untilize_block<true, block_ct_dim, full_ct_dim, is_fp32_dest_acc_en, block_rt_dim>(
        in, out, block_c_index);
}

// clang-format off
/**
 * Id-free pack-untilize DEST init (PACK thread only). Use when the tiles to untilize are already resident in
 * DEST (placed by copy_tile/reduce_tile/etc.) -- UNPACK and MATH are not configured here, unlike
 * pack_untilize_init. Takes only the output LLKOperand; the packer register format is derived inside the LLK
 * from OUT. Pair with pack_untilize_dest_block / pack_untilize_uninit. Blackhole only.
 * Quasar: programs a Pack0 buffer descriptor at out's base, the packer input format (Float32 with a 32-bit Dest),
 * L1 accumulation off, and the untilize strides + MOP. out's base is the DFB ring base, so one init serves every
 * back() of the ring. Re-init when another op ran in between (Quasar rule). 32x32 tiles; formats as pack_init.
 *
 * | Param Type | Name          | Description                                       | Type       | Valid Range               | Required              |
 * |------------|---------------|---------------------------------------------------|------------|---------------------------|-----------------------|
 * | Template   | block_ct_dim  | Width of a single block in tiles                  | uint32_t   | 1 to max (DEST size)      | False (default = 8)   |
 * | Template   | full_ct_dim   | Width of a full input in tiles                    | uint32_t   | Divisible by block_ct_dim | False                 |
 * | Template   | diagonal      | Diagonal packing (unused on Blackhole; must be false) | bool   | false                     | False                 |
 * | Template   | narrow_row    | Whether the provided input is narrow              | bool       | true/false                | False                 |
 * | Template   | row_num_datums| Number of datums per row                          | uint32_t   | >= 1; <= 16 if narrow_row | False                 |
 * | Template   | dense         | Packs two 2-face tiles in a single 4-face region  | bool       | true/false                | False (default false) |
 * | Template   | is_fp32_dest_acc_en | Whether DEST is in fp32 accumulation mode   | bool       |                           | False                 |
 * | Function   | out           | Output operand (row-major destination; format+geometry) | LLKOperand |                     | True                  |
 */
// clang-format on
template <
    std::uint32_t block_ct_dim = 8,
    std::uint32_t full_ct_dim = block_ct_dim,
    bool diagonal = false,
    bool narrow_row = false,
    std::uint32_t row_num_datums = TILE_C_DIM,
    bool dense = false,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat OutFormat,
    TensorShape OutShape>
ALWI void pack_untilize_dest_init(LLKOperand<OutFormat, OutShape> out) {
    static_assert(diagonal == false, "pack_untilize_dest_init: diagonal is only supported on WH.");
    static_assert(is_legal_tile_shape(OutShape), "pack_untilize_dest_init: illegal output tile shape.");
    static_assert(
        block_ct_dim > 0 && full_ct_dim % block_ct_dim == 0,
        "pack_untilize_dest_init: full_ct_dim must be a positive multiple of block_ct_dim.");
    MATH((llk_math_reconfig_remap(true /*remap_enable*/)));
    PACK((llk_pack_untilize_init<
          LLKOperand<OutFormat, OutShape>::descriptor,
          is_fp32_dest_acc_en,
          block_ct_dim,
          full_ct_dim,
          narrow_row,
          row_num_datums,
          dense>(out.l1_address)));
}

// clang-format off
/**
 * Id-free pack-untilize of a block whose source is DEST (not an L1 operand). Packs (untilizes)
 * block_rt_dim tile-rows already in DEST (selected by tile_dst_ct_offset / tile_dst_rt_offset) out to the
 * row-major output at out.l1_address. Blackhole only.
 *
 * There is no input LLKOperand. The caller owns DEST synchronization (tile_regs_acquire/commit/wait/release).
 * Per-tile-row output stride is derived from the output descriptor (one tile's L1 size). Pair with
 * pack_untilize_dest_init.
 * Quasar: tile row r of out starts full_ct_dim * r tiles after out's first tile. Contiguous out (stride 1, asserted):
 * bind its DFB BLOCKED or 1:1, since a multi-thread STRIDED binding gives stride_tiles > 1.
 *
 * | Param Type | Name               | Description                                                    | Type       | Valid Range                             | Required              |
 * |------------|--------------------|----------------------------------------------------------------|------------|-----------------------------------------|-----------------------|
 * | Template   | block_ct_dim       | Width of a single block in tiles                               | uint32_t   | 1 to max (DEST size)                    | False (default = 8)   |
 * | Template   | full_ct_dim        | Width of a full input in tiles                                 | uint32_t   | Divisible by block_ct_dim               | False                 |
 * | Template   | diagonal           | Diagonal packing (unused on Blackhole; must be false)          | bool       | false                                   | False                 |
 * | Template   | narrow_row         | Whether the provided input is narrow                           | bool       | true/false                              | False                 |
 * | Template   | row_num_datums     | Number of datums per row                                        | uint32_t   | >= 1; <= 16 if narrow_row               | False                 |
 * | Template   | tile_dst_ct_offset | Compile-time offset of the tile index in DEST from which to pack | uint32_t | 0 to 7 (0 to 3 if fp32 dest enabled)    | False (default = 0)   |
 * | Template   | dense              | Packs two 2-face tiles in a single 4-face region               | bool       | true/false                              | False (default false) |
 * | Template   | is_fp32_dest_acc_en | Whether DEST is in fp32 accumulation mode                     | bool       |                                         | False                 |
 * | Function   | out                | Output operand (first row-major output tile address)          | LLKOperand |                                         | True                  |
 * | Template   | block_rt_dim       | Height of the block in tiles (rows to pack)                    | uint32_t   | >= 1                                    | False (default = 1)   |
 * | Function   | block_c_index      | Block column index (used when full_ct_dim > block_ct_dim)      | uint32_t   | >= 0                                    | False (default = 0)   |
 * | Function   | tile_dst_rt_offset | Runtime offset of the tile index in DEST from which to pack    | uint32_t   | 0 to 7 (0 to 3 if fp32 dest enabled)    | False (default = 0)   |
 */
// clang-format on
template <
    std::uint32_t block_ct_dim = 8,
    std::uint32_t full_ct_dim = block_ct_dim,
    std::uint32_t block_rt_dim = 1,
    bool diagonal = false,
    bool narrow_row = false,
    std::uint32_t row_num_datums = TILE_C_DIM,
    std::uint32_t tile_dst_ct_offset = 0,
    bool dense = false,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat OutFormat,
    TensorShape OutShape>
ALWI void pack_untilize_dest_block(
    LLKOperand<OutFormat, OutShape> out, std::uint32_t block_c_index = 0, std::uint32_t tile_dst_rt_offset = 0) {
    static_assert(diagonal == false, "pack_untilize_dest_block: diagonal is only supported on WH.");
    static_assert(is_legal_tile_shape(OutShape), "pack_untilize_dest_block: illegal output tile shape.");
    static_assert(
        block_ct_dim > 0 && full_ct_dim % block_ct_dim == 0,
        "pack_untilize_dest_block: full_ct_dim must be a positive multiple of block_ct_dim.");
    LLK_ASSERT(detail::contiguous(out), "pack_untilize_dest_block: contiguous out only");
    PACK((llk_pack_untilize<
          LLKOperand<OutFormat, OutShape>::descriptor,
          is_fp32_dest_acc_en,
          block_ct_dim,
          full_ct_dim,
          narrow_row,
          row_num_datums,
          tile_dst_ct_offset,
          dense>(block_rt_dim, detail::tile_address(out, 0), block_c_index, tile_dst_rt_offset)));
}

// clang-format off
/**
 * Id-free pack-untilize uninit. Restores the packer Z stride (via the output descriptor's register format)
 * and resets the packer to Default mode so a subsequent op can reprogram it. Blackhole only.
 * Quasar: nothing to undo (every Quasar init programs the state it uses).
 *
 * | Template | is_fp32_dest_acc_en | Whether DEST is in fp32 accumulation mode | bool | | False |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat OutFormat, TensorShape OutShape>
ALWI void pack_untilize_uninit(LLKOperand<OutFormat, OutShape> /*out*/) {
    PACK((llk_pack_untilize_uninit<LLKOperand<OutFormat, OutShape>::descriptor, is_fp32_dest_acc_en>()));
}

}  // namespace experimental
}  // namespace ckernel
