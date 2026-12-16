// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "experimental/2_0/llk_formats.h"  // per-arch operand legality (llk_*_format)

#ifdef TRISC_MATH
#include "experimental/2_0/llk_math_unary_datacopy.h"
#endif

#ifdef TRISC_UNPACK
#include "experimental/2_0/llk_unpack_A.h"
#endif

namespace ckernel {
namespace experimental {

namespace detail {

// The caller picks the path: Src (unpack to SrcA, then an FPU A2D datacopy into Dest) or direct (unpack straight into
// Dest). Legality per path comes from the arch's LLK (llk_formats.h):
//  - Blackhole: SrcA is 19 bits wide, so a 32-bit register format (Float32 at fp32 Dest, Int32, UInt32) cannot take
//    the Src path (Int32 has no SrcA conversion at all, Float32 -> Tf32 would drop mantissa bits); the LLK unpacks to
//    Dest only for a 32-bit input, so every other format must take the Src path.
//  - Quasar: SrcA takes Float16_b only; the unpack-to-dest path is wired for Float32 at a 32-bit Dest.
template <bool direct, bool is_fp32_dest_acc_en, DataFormat Format, TensorShape Shape>
constexpr void copy_check() {
    static_assert(
        is_legal_tile_shape(Shape), "copy: illegal tile shape (face_r_dim must be 1/2/4/8/16, total faces 1/2/4).");
    static_assert(
        llk_tile_supported<Format, Shape>(),
        "copy: sub-32-row (partial-height) block-float tiles are not supported on the BH compute datapath "
        "(they produce garbage even at tile 0); use a full 32-row tile.");
    static_assert(llk_dest_mode_supported<is_fp32_dest_acc_en>(), "copy: Dest mode is kernel-wide (DST_ACCUM_MODE)");
    static_assert(
        direct || llk_src_path_format<Format, is_fp32_dest_acc_en>(),
        "copy_src_to_dest: this format cannot take the Src path (Blackhole: a 32-bit register format does not fit "
        "the 19-bit SrcA; Quasar: SrcA takes Float16_b only); use copy_direct_to_dest_*.");
    static_assert(
        !direct || llk_direct_path_format<Format, is_fp32_dest_acc_en>(),
        "copy_direct_to_dest: unpack-to-Dest takes only a 32-bit register format (Blackhole: Float32 at fp32 Dest, "
        "Int32, UInt32; Quasar: Float32 at a 32-bit Dest); use copy_src_to_dest_*.");
#ifdef ARCH_QUASAR
    // tile_regs_borrow<MATH, UNPACK> is a no-op unless the kernel unpacks to Dest, so the caller's borrow would not
    // sync the unpacker's Dest writes.
    static_assert(
        !direct || UnpackToDestEn,
        "copy_direct_to_dest (Quasar): the kernel must unpack to Dest: give the source DFB UnpackMode::UnpackToDest "
        "on the host.");
#endif
}

template <bool direct, bool is_fp32_dest_acc_en, DataFormat Format, TensorShape Shape>
ALWI void copy_init(LLKOperand<Format, Shape> src, std::uint32_t transpose, std::uint32_t transpose_within_16x16_face) {
    copy_check<direct, is_fp32_dest_acc_en, Format, Shape>();
    UNPACK((llk_unpack_A_init<
            LLKOperand<Format, Shape>::descriptor,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            false,
            EltwiseBinaryReuseDestType::NONE,
            direct>(transpose, transpose_within_16x16_face, src.l1_address)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          LLKOperand<Format, Shape>::descriptor,
          DataCopyType::A2D,
          is_fp32_dest_acc_en,
          BroadcastType::NONE>()));
    MATH(
        (llk_math_eltwise_unary_datacopy_zero_flag_init<LLKOperand<Format, Shape>::descriptor, is_fp32_dest_acc_en>()));
}

template <bool direct, bool is_fp32_dest_acc_en, DataFormat Format, TensorShape Shape>
ALWI void copy_tile(LLKOperand<Format, Shape> src, std::uint32_t itile, std::uint32_t dst_tile_index) {
    copy_check<direct, is_fp32_dest_acc_en, Format, Shape>();
    UNPACK((llk_unpack_A<
            LLKOperand<Format, Shape>::descriptor,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            false,
            EltwiseBinaryReuseDestType::NONE,
            direct>(detail::tile_address(src, itile), dst_tile_index)));
    MATH((llk_math_eltwise_unary_datacopy<
          LLKOperand<Format, Shape>::descriptor,
          DataCopyType::A2D,
          is_fp32_dest_acc_en,
          BroadcastType::NONE,
          direct>(dst_tile_index)));
}

template <bool direct, std::uint32_t ntiles, bool is_fp32_dest_acc_en, DataFormat Format, TensorShape Shape>
ALWI void copy_block(LLKOperand<Format, Shape> src, std::uint32_t start_itile, std::uint32_t start_idst) {
    static_assert(llk_block_fits_dest<is_fp32_dest_acc_en, ntiles>(), "copy: block exceeds the Dest section");
    for (std::uint32_t i = 0; i < ntiles; ++i) {
        copy_tile<direct, is_fp32_dest_acc_en>(src, start_itile + i, start_idst + i);
    }
}

}  // namespace detail

// clang-format off
/**
 * Id-free datacopy init, Src path: unpack to SrcA, then an FPU A2D datacopy into DST. Takes an LLKOperand whose
 * data format + tile geometry are NTTPs (deduced from the argument); the register format is derived inside the LLK.
 * Reprograms the unpacker and math datacopy for the operand's format without touching the packer dst-offset
 * registers (those come from compute_kernel_hw_startup).
 *
 * Blackhole: any format whose register format is not 32-bit. A 32-bit register format (Float32 at fp32 Dest, Int32,
 * UInt32) does not fit the 19-bit SrcA and is rejected at compile time: use copy_direct_to_dest_init.
 * fp8 (Fp8_e4m3 / Lf8 e5m2) is supported: the format-driven Src zero-substitution flag is programmed so fp8
 * zeros read back correctly, while other formats (e.g. bf16 -0.0 / 16b-int) keep their residual value.
 * transpose / transpose_within_16x16_face support copy-with-transpose; both default off (0).
 * Sub-32-row (partial-height) block-float tiles are not supported (compile-time rejected).
 *
 * Quasar: unpack TRISC programs an Unp0 buffer descriptor at src's base and the unpack-to-SrcA MOP; math TRISC
 * programs the SrcA -> Dest datacopy. src's base is the DFB ring base, so one init serves every front() of the ring.
 * Re-init when another op ran in between (Quasar rule). No uninit. Float16_b at either Dest width (static_assert);
 * no transpose. For Float32 use copy_direct_to_dest_init.
 *
 * | Param Type | Name | Description | Type | Valid Range | Required |
 * |------------|------|-------------|------|-------------|----------|
 * | Template | is_fp32_dest_acc_en         | fp32 dest-accumulate mode                                    | bool        | DST_ACCUM_MODE (Quasar)                                             | False |
 * | Template | Format                      | Buffer L1 data format (deduced from the LLKOperand argument) | DataFormat  | BH: register format not 32-bit; Quasar: Float16_b                   | True  |
 * | Template | Shape                       | Tile geometry (deduced from the LLKOperand argument)         | TensorShape |                                                                     | True  |
 * | Function | src                         | Source operand (e.g. DataflowBuffer::front)                  | LLKOperand  | N/A                                                                 | True  |
 * | Function | transpose                   | Flag to perform transpose on SrcA (Blackhole)                | uint32_t    | Any positive value will indicate transpose is set; Quasar: 0        | False |
 * | Function | transpose_within_16x16_face | Flag to perform transpose within 16x16 face (Blackhole)      | uint32_t    | Any positive value will indicate transpose within 16x16 face is set; Quasar: 0 | False |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void copy_src_to_dest_init(
    LLKOperand<Format, Shape> src, std::uint32_t transpose = 0, std::uint32_t transpose_within_16x16_face = 0) {
    detail::copy_init<false, is_fp32_dest_acc_en>(src, transpose, transpose_within_16x16_face);
}

// clang-format off
/**
 * Id-free datacopy init, direct path: the unpacker writes straight into DST (unpack-to-dest), all 32 bits. Same
 * operand handling as copy_src_to_dest_init.
 *
 * Blackhole: only a 32-bit register format: Float32 at fp32 Dest, Int32, UInt32 (compile-time checked).
 * Quasar: the unpacker writes Dest through the UNP_DEST MOP; no math side. Float32 at a 32-bit Dest only
 * (static_assert); full 32x32 tiles only; no transpose. The source DFB must be UnpackMode::UnpackToDest on the host
 * (static_assert on UnpackToDestEn). Re-init when another op ran in between (Quasar rule). No uninit. For any other
 * format use copy_src_to_dest_init.
 *
 * The copies do not borrow Dest. The caller must wrap them in ONE tile_regs_borrow<DstClient::MATH,
 * DstClient::UNPACK>() / tile_regs_return<DstClient::MATH, DstClient::UNPACK>() pair (a no-op on Blackhole), then run
 * any math on Dest (e.g. transpose_dest) after the return.
 *
 * | Param Type | Name | Description | Type | Valid Range | Required |
 * |------------|------|-------------|------|-------------|----------|
 * | Template | is_fp32_dest_acc_en         | fp32 dest-accumulate mode                                    | bool        | DST_ACCUM_MODE (Quasar)                                             | False |
 * | Template | Format                      | Buffer L1 data format (deduced from the LLKOperand argument) | DataFormat  | BH: Float32 (fp32 Dest), Int32, UInt32; Quasar: Float32 (32-bit Dest), 32x32 | True  |
 * | Template | Shape                       | Tile geometry (deduced from the LLKOperand argument)         | TensorShape |                                                                     | True  |
 * | Function | src                         | Source operand (e.g. DataflowBuffer::front)                  | LLKOperand  | N/A                                                                 | True  |
 * | Function | transpose                   | Flag to perform transpose of faces (Blackhole)               | uint32_t    | Any positive value will indicate transpose is set; Quasar: 0        | False |
 * | Function | transpose_within_16x16_face | Flag to perform transpose within 16x16 face (Blackhole)      | uint32_t    | Any positive value will indicate transpose within 16x16 face is set; Quasar: 0 | False |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void copy_direct_to_dest_init(
    LLKOperand<Format, Shape> src, std::uint32_t transpose = 0, std::uint32_t transpose_within_16x16_face = 0) {
    detail::copy_init<true, is_fp32_dest_acc_en>(src, transpose, transpose_within_16x16_face);
}

// clang-format off
/**
 * Id-free datacopy, Src path. Copies tile `itile` of `src` through SrcA into DST. Blackhole: the unpack address is
 * `tile_address(src, itile)` (src.l1_address is the buffer base). Quasar: L1 tile src.entry_idx + itile *
 * src.stride_tiles, relative to the init's buffer-descriptor base. Requires copy_src_to_dest_init, and the DST
 * register to be acquired (tile_regs_acquire) before this call.
 *
 * | Param Type | Name | Description | Type | Valid Range | Required |
 * |------------|------|-------------|------|-------------|----------|
 * | Template | is_fp32_dest_acc_en | fp32 dest-accumulate mode                         | bool        |         | False |
 * | Template | Format         | Buffer L1 data format (deduced from LLKOperand)        | DataFormat  | as copy_src_to_dest_init | True |
 * | Template | Shape          | Tile geometry (deduced from LLKOperand)                | TensorShape |         | True |
 * | Function | src            | The source L1 operand (its base = the init's)          | LLKOperand  |         | True |
 * | Function | itile          | Index of the tile within `src`, relative to its base   | uint32_t    | N/A     | True |
 * | Function | dst_tile_index | Tile index in the DST register                         | uint32_t    | Must be less than the acquired size of DST REG | True |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void copy_src_to_dest_tile(LLKOperand<Format, Shape> src, std::uint32_t itile, std::uint32_t dst_tile_index) {
    detail::copy_tile<false, is_fp32_dest_acc_en>(src, itile, dst_tile_index);
}

// clang-format off
/**
 * Id-free datacopy, direct path. Unpacks tile `itile` of `src` straight into DST. Requires copy_direct_to_dest_init,
 * and the DST register to be acquired (tile_regs_acquire). The copy itself does not borrow: the caller must wrap the
 * copies in ONE tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>() / tile_regs_return<DstClient::MATH,
 * DstClient::UNPACK>() pair (a no-op on Blackhole).
 *
 * | Param Type | Name | Description | Type | Valid Range | Required |
 * |------------|------|-------------|------|-------------|----------|
 * | Template | is_fp32_dest_acc_en | fp32 dest-accumulate mode                         | bool        |         | False |
 * | Template | Format         | Buffer L1 data format (deduced from LLKOperand)        | DataFormat  | as copy_direct_to_dest_init | True |
 * | Template | Shape          | Tile geometry (deduced from LLKOperand)                | TensorShape |         | True |
 * | Function | src            | The source L1 operand (its base = the init's)          | LLKOperand  |         | True |
 * | Function | itile          | Index of the tile within `src`, relative to its base   | uint32_t    | N/A     | True |
 * | Function | dst_tile_index | Tile index in the DST register                         | uint32_t    | Must be less than the acquired size of DST REG | True |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void copy_direct_to_dest_tile(LLKOperand<Format, Shape> src, std::uint32_t itile, std::uint32_t dst_tile_index) {
    detail::copy_tile<true, is_fp32_dest_acc_en>(src, itile, dst_tile_index);
}

// clang-format off
/**
 * Id-free block datacopy, Src path, of a ct_dim x rt_dim block: source tile start_in_tile_index + i lands in DST
 * slot start_dst_tile_index + i. Loop form of copy_src_to_dest_tile. Requires copy_src_to_dest_init. Quasar: the
 * block must fit one Dest section (static_assert). No tails: the block divides the full dim, so every block op covers
 * the same tile count.
 *
 * | Param Type | Name                 | Description                                 | Type       | Valid Range | Required |
 * |------------|----------------------|---------------------------------------------|------------|-------------|----------|
 * | Template   | ct_dim / rt_dim      | Block columns / rows (tiles)                | uint32_t   | ct_dim * rt_dim <= acquired DST size | True |
 * | Template   | is_fp32_dest_acc_en  | fp32 dest-accumulate mode                   | bool       |             | False    |
 * | Function   | src                  | Source operand                              | LLKOperand | as copy_src_to_dest_init | True |
 * | Function   | start_in_tile_index  | First source tile within src                | uint32_t   | N/A         | True     |
 * | Function   | start_dst_tile_index | First DST tile                              | uint32_t   | N/A         | False    |
 */
// clang-format on
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat Format,
    TensorShape Shape>
ALWI void copy_src_to_dest_block(
    LLKOperand<Format, Shape> src, std::uint32_t start_in_tile_index, std::uint32_t start_dst_tile_index = 0) {
    detail::copy_block<false, ct_dim * rt_dim, is_fp32_dest_acc_en>(src, start_in_tile_index, start_dst_tile_index);
}

// clang-format off
/**
 * Id-free block datacopy, direct path, of a ct_dim x rt_dim block: source tile start_in_tile_index + i is unpacked
 * straight into DST slot start_dst_tile_index + i. Loop form of copy_direct_to_dest_tile. Requires
 * copy_direct_to_dest_init. Quasar: the block must fit one Dest section (static_assert). No tails: the block divides
 * the full dim, so every block op covers the same tile count. The copy itself does not borrow: the caller must wrap
 * the block in ONE tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>() / tile_regs_return<DstClient::MATH,
 * DstClient::UNPACK>() pair (a no-op on Blackhole).
 *
 * | Param Type | Name                 | Description                                 | Type       | Valid Range | Required |
 * |------------|----------------------|---------------------------------------------|------------|-------------|----------|
 * | Template   | ct_dim / rt_dim      | Block columns / rows (tiles)                | uint32_t   | ct_dim * rt_dim <= acquired DST size | True |
 * | Template   | is_fp32_dest_acc_en  | fp32 dest-accumulate mode                   | bool       |             | False    |
 * | Function   | src                  | Source operand                              | LLKOperand | as copy_direct_to_dest_init | True |
 * | Function   | start_in_tile_index  | First source tile within src                | uint32_t   | N/A         | True     |
 * | Function   | start_dst_tile_index | First DST tile                              | uint32_t   | N/A         | False    |
 */
// clang-format on
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat Format,
    TensorShape Shape>
ALWI void copy_direct_to_dest_block(
    LLKOperand<Format, Shape> src, std::uint32_t start_in_tile_index, std::uint32_t start_dst_tile_index = 0) {
    detail::copy_block<true, ct_dim * rt_dim, is_fp32_dest_acc_en>(src, start_in_tile_index, start_dst_tile_index);
}

}  // namespace experimental
}  // namespace ckernel
