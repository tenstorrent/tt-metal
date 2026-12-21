// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "api/compute/experimental/2_0/reg_api.h"  // experimental::tile_regs_borrow / tile_regs_return
#include "experimental/2_0/llk_formats.h"          // per-arch operand legality (llk_*_format)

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
template <bool direct, DataFormat Format, TensorShape Shape>
constexpr void copy_check() {
    static_assert(
        is_legal_tile_shape(Shape), "copy: illegal tile shape (face_r_dim must be 1/2/4/8/16, total faces 1/2/4).");
    static_assert(
        llk_tile_supported<Format, Shape>(),
        "copy: sub-32-row (partial-height) block-float tiles are not supported on the BH compute datapath "
        "(they produce garbage even at tile 0); use a full 32-row tile.");
    static_assert(
        direct || llk_src_path_format<Format, DST_ACCUM_MODE>(),
        "copy_src_to_dest: this format cannot take the Src path (Blackhole: a 32-bit register format does not fit "
        "the 19-bit SrcA; Quasar: SrcA takes Float16_b only); use copy_direct_to_dest_*.");
    static_assert(
        !direct || llk_direct_path_format<Format, DST_ACCUM_MODE>(),
        "copy_direct_to_dest: unpack-to-Dest takes only a 32-bit register format (Blackhole: Float32 at fp32 Dest, "
        "Int32, UInt32; Quasar: Float32 at a 32-bit Dest); use copy_src_to_dest_*.");
}

template <bool direct, DataFormat Format, TensorShape Shape>
ALWI void copy_init(LLKOperand<Format, Shape> src) {
    copy_check<direct, Format, Shape>();
    constexpr auto DESC = LLKOperand<Format, Shape>::descriptor;
    if constexpr (direct) {
        UNPACK((llk_unpack_A_to_dest_init<DESC, DST_ACCUM_MODE>(src.l1_address)));
        MATH((llk_math_unpack_to_dest_init<DESC, DST_ACCUM_MODE>()));
    } else {
        UNPACK((llk_unpack_A_init<DESC, DST_ACCUM_MODE>(
            0 /*transpose_of_faces*/, 0 /*within_face_16x16_transpose*/, src.l1_address)));
        MATH((llk_math_eltwise_unary_datacopy_init<DESC, DataCopyType::A2D, DST_ACCUM_MODE>()));
        MATH((llk_math_eltwise_unary_datacopy_zero_flag_init<DESC, DST_ACCUM_MODE>()));
    }
}

template <bool direct, DataFormat Format, TensorShape Shape>
ALWI void copy_tile(LLKOperand<Format, Shape> src, std::uint32_t itile, std::uint32_t dst_tile_index) {
    copy_check<direct, Format, Shape>();
    LLK_CHECK_INIT_BASE(UNPACK, UNP0, src);
    constexpr auto DESC = LLKOperand<Format, Shape>::descriptor;
    if constexpr (direct) {
        UNPACK((llk_unpack_A_to_dest<DESC, DST_ACCUM_MODE>(detail::tile_address(src, itile), dst_tile_index)));
        MATH((llk_math_unpack_to_dest<DESC, DST_ACCUM_MODE>(dst_tile_index)));
    } else {
        UNPACK((llk_unpack_A<DESC, DST_ACCUM_MODE>(detail::tile_address(src, itile))));
        MATH((llk_math_eltwise_unary_datacopy<DESC, DataCopyType::A2D, DST_ACCUM_MODE>(dst_tile_index)));
    }
}

template <bool direct, std::uint32_t ntiles, DataFormat Format, TensorShape Shape>
ALWI void copy_block(LLKOperand<Format, Shape> src, std::uint32_t start_itile, std::uint32_t start_idst) {
    static_assert(llk_block_fits_dest<DST_ACCUM_MODE, ntiles>(), "copy: block exceeds the Dest section");
    LLK_ASSERT(ntiles == 1 || contiguous(src), "copy block: contiguous src only");
    for (std::uint32_t i = 0; i < ntiles; ++i) {
        copy_tile<direct>(src, start_itile + i, start_idst + i);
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
 * No transpose: use transpose_init / transpose_tile (transpose.h).
 * Sub-32-row (partial-height) block-float tiles are not supported (compile-time rejected).
 *
 * Quasar: unpack TRISC programs an Unp0 buffer descriptor at src's base and the unpack-to-SrcA MOP; math TRISC
 * programs the SrcA -> Dest datacopy. src's base is the DFB ring base, so one init serves every front() of the ring.
 * Re-init when another op ran in between (Quasar rule). No uninit. Float16_b at either Dest width (static_assert);
 * no transpose. For Float32 use copy_direct_to_dest_init.
 *
 * | Param Type | Name | Description | Type | Valid Range | Required |
 * |------------|------|-------------|------|-------------|----------|
 * | Template | Format                      | Buffer L1 data format (deduced from the LLKOperand argument) | DataFormat  | BH: register format not 32-bit; Quasar: Float16_b                   | True  |
 * | Template | Shape                       | Tile geometry (deduced from the LLKOperand argument)         | TensorShape |                                                                     | True  |
 * | Function | src                         | Source operand (e.g. DataflowBuffer::front)                  | LLKOperand  | N/A                                                                 | True  |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
ALWI void copy_src_to_dest_init(LLKOperand<Format, Shape> src) {
    detail::copy_init<false>(src);
}

// clang-format off
/**
 * Id-free datacopy init, direct path: the unpacker writes straight into DST (unpack-to-dest), all 32 bits. Same
 * operand handling as copy_src_to_dest_init.
 *
 * Blackhole: only a 32-bit register format: Float32 at fp32 Dest, Int32, UInt32 (compile-time checked).
 * Quasar: the unpacker writes Dest through the UNP_DEST MOP; no math side. Float32 at a 32-bit Dest only
 * (static_assert); full 32x32 tiles only; no transpose. This API picks the unpack-to-Dest route, whatever the
 * host's UnpackMode for the source DFB (the kernel-wide UnpackToDestEn flag is not used), so a kernel can mix it with
 * Src-path ops and the source can be a LocalTensorAccessor. Re-init when another op ran in between (Quasar rule). No
 * uninit. For any other format use copy_src_to_dest_init.
 *
 * The copies do not borrow Dest. The caller must wrap them in ONE
 * experimental::tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>() /
 * experimental::tile_regs_return<DstClient::MATH, DstClient::UNPACK>() pair (a no-op on Blackhole), then run any math
 * on Dest (e.g. transpose_dest) after the return.
 *
 * | Param Type | Name | Description | Type | Valid Range | Required |
 * |------------|------|-------------|------|-------------|----------|
 * | Template | Format                      | Buffer L1 data format (deduced from the LLKOperand argument) | DataFormat  | BH: Float32 (fp32 Dest), Int32, UInt32; Quasar: Float32 (32-bit Dest), 32x32 | True  |
 * | Template | Shape                       | Tile geometry (deduced from the LLKOperand argument)         | TensorShape |                                                                     | True  |
 * | Function | src                         | Source operand (e.g. DataflowBuffer::front)                  | LLKOperand  | N/A                                                                 | True  |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
ALWI void copy_direct_to_dest_init(LLKOperand<Format, Shape> src) {
    detail::copy_init<true>(src);
}

// clang-format off
/**
 * Id-free datacopy, Src path. Copies tile `itile` of `src` through SrcA into DST. Blackhole: the unpack address is
 * `tile_address(src, itile)` (src.l1_address is the buffer base). Quasar: L1 tile src.entry_idx + itile *
 * src.stride_tiles, relative to the init's buffer-descriptor base, so `src` must be based where the last init
 * programmed: re-init before copying from another buffer (an LLK-assert build checks this). Requires
 * copy_src_to_dest_init, and the DST register to be acquired (tile_regs_acquire) before this call.
 *
 * | Param Type | Name | Description | Type | Valid Range | Required |
 * |------------|------|-------------|------|-------------|----------|
 * | Template | Format         | Buffer L1 data format (deduced from LLKOperand)        | DataFormat  | as copy_src_to_dest_init | True |
 * | Template | Shape          | Tile geometry (deduced from LLKOperand)                | TensorShape |         | True |
 * | Function | src            | The source L1 operand (its base = the init's)          | LLKOperand  |         | True |
 * | Function | itile          | Index of the tile within `src`, relative to its base   | uint32_t    | N/A     | True |
 * | Function | dst_tile_index | Tile index in the DST register                         | uint32_t    | Must be less than the acquired size of DST REG | True |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
ALWI void copy_src_to_dest_tile(LLKOperand<Format, Shape> src, std::uint32_t itile, std::uint32_t dst_tile_index) {
    detail::copy_tile<false>(src, itile, dst_tile_index);
}

// clang-format off
/**
 * Id-free datacopy, direct path. Unpacks tile `itile` of `src` straight into DST. Requires copy_direct_to_dest_init,
 * and the DST register to be acquired (tile_regs_acquire). The copy itself does not borrow: the caller must wrap the
 * copies in ONE experimental::tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>() /
 * experimental::tile_regs_return<DstClient::MATH, DstClient::UNPACK>() pair (a no-op on Blackhole). Quasar: as
 * copy_src_to_dest_tile, re-init before copying from another buffer (an LLK-assert build checks this).
 *
 * | Param Type | Name | Description | Type | Valid Range | Required |
 * |------------|------|-------------|------|-------------|----------|
 * | Template | Format         | Buffer L1 data format (deduced from LLKOperand)        | DataFormat  | as copy_direct_to_dest_init | True |
 * | Template | Shape          | Tile geometry (deduced from LLKOperand)                | TensorShape |         | True |
 * | Function | src            | The source L1 operand (its base = the init's)          | LLKOperand  |         | True |
 * | Function | itile          | Index of the tile within `src`, relative to its base   | uint32_t    | N/A     | True |
 * | Function | dst_tile_index | Tile index in the DST register                         | uint32_t    | Must be less than the acquired size of DST REG | True |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
ALWI void copy_direct_to_dest_tile(LLKOperand<Format, Shape> src, std::uint32_t itile, std::uint32_t dst_tile_index) {
    detail::copy_tile<true>(src, itile, dst_tile_index);
}

// clang-format off
/**
 * Id-free block datacopy, Src path, of a ct_dim x rt_dim block: source tile start_in_tile_index + i lands in DST
 * slot start_dst_tile_index + i. Loop form of copy_src_to_dest_tile. Requires copy_src_to_dest_init. Quasar: the
 * block must fit one Dest section (static_assert). A block of more than one tile needs adjacent tiles (stride_tiles
 * == 1, asserted): on a STRIDED side shared by several threads loop the tile form over the tiles of each wait, or
 * bind the side BLOCKED. No tails: the block divides the full dim, so every block op covers the same tile count.
 *
 * | Param Type | Name                 | Description                                 | Type       | Valid Range | Required |
 * |------------|----------------------|---------------------------------------------|------------|-------------|----------|
 * | Template   | ct_dim / rt_dim      | Block columns / rows (tiles)                | uint32_t   | ct_dim * rt_dim <= acquired DST size | True |
 * | Function   | src                  | Source operand                              | LLKOperand | as copy_src_to_dest_init | True |
 * | Function   | start_in_tile_index  | First source tile within src                | uint32_t   | N/A         | True     |
 * | Function   | start_dst_tile_index | First DST tile                              | uint32_t   | N/A         | False    |
 */
// clang-format on
template <std::uint32_t ct_dim, std::uint32_t rt_dim, DataFormat Format, TensorShape Shape>
ALWI void copy_src_to_dest_block(
    LLKOperand<Format, Shape> src, std::uint32_t start_in_tile_index, std::uint32_t start_dst_tile_index = 0) {
    detail::copy_block<false, ct_dim * rt_dim>(src, start_in_tile_index, start_dst_tile_index);
}

// clang-format off
/**
 * Id-free block datacopy, direct path, of a ct_dim x rt_dim block: source tile start_in_tile_index + i is unpacked
 * straight into DST slot start_dst_tile_index + i. Loop form of copy_direct_to_dest_tile. Requires
 * copy_direct_to_dest_init. Quasar: the block must fit one Dest section (static_assert). No tails: the block divides
 * the full dim, so every block op covers the same tile count. The copy itself does not borrow: the caller must wrap
 * the block in ONE experimental::tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>() /
 * experimental::tile_regs_return<DstClient::MATH, DstClient::UNPACK>() pair (a no-op on Blackhole).
 * Quasar: a block of more than one tile needs adjacent tiles (stride_tiles == 1, asserted): on a STRIDED side shared
 * by several threads loop the tile form over the tiles of each wait, or bind the side BLOCKED.
 *
 * | Param Type | Name                 | Description                                 | Type       | Valid Range | Required |
 * |------------|----------------------|---------------------------------------------|------------|-------------|----------|
 * | Template   | ct_dim / rt_dim      | Block columns / rows (tiles)                | uint32_t   | ct_dim * rt_dim <= acquired DST size | True |
 * | Function   | src                  | Source operand                              | LLKOperand | as copy_direct_to_dest_init | True |
 * | Function   | start_in_tile_index  | First source tile within src                | uint32_t   | N/A         | True     |
 * | Function   | start_dst_tile_index | First DST tile                              | uint32_t   | N/A         | False    |
 */
// clang-format on
template <std::uint32_t ct_dim, std::uint32_t rt_dim, DataFormat Format, TensorShape Shape>
ALWI void copy_direct_to_dest_block(
    LLKOperand<Format, Shape> src, std::uint32_t start_in_tile_index, std::uint32_t start_dst_tile_index = 0) {
    detail::copy_block<true, ct_dim * rt_dim>(src, start_in_tile_index, start_dst_tile_index);
}

// clang-format off
/**
 * No-op unpack: an unpacker op that reads nothing from L1 and writes no Src register or Dest. Use it between
 * wait_front and pop_front on a buffer whose tiles are not read, e.g. to release a self-looped output block or a
 * scaler that no op read: Quasar needs an unpacker op between every wait and pop (TEN-4746). Not needed when a real
 * unpack (copy, reduce, matmul, ...) of the buffer already ran in between. No init. Blackhole: emits nothing.
 *
 * | Param Type | Name | Description                                             | Type       | Valid Range | Required |
 * |------------|------|---------------------------------------------------------|------------|-------------|----------|
 * | Function   | op   | The waited buffer (e.g. DataflowBuffer::front); not read | LLKOperand | N/A         | True     |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
ALWI void unpack_nop(LLKOperand<Format, Shape> op) {
    UNPACK((llk_unpack_nop(op.l1_address)));
}

}  // namespace experimental
}  // namespace ckernel
