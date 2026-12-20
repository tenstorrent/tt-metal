// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sentinel/compute_kernel_sentinel.h"
#include "sanitizer/api.h"
#include "llk_assert.h"

#ifdef TRISC_MATH
#include "llk_math_unary_datacopy_api.h"
#endif

#ifdef TRISC_UNPACK
#include "llk_unpack_A_api.h"
#endif
namespace ckernel {

// clang-format off
/**
 * Paired init function for copy_tile / copy_block. Must be preceded - exactly once,
 * at the very top of the kernel - by compute_kernel_hw_startup(icb, ocb), which performs the one-time
 * hardware configuration. copy_init() then reconfigures the unpacker/math pipeline for the copy op and
 * is the function to call before copy_tile() (including when switching to copy from another op). It
 * does not reconfigure the unpacker data types, with one exception on Quasar: in a kernel that unpacks
 * to a 32-bit DEST, a copy through SrcA sets unpacker 1 to the copied operand's format, because the
 * 32-bit DEST datacopy retags SrcB through unpacker 1. The next init that unpacks an operand into
 * SrcB sets unpacker 1 back. Eltwise-unary / SFPU kernels use this same init:
 * compute_kernel_hw_startup(icb, ocb) once, then copy_init(icb).
 *
 * Numerics: the copy preserves bf16 -0.0 and denormal inputs (it keeps the Src zero-substitution flag
 * disabled), so sign-sensitive SFPU ops such as signbit / copysign read the exact value back out of DST.
 * Matmul and eltwise-binary re-establish the format-driven default themselves, so this preservation never
 * leaks into them.
 *
 * Return value: None
 *
 * | Argument                    | Description                                       | Type     | Valid Range                                                         | Required |
 * |-----------------------------|---------------------------------------------------|----------|--------------------------------------------------------------------|----------|
 * | cbid                        | The identifier of the input circular buffer (CB)  | uint32_t | 0 to 31                                                            | True     |
 * | transpose                   | Flag to perform transpose on SrcA                 | uint32_t | Any positive value will indicate transpose is set                  | False    |
 * | transpose_within_16x16_face | Flag to perform transpose within 16x16 face       | uint32_t | Any positive value will indicate transpose within 16x16 face is set | False    |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void copy_init(
    std::uint32_t cbid,
    std::uint32_t transpose = 0,
    std::uint32_t transpose_within_16x16_face = false,
    std::uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
#ifndef ARCH_QUASAR
    state_configure(cbid, call_line);
#else
    LLK_ASSERT(transpose_within_16x16_face == false, "Transpose within face not supported on Quasar");
    LLK_ASSERT(transpose == 0, "Transpose not supported on Quasar");
#endif
#ifndef ARCH_QUASAR
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        transpose, transpose_within_16x16_face, cbid)));
    MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE>(cbid)));
    // Src zero-substitution flag, chosen by source format: preserve (keep) bf16 -0.0 and 16b integer
    // datums (drop-in for the eltwise-unary short init and the plain-copy path), but flush fp8
    // (e4m3/e5m2) whose zero widens to a nonzero SrcA residual and must read back as 0. MATH-only
    // config: records no format-reconfig diff, so single-SrcA reconfig tracking is unchanged. Not on Quasar.
    MATH((ckernel::math::_configure_copy_zero_flag_state_(get_operand_dst_format(cbid))));
#else
    // Quasar copy_tile always goes through SrcA; unpacking to Dest is copy_init_to_dest / copy_tile_to_dest.
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, false /*unpack_to_dest*/>(
        transpose, transpose_within_16x16_face, cbid)));
    MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE>(cbid)));
#endif
}
// clang-format off
/**
 * Issues a single unpacker NOP -- no CB read, no DST write, and it does NOT pop/drain the CB (the
 * surrounding cb_pop_front does that). Call it between cb_wait_front and cb_pop_front when a CB is
 * being drained but its tile data is not needed.
 *
 * What the NOP does differs per architecture:
 * - Quasar: required. The hardware needs a real unpacker op between a WAIT_TILES and its POP_TILES on the same CB, or
 *   the POP can retire before the tiles are available. The NOP only steps the unpacker to satisfy that ordering; it
 *   leaves SrcA untouched.
 * - WH/BH: there is no such ordering requirement and this compiles to a bare SrcA flush.
 * On every architecture it reads nothing from L1, so PACKER_L1_ACC is undisturbed.
 * Each architecture supplies its own llk_unpack_dummy(); this helper dispatches to it through
 * UNPACK(...). This call is only available on the compute engine.
 *
 * This is a temporary workaround, only needed because these kernels drive wait/pop loops directly over
 * hand-written L1. It goes away once those loops are replaced by the real fix -- LocalTensorAccessors, which
 * bypass the wait/pop and reserve/push loops entirely.
 *
 * Return value: None
 *
 * | Argument | Description                                             | Data type | Valid range | required |
 * |----------|---------------------------------------------------------|-----------|-------------|----------|
 * | cb_id    | The identifier of the CB whose WAIT/POP this orders      | uint32_t  | 0 to 31     | True     |
 * */
// clang-format on
ALWI void dummy_unpack(std::uint32_t cb_id) { UNPACK((llk_unpack_dummy(cb_id))); }

// clang-format off
/**
 * Copies a single tile from the specified input CB and writes the result to
 * DST at a specified index. The function will employ unpacker to first unpack into SRC
 * registers and then perform move into DST registers, at a specified index.
 * For the in_tile_index to be valid for this call, cb_wait_front(n) had to be
 * previously called to ensure that at least some number n>0 of tiles are available
 * in the input CB. The CB index 0 then references the first tile in the received section of the CB,
 * up to index n-1 (in a FIFO order). The DST register buffer must be in acquired state via
 * acquire_dst call. This call is blocking and is only available on the compute
 * engine.
 * On Quasar this always goes through SrcA, whatever UnpackToDestEn is; to unpack straight into Dest use
 * copy_init_to_dest + copy_tile_to_dest.
 *
 * Return value: None
 *
 * | Argument       | Description                                       | Data type | Valid range                                         | required |
 * |----------------|---------------------------------------------------|-----------|-----------------------------------------------------|----------|
 * | in_cb_id       | The identifier of the source circular buffer (CB) | uint32_t  | 0 to 31                                             | True     |
 * | in_tile_index  | The index of the tile to copy from the input CB   | uint32_t  | Must be less than the size of the CB                | True     |
 * | dst_tile_index | The index of the tile in the DST register         | uint32_t  | Must be less than the size of the DST register (16) | True     |
 * */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void copy_tile(std::uint32_t in_cb_id, std::uint32_t in_tile_index, std::uint32_t dst_tile_index) {
#ifndef ARCH_QUASAR
    LLK_SAN_FUNCTION();
#endif
#ifndef ARCH_QUASAR
    UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        in_cb_id, in_tile_index, dst_tile_index)));
    MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, UnpackToDestEn>(
        dst_tile_index, in_cb_id)));
#else
    // Quasar copy_tile always goes through SrcA; unpacking to Dest is copy_tile_to_dest.
    UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, false /*unpack_to_dest*/>(
        in_cb_id, in_tile_index, dst_tile_index)));
    MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE>(
        dst_tile_index, in_cb_id)));
#endif
}

// clang-format off
/**
 * Copies a block of `ntiles` consecutive tiles from the specified input CB into consecutive DST
 * register slots. This is the uniform block entry point for the copy/datacopy op group. It uses the
 * block unpack/datacopy llk paths and requires the same initialization as `copy_tile`
 * (`copy_init`). The DST register buffer must be in acquired
 * state via *acquire_dst* call, and `cb_wait_front(n)` must have made at least
 * `start_in_tile_index + ntiles` tiles available in the input CB. This call is blocking and is only
 * available on the compute engine.
 * On Quasar this always goes through SrcA, like copy_tile; to unpack straight into Dest use copy_block_to_dest.
 *
 * NOTE: In the future the blocking must be folded further into a hardware MOP / REPLAY buffer (as
 * is being done for Quasar) inside llk-lib, so the whole block issues as a single packed op, without
 * changing this signature. Tracked under the Compute API Split effort (tt-metal#35739); the per-op
 * push-down lands in tt-metal#47485.
 *
 * Return value: None
 *
 * | Argument             | Description                                                | Data type | Valid range                                         | required |
 * |----------------------|------------------------------------------------------------|-----------|-----------------------------------------------------|----------|
 * | in_cb_id             | The identifier of the source circular buffer (CB)          | uint32_t  | 0 to 31                                             | True     |
 * | start_in_tile_index  | The index of the first tile to copy from the input CB      | uint32_t  | Must be less than the size of the CB                | True     |
 * | start_dst_tile_index | The index of the first destination tile in the DST register| uint32_t  | Must be less than the size of the DST register (16) | True     |
 * | ntiles               | The number of consecutive tiles to copy                    | uint32_t  | start_dst_tile_index + ntiles <= DST register size  | True     |
 * */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void copy_block(
    std::uint32_t in_cb_id,
    std::uint32_t start_in_tile_index,
    std::uint32_t start_dst_tile_index,
    std::uint32_t ntiles) {
#ifndef ARCH_QUASAR
    LLK_SAN_FUNCTION();
#endif
#ifndef ARCH_QUASAR
    UNPACK((llk_unpack_A_block<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        in_cb_id, start_in_tile_index, ntiles, start_dst_tile_index)));
    MATH((llk_math_eltwise_unary_datacopy_block<
          DataCopyType::A2D,
          is_fp32_dest_acc_en,
          BroadcastType::NONE,
          UnpackToDestEn>(start_dst_tile_index, ntiles, in_cb_id)));
#else
    // Quasar copy_block always goes through SrcA; unpacking to Dest is copy_block_to_dest.
    UNPACK((llk_unpack_A_block<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, false /*unpack_to_dest*/>(
        in_cb_id, start_in_tile_index, ntiles, start_dst_tile_index)));
    MATH((llk_math_eltwise_unary_datacopy_block<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE>(
        start_dst_tile_index, ntiles, in_cb_id)));
#endif
}

#ifdef ARCH_QUASAR
// clang-format off
/**
 * Explicit unpack-to-dest copy (Quasar only): the operand always goes through UNP_DEST, there is no fallback to SrcA.
 * Paired init for copy_tile_to_dest / copy_block_to_dest; the operand width must match the DEST width and the kernel
 * must have UnpackToDestEn. Math, transpose and broadcast of the data are separate calls on Dest
 * (transpose_dest, broadcast_dest_tile / broadcast_dest_block). compute_kernel_hw_startup must have run once.
 *
 * | Argument | Description                                       | Type     | Valid Range | Required |
 * |----------|---------------------------------------------------|----------|-------------|----------|
 * | cbid     | The identifier of the input circular buffer (CB)  | uint32_t | 0 to 31     | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void copy_init_to_dest(std::uint32_t cbid) {
    LLK_ASSERT(UnpackToDestEn, "copy_init_to_dest requires unpack-to-dest to be enabled");
    UNPACK((llk_unpack_A_to_dest_init(cbid)));
    MATH((llk_math_eltwise_unary_datacopy_to_dest_init<is_fp32_dest_acc_en>(cbid)));
}

// clang-format off
/**
 * Unpacks one tile from the CB straight into DST[dst_tile_index] (Quasar only). The caller must borrow the Dest
 * section: tile_regs_borrow<FROM, DstClient::UNPACK>() before and tile_regs_return<FROM, DstClient::UNPACK>() after
 * the copies. Pair with copy_init_to_dest.
 *
 * | Argument       | Description                                       | Type     | Valid Range                          | Required |
 * |----------------|---------------------------------------------------|----------|--------------------------------------|----------|
 * | in_cb_id       | The identifier of the source circular buffer (CB) | uint32_t | 0 to 31                              | True     |
 * | in_tile_index  | The index of the tile to copy from the input CB   | uint32_t | Must be less than the size of the CB | True     |
 * | dst_tile_index | The index of the tile in the DST register         | uint32_t | Within the Dest section capacity     | True     |
 */
// clang-format on
ALWI void copy_tile_to_dest(std::uint32_t in_cb_id, std::uint32_t in_tile_index, std::uint32_t dst_tile_index) {
    UNPACK((llk_unpack_A_to_dest(in_cb_id, in_tile_index, dst_tile_index)));
}

// clang-format off
/**
 * Unpacks `ntiles` consecutive tiles from the CB straight into consecutive DST tiles (Quasar only). Same borrow
 * requirement and init as copy_tile_to_dest.
 *
 * | Argument             | Description                                            | Type     | Valid Range                                         | Required |
 * |----------------------|--------------------------------------------------------|----------|-----------------------------------------------------|----------|
 * | in_cb_id             | The identifier of the source circular buffer (CB)      | uint32_t | 0 to 31                                             | True     |
 * | start_in_tile_index  | The index of the first tile to copy from the input CB  | uint32_t | Must be less than the size of the CB                | True     |
 * | start_dst_tile_index | The index of the first destination tile in DST         | uint32_t | start_dst_tile_index + ntiles <= Dest section size  | True     |
 * | ntiles               | The number of consecutive tiles to copy                | uint32_t | N/A                                                 | True     |
 */
// clang-format on
ALWI void copy_block_to_dest(
    std::uint32_t in_cb_id,
    std::uint32_t start_in_tile_index,
    std::uint32_t start_dst_tile_index,
    std::uint32_t ntiles) {
    UNPACK((llk_unpack_A_to_dest_block(in_cb_id, start_in_tile_index, ntiles, start_dst_tile_index)));
}
#endif  // ARCH_QUASAR

}  // namespace ckernel
