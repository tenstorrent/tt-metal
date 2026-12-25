// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_unpack_A_api.h"  // legacy CB-id API + the unified llk_unpack_A_init_impl / llk_unpack_A_impl
#include "data_format_derive.h"
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK A -- LLKOperand (id-free, compile-time NTTP) overloads
 *
 * Same function names as the CB-id API (llk_unpack_A_init / llk_unpack_A), distinguished by taking an
 * LLKMemDescriptor as the first NTTP instead of a CB id. DESC carries the buffer L1 format + geometry
 * (folds -> DCE); the SrcA register format is derived HERE from DESC.format + the fp32-dest-acc flag
 * (data_format_derive.h) and never exposed above the LLK. Both overloads forward to the same unified
 * cores as the CB-id API. The runtime base pointer comes from the caller via cb_operand_helpers.h::cb_read_address.
 *************************************************************************/

template <
    ckernel::experimental::LLKMemDescriptor DESC,
    bool is_fp32_dest_acc_en = false,
    BroadcastType BType = BroadcastType::NONE,
    bool acc_to_dest = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool unpack_to_dest = false>
inline void llk_unpack_A_init(
    const std::uint32_t transpose_of_faces = 0,
    const std::uint32_t within_face_16x16_transpose = 0,
    [[maybe_unused]] const std::uint32_t l1_base = 0) {  // Quasar's buffer-descriptor base; unused here
    constexpr std::uint8_t RegFmt = ckernel::infer_unpack_reg_fmt(DESC.format, is_fp32_dest_acc_en);
    llk_unpack_A_init_impl<BType, acc_to_dest, binary_reuse_dest, unpack_to_dest>(
        transpose_of_faces, within_face_16x16_transpose, DESC.shape, static_cast<std::uint32_t>(DESC.format), RegFmt);
}

template <
    ckernel::experimental::LLKMemDescriptor DESC,
    bool is_fp32_dest_acc_en = false,
    BroadcastType BType = BroadcastType::NONE,
    bool acc_to_dest = false,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool unpack_to_dest = false>
inline void llk_unpack_A(
    std::uint32_t base_ptr, [[maybe_unused]] std::uint32_t dst_index = 0) {  // Quasar's to-Dest tile; unused here

    SAN_HOOK(unsupported());
    constexpr std::uint8_t RegFmt = ckernel::infer_unpack_reg_fmt(DESC.format, is_fp32_dest_acc_en);
    llk_unpack_A_impl<BType, acc_to_dest, binary_reuse_dest, unpack_to_dest>(
        base_ptr, static_cast<std::uint32_t>(DESC.format), RegFmt);
}

// Unpack straight to Dest (same names as Quasar). The BH LLK takes this route only for a 32-bit input; the math side
// pairs it with llk_math_unpack_to_dest (the BH unpack-to-Dest handshake).
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_unpack_A_to_dest_init([[maybe_unused]] const std::uint32_t l1_base = 0) {
    llk_unpack_A_init<DESC, is_fp32_dest_acc_en, BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, true>();
}

template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_unpack_A_to_dest(std::uint32_t base_ptr, [[maybe_unused]] std::uint32_t dst_index) {
    llk_unpack_A<DESC, is_fp32_dest_acc_en, BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, true>(
        base_ptr);
}

/** @brief No-op unpack. Blackhole needs no unpacker op between a wait and a pop, so this emits nothing. */
inline void llk_unpack_nop([[maybe_unused]] const std::uint32_t bd_base) {}
