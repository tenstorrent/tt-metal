// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_math_unary_datacopy_api.h"  // legacy CB-id API + unified datacopy impls
#include "data_format_derive.h"
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK ELTWISE UNARY DATACOPY -- LLKOperand (id-free, compile-time NTTP) overloads
 *
 * Same function names as the CB-id API (llk_math_eltwise_unary_datacopy / _init), distinguished by
 * taking an LLKMemDescriptor as the first NTTP. MATH never touches L1, so DESC (format + geometry) is all
 * it consumes; the register format is derived HERE from DESC.format + the fp32-dest-acc flag and never
 * exposed above the LLK. Both overloads forward to the same unified cores as the CB-id API.
 *************************************************************************/

template <
    ckernel::experimental::LLKMemDescriptor DESC,
    DataCopyType type = DataCopyType::A2D,
    bool is_fp32_dest_acc_en = false,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en = false,
    PackMode pack_mode = PackMode::Default,
    bool acc_to_dest = false>
inline void llk_math_eltwise_unary_datacopy_init() {
    constexpr std::uint8_t RegFmt = ckernel::infer_unpack_reg_fmt(DESC.format, is_fp32_dest_acc_en);
    // Compile-time form of the LLK_ASSERT in _llk_math_eltwise_unary_datacopy_init_ (which compiles out without
    // ENABLE_LLK_ASSERT): an Int8/UInt8 A2D copy needs FP32 Dest. The masked compare matches Int8 (14) and UInt8 (30).
    static_assert(
        type != DataCopyType::A2D || src_b_bcast_type != BroadcastType::NONE || is_fp32_dest_acc_en ||
            ckernel::masked_data_format(RegFmt) != static_cast<std::uint32_t>(DataFormat::Int8),
        "llk_math_eltwise_unary_datacopy_init: A2D datacopy of Int8/UInt8 requires FP32 Dest mode");
    llk_math_eltwise_unary_datacopy_init_impl<
        type,
        is_fp32_dest_acc_en,
        src_b_bcast_type,
        is_int_fpu_en,
        pack_mode,
        acc_to_dest>(DESC.shape.total_num_faces(), RegFmt);
}

template <
    ckernel::experimental::LLKMemDescriptor DESC,
    DataCopyType type = DataCopyType::A2D,
    bool is_fp32_dest_acc_en = false,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool unpack_to_dest = false,
    bool acc_to_dest = false>
inline void llk_math_eltwise_unary_datacopy(std::uint32_t dst_index) {
    SAN_HOOK(unsupported());
    constexpr std::uint8_t RegFmt = ckernel::infer_unpack_reg_fmt(DESC.format, is_fp32_dest_acc_en);
    llk_math_eltwise_unary_datacopy_impl<type, is_fp32_dest_acc_en, src_b_bcast_type, unpack_to_dest, acc_to_dest>(
        dst_index, static_cast<std::uint32_t>(DESC.format), RegFmt);
}
