// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_math_unary_datacopy_api.h"  // legacy CB-id API + unified datacopy impls
#include "llk_math_transpose_dest_api.h"  // llk_math_transpose_dest_init / llk_math_transpose_dest (no operand)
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
    bool acc_to_dest = false,
    bool exact_col_bcast = false>  // B2D COL broadcast: keep -0.0 and NaN in a 16-bit Dest
inline void llk_math_eltwise_unary_datacopy_init() {
    constexpr std::uint8_t RegFmt = ckernel::infer_unpack_reg_fmt(DESC.format, is_fp32_dest_acc_en);
    if constexpr (exact_col_bcast) {
        // The LLK uses only the total face count (as the legacy num_faces overload of the core passes it).
        llk_math_eltwise_unary_datacopy_init_impl<
            type,
            is_fp32_dest_acc_en,
            src_b_bcast_type,
            is_int_fpu_en,
            pack_mode,
            acc_to_dest,
            exact_col_bcast>(ckernel::tensor_shape_from_num_faces(FACE_R_DIM, DESC.shape.total_num_faces()), RegFmt);
    } else {
        llk_math_eltwise_unary_datacopy_init_impl<
            type,
            is_fp32_dest_acc_en,
            src_b_bcast_type,
            is_int_fpu_en,
            pack_mode,
            acc_to_dest>(DESC.shape.total_num_faces(), RegFmt);
    }
}

// Src zero-substitution flag for a copy, chosen by the derived register format (id-free equivalent of legacy
// copy_init's ckernel::math::_configure_copy_zero_flag_state_(get_operand_dst_format(cbid))): preserve bf16 -0.0 /
// 16b-int residuals, but flush fp8 (e4m3/e5m2) whose zero widens to a nonzero SrcA residual and must read back as
// 0. MATH-only config; records no format-reconfig diff. The fn masks to 0x1F.
// keep_zero_sign = false: float -0.0 and subnormals are flushed to +0.0 instead.
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false, bool keep_zero_sign = true>
inline void llk_math_eltwise_unary_datacopy_zero_flag_init() {
    ckernel::math::_configure_copy_zero_flag_state_(
        static_cast<std::uint32_t>(ckernel::infer_unpack_dst_format(DESC.format, is_fp32_dest_acc_en)), keep_zero_sign);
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

// Math side of an unpack-to-Dest copy (same names as Quasar). On BH math takes part: it hands Dest to the unpacker
// and waits for each tile (the unpack-to-Dest semaphore inside the datacopy).
template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_math_unpack_to_dest_init() {
    llk_math_eltwise_unary_datacopy_init<DESC, DataCopyType::A2D, is_fp32_dest_acc_en>();
    llk_math_eltwise_unary_datacopy_zero_flag_init<DESC, is_fp32_dest_acc_en>();
}

template <ckernel::experimental::LLKMemDescriptor DESC, bool is_fp32_dest_acc_en = false>
inline void llk_math_unpack_to_dest(std::uint32_t dst_index) {
    llk_math_eltwise_unary_datacopy<DESC, DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, true>(dst_index);
}
