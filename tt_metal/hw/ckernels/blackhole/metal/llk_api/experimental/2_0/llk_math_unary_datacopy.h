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
    llk_math_eltwise_unary_datacopy_init_impl<
        type,
        is_fp32_dest_acc_en,
        src_b_bcast_type,
        is_int_fpu_en,
        pack_mode,
        acc_to_dest>(DESC.shape.total_num_faces(), RegFmt);
}

// Src zero-substitution flag for a copy, chosen by the derived register format (id-free equivalent of legacy
// copy_init's _configure_datacopy_a2d_zero_flag_state_(get_operand_dst_format(cbid))): preserve bf16 -0.0 /
// 16b-int residuals, but flush fp8 (e4m3/e5m2) whose zero widens to a nonzero SrcA residual and must read back as
// 0; clear when the copy runs as ELWADD, as the datacopy init sets it. MATH-only config; records no format-reconfig
// diff.
template <
    ckernel::experimental::LLKMemDescriptor DESC,
    bool is_fp32_dest_acc_en = false,
    DataCopyType type = DataCopyType::A2D,
    BroadcastType src_b_bcast_type = BroadcastType::NONE>
inline void llk_math_eltwise_unary_datacopy_zero_flag_init() {
    constexpr std::uint32_t dst_format =
        static_cast<std::uint32_t>(ckernel::infer_unpack_dst_format(DESC.format, is_fp32_dest_acc_en));
    if constexpr (type == DataCopyType::B2D) {
        _configure_datacopy_b2d_zero_flag_state_<src_b_bcast_type, is_fp32_dest_acc_en>(dst_format);
    } else {
        _configure_datacopy_a2d_zero_flag_state_<is_fp32_dest_acc_en>(dst_format);
    }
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
