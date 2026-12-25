// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_unpack_AB_api.h"  // legacy CB-id API + unified llk_unpack_AB_init_impl / llk_unpack_AB_impl
#include "data_format_derive.h"
#include "experimental/2_0/llk_unpack_A.h"  // llk_unpack_float32_format_srca
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK AB -- LLKOperand (id-free, compile-time NTTP) overloads
 *
 * Same function names as the CB-id API (llk_unpack_AB_init / llk_unpack_AB), distinguished by taking an
 * LLKMemDescriptor (of operand A -- the shape source, mirroring the CB-id API) as the first NTTP. AB unpack
 * is FORMAT-FREE at the op level (src/dst formats are programmed once at compute_kernel_hw_startup), so the
 * op forwards only the two runtime L1 base pointers (from cb_operand_helpers.h::cb_read_address). The one
 * exception is a Float32 operand A at a 32-bit Dest: the init programs its Src format on unpacker A, which an
 * unpack-to-Dest copy earlier in the kernel leaves at Float32 (see experimental/2_0/llk_unpack_A.h). Both
 * overloads forward to the same unified cores as the CB-id API. NONE / COL / SCALAR need no operand-B format;
 * the ROW broadcast path additionally consumes operand B's L1 format, passed as the OperandBFormat NTTP (the
 * id-free stand-in for the CB-id API's unpack_src_format[operandB_id]); it is [[maybe_unused]] for the others.
 *************************************************************************/

// DESC_B and the L1 bases are for Quasar, which programs both operands' buffer descriptors at init; Blackhole
// ignores them (B takes A's shape, as before).
template <
    ckernel::experimental::LLKMemDescriptor DESC_A,
    BroadcastType BType = BroadcastType::NONE,
    ckernel::experimental::LLKMemDescriptor DESC_B = DESC_A>
inline void llk_unpack_AB_init(
    const ckernel::Transpose transpose = ckernel::Transpose::None,
    [[maybe_unused]] const std::uint32_t l1_base_a = 0,
    [[maybe_unused]] const std::uint32_t l1_base_b = 0) {
    SAN_HOOK(unsupported());
    if constexpr (DESC_A.format == DataFormat::Float32) {
        constexpr DataFormat A = DESC_A.format;
        constexpr DataFormat B = DESC_B.format;
        llk_unpack_float32_format_srca<
            DESC_A,
            DST_ACCUM_MODE,
            static_cast<std::uint8_t>(ckernel::infer_unpack_dst_format_2op<A, B>(DST_ACCUM_MODE))>();
    }
    llk_unpack_AB_init_impl<BType>(DESC_A.shape, transpose);
}

// Operand B with its own geometry, e.g. a [1,32] ROW/SCALAR broadcast operand.
template <
    ckernel::experimental::LLKMemDescriptor DESC_A,
    ckernel::experimental::LLKMemDescriptor DESC_B,
    BroadcastType BType = BroadcastType::NONE>
inline void llk_unpack_AB_init(const ckernel::Transpose transpose = ckernel::Transpose::None) {
    SAN_HOOK(unsupported());
    if constexpr (DESC_A.format == DataFormat::Float32) {
        constexpr DataFormat A = DESC_A.format;
        constexpr DataFormat B = DESC_B.format;
        llk_unpack_float32_format_srca<
            DESC_A,
            DST_ACCUM_MODE,
            static_cast<std::uint8_t>(ckernel::infer_unpack_dst_format_2op<A, B>(DST_ACCUM_MODE))>();
    }
    llk_unpack_AB_init_impl<BType>(DESC_A.shape, DESC_B.shape, transpose);
}

template <
    ckernel::experimental::LLKMemDescriptor DESC_A,
    BroadcastType BType = BroadcastType::NONE,
    std::uint8_t OperandBFormat = 0>
inline void llk_unpack_AB(std::uint32_t base_ptr_a, std::uint32_t base_ptr_b, std::uint32_t bcast_row_idx = 0) {
    SAN_HOOK(unsupported());
    llk_unpack_AB_impl<BType>(base_ptr_a, base_ptr_b, bcast_row_idx, OperandBFormat);
}
