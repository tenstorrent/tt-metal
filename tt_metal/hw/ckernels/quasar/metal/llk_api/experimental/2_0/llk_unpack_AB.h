// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK unpack AB: same names and signatures as Blackhole's experimental/2_0/llk_unpack_AB.h. A -> SrcA
// (Unp0) and B -> SrcB (Unp1), fixed buffer-descriptor ids, B optionally broadcast.

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"
#include "llk_unpack_binary_broadcast_operands.h"
#include "llk_unpack_binary_operands.h"

/**
 * @brief Init for unpacking two operands: Unp0 / Unp1 descriptors at `l1_base_a` / `l1_base_b`, Src formats, MOP.
 * @tparam DESC_A, DESC_B: Operand descriptors (same tile shape).
 * @tparam BType: SrcB broadcast (NONE / COL / ROW / SCALAR).
 * @param transpose: Not supported on Quasar (must be None).
 * @param l1_base_a, l1_base_b: Buffer-descriptor bases (16B units); tile indices of @ref llk_unpack_AB are relative to
 * them.
 */
template <
    ckernel::experimental::LLKMemDescriptor DESC_A,
    BroadcastType BType = BroadcastType::NONE,
    ckernel::experimental::LLKMemDescriptor DESC_B = DESC_A>
__attribute__((noinline)) void llk_unpack_AB_init(
    [[maybe_unused]] const ckernel::Transpose transpose = ckernel::Transpose::None,
    const std::uint32_t l1_base_a = 0,
    const std::uint32_t l1_base_b = 0) {
    static_assert(
        DESC_A.shape == DESC_B.shape, "Quasar 2.0 llk_unpack_AB_init: A and B must have the same tile shape.");
    LLK_ASSERT(transpose == ckernel::Transpose::None, "Quasar 2.0 llk_unpack_AB_init: no transpose");
    namespace qd = ckernel::experimental::llk_detail;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        DESC_A.shape, l1_base_a, static_cast<std::uint32_t>(DESC_A.format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
        DESC_B.shape, l1_base_b, static_cast<std::uint32_t>(DESC_B.format));
    _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
        qd::src_format(DESC_A.format, DST_ACCUM_MODE), qd::src_format(DESC_B.format, DST_ACCUM_MODE));
    if constexpr (BType == BroadcastType::NONE) {
        _llk_unpack_binary_operands_init_(
            ckernel::trisc::BFD_ID_UNP0, ckernel::trisc::BFD_ID_UNP1, DESC_A.shape, 1 /*num_tiles*/);
    } else {
        _llk_unpack_binary_broadcast_operands_init_<BType>(
            ckernel::trisc::BFD_ID_UNP0, ckernel::trisc::BFD_ID_UNP1, DESC_A.shape, 1 /*num_tiles*/, DESC_B.format);
    }
    qd::tdma_guard_set_base<qd::UNP0>(l1_base_a);
    qd::tdma_guard_set_base<qd::UNP1>(l1_base_b);
}

/**
 * @brief Unpack A tile `tile_a` -> SrcA and B tile `tile_b` -> SrcB (indices relative to the init's bases).
 * @param bcast_row_idx: Quasar broadcasts row 0 only (must be 0). OperandBFormat: unused on Quasar.
 */
template <
    ckernel::experimental::LLKMemDescriptor DESC_A,
    BroadcastType BType = BroadcastType::NONE,
    std::uint8_t OperandBFormat = 0>
inline void llk_unpack_AB(
    const std::uint32_t tile_a, const std::uint32_t tile_b, [[maybe_unused]] const std::uint32_t bcast_row_idx = 0) {
    LLK_ASSERT(bcast_row_idx == 0, "Quasar 2.0 llk_unpack_AB: broadcasts row 0 only");
    namespace qd = ckernel::experimental::llk_detail;
    qd::tdma_guard_note<qd::UNP0>();
    qd::tdma_guard_note<qd::UNP1>();
    if constexpr (BType == BroadcastType::NONE) {
        _llk_unpack_binary_operands_(tile_a, tile_b, DESC_A.shape);
    } else {
        _llk_unpack_binary_broadcast_operands_(tile_a, tile_b, DESC_A.shape);
    }
}
