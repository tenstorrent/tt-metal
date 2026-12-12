// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "experimental/llk_unpack_AB_sdpa_fused16.h"
#include "llk_unpack_common_api.h"
#include "sanitizer/api.h"

template <bool transpose>
inline void llk_unpack_AB_sdpa_fused16_qk_init(const std::uint32_t ct_dim) {
    SAN_HOOK(unsupported());
    _llk_unpack_AB_sdpa_fused16_qk_init_<transpose>(ct_dim);
}

// k_tile_offset: tiles past the front of operand_k where the K chunk starts; the address wraps at the end of the CB.
inline void llk_unpack_AB_sdpa_fused16_qk(
    const std::uint32_t operand_q0,
    const std::uint32_t operand_q1,
    const std::uint32_t operand_k,
    const std::uint32_t operand_mask,
    const std::uint32_t k_tile_offset,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t row_stride,
    const bool mask_chunk) {
    SAN_HOOK(unsupported());
    const auto& k_if = get_local_cb_interface(get_operand_id(operand_k));
    std::uint32_t k_rd_ptr = k_if.fifo_rd_ptr + k_tile_offset * k_if.fifo_page_size;
    if (k_rd_ptr >= k_if.fifo_limit) {
        k_rd_ptr -= k_if.fifo_size;
    }
    const std::uint32_t address_mask =
        mask_chunk ? get_local_cb_interface(get_operand_id(operand_mask)).fifo_rd_ptr - 1 : 0;
    _llk_unpack_AB_sdpa_fused16_qk_(
        k_rd_ptr - 1,
        get_local_cb_interface(get_operand_id(operand_q0)).fifo_rd_ptr - 1,
        get_local_cb_interface(get_operand_id(operand_q1)).fifo_rd_ptr - 1,
        address_mask,
        k_if.fifo_page_size,
        kt_dim,
        ct_dim,
        row_stride,
        mask_chunk);
}
