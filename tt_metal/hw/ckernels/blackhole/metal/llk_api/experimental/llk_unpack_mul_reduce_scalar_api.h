// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "experimental/llk_unpack_mul_reduce_scalar.h"
#include "llk_unpack_common_api.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK MUL REDUCE SCALAR
 *************************************************************************/

inline void llk_unpack_mul_reduce_scalar_init(const std::uint32_t operandA, const std::uint32_t operandB) {
    SAN_HOOK(unsupported());
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);

    LLK_ASSERT_BLOCK(are_unpackers_AB_configured_correctly(
        unpack_src_format[operandA_id],
        unpack_dst_format[operandA_id],
        unpack_src_format[operandB_id],
        unpack_dst_format[operandB_id],
        get_operand_tensor_shape(operandA_id),
        get_operand_tensor_shape(operandB_id)));

    _llk_unpack_mul_reduce_scalar_init_(get_operand_tensor_shape(operandA_id), get_operand_tensor_shape(operandB_id));
}

inline void llk_unpack_mul_reduce_scalar_tile(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b) {
    SAN_HOOK(unsupported());
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    const std::uint32_t address_a = get_local_cb_interface(operandA_id).fifo_rd_ptr - 1 +
                                    get_local_cb_interface(operandA_id).fifo_page_size * tile_index_a;
    const std::uint32_t address_b = get_local_cb_interface(operandB_id).fifo_rd_ptr - 1 +
                                    get_local_cb_interface(operandB_id).fifo_page_size * tile_index_b;

    LLK_ASSERT(cb_access_within_bounds(operandA_id, tile_index_a, 1), "Indexed tile read exceeds CB boundary");
    LLK_ASSERT(cb_access_within_bounds(operandB_id, tile_index_b, 1), "Indexed tile read exceeds CB boundary");

    _llk_unpack_mul_reduce_scalar_tile_(address_a, address_b);
}

inline void llk_unpack_mul_reduce_scalar_switch_to_reduce() {
    SAN_HOOK(unsupported());
    _llk_unpack_mul_reduce_scalar_switch_to_reduce_();
}
