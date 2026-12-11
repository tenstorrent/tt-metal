// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "ckernel_trisc_common.h"
#include "llk_operands.h"

/**
 * @brief True when a matmul operand runs on the 2x-packed MxFp4 source-register format (MxFp4_2x_B).
 *
 * @param operand_id: Operand id as returned by get_operand_id
 *
 * Base Quasar (8-row) unpacks every MxFp4 matmul operand as MxFp4_2x_B: there is no non-2x MxFp4 matmul there.
 * The 4-row variant has no MxFp4_2x formats (ckernel::trisc::HAS_MXFP4_2X_SRC_FORMAT), so an MxFp4 operand keeps the
 * generated unpack_dst_format[] table format (Float16_b) and this is false.
 * The math init, the unpack init and the unpack uninit of matmul all decide on this one predicate.
 */
inline bool matmul_operand_is_2x(const std::uint32_t operand_id) {
    return ckernel::trisc::HAS_MXFP4_2X_SRC_FORMAT &&
           static_cast<DataFormat>(get_operand_src_format(operand_id)) == DataFormat::MxFp4;
}
