// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "experimental/llk_unpack_A_bcast_dest_reuse.h"
#include "llk_unpack_common_api.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK A - BCAST DEST REUSE
 *************************************************************************/

template <std::uint32_t num_tiles, BroadcastType BType>
inline void llk_unpack_A_bcast_dest_reuse_init(
    const std::uint32_t transpose_of_faces,
    const std::uint32_t within_face_16x16_transpose,
    const std::uint32_t operand) {
    SAN_HOOK(unsupported());
    const std::uint32_t operand_id = get_operand_id(operand);
    const std::uint32_t face_r_dim = get_operand_face_r_dim(operand_id);
    const std::uint32_t num_faces = get_operand_num_faces(operand_id);

    _llk_unpack_A_bcast_dest_reuse_init_<num_tiles, BType>(
        transpose_of_faces, within_face_16x16_transpose, face_r_dim, num_faces);
}
