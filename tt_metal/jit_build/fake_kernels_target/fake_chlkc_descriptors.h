// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Stub values normally generated at JIT time in chlkc_descriptors.h.
#define _TT_FILL4(v) v, v, v, v
#define _TT_FILL32(v) \
    _TT_FILL4(v), _TT_FILL4(v), _TT_FILL4(v), _TT_FILL4(v), _TT_FILL4(v), _TT_FILL4(v), _TT_FILL4(v), _TT_FILL4(v)

constexpr unsigned char pack_src_format[32] = {_TT_FILL32(255)};
constexpr unsigned char pack_dst_format[32] = {_TT_FILL32(255)};
constexpr uint8_t pack_tile_num_faces[32] = {_TT_FILL32(4)};
constexpr uint8_t pack_partial_face[32] = {_TT_FILL32(0)};
constexpr uint8_t pack_tile_face_r_dim[32] = {_TT_FILL32(16)};
constexpr uint8_t pack_narrow_tile[32] = {_TT_FILL32(0)};
constexpr uint8_t pack_tile_r_dim[32] = {_TT_FILL32(32)};
constexpr uint8_t pack_tile_c_dim[32] = {_TT_FILL32(32)};
constexpr uint16_t pack_tile_size[32] = {_TT_FILL32(1088)};
constexpr uint8_t pack_num_faces_r_dim[32] = {_TT_FILL32(2)};
constexpr uint8_t pack_num_faces_c_dim[32] = {_TT_FILL32(2)};

constexpr std::int32_t unpack_src_format[32] = {_TT_FILL32(255)};
constexpr std::int32_t unpack_dst_format[32] = {_TT_FILL32(255)};
constexpr uint8_t unpack_tile_num_faces[32] = {_TT_FILL32(4)};
constexpr uint8_t unpack_partial_face[32] = {_TT_FILL32(0)};
constexpr uint8_t unpack_tile_face_r_dim[32] = {_TT_FILL32(16)};
constexpr uint8_t unpack_narrow_tile[32] = {_TT_FILL32(0)};
constexpr uint8_t unpack_tile_r_dim[32] = {_TT_FILL32(32)};
constexpr uint8_t unpack_tile_c_dim[32] = {_TT_FILL32(32)};
constexpr uint16_t unpack_tile_size[32] = {_TT_FILL32(1088)};
constexpr uint8_t unpack_num_faces_r_dim[32] = {_TT_FILL32(2)};
constexpr uint8_t unpack_num_faces_c_dim[32] = {_TT_FILL32(2)};

#undef _TT_FILL32
#undef _TT_FILL4

#ifdef COMPILE_FOR_TRISC
#include "ckernel_defs.h"
#include "llk_defs.h"
constexpr bool DST_ACCUM_MODE = false;
#define DST_SYNC_MODE DstSync::SyncHalf
constexpr bool APPROX = true;
constexpr ckernel::MathFidelity MATH_FIDELITY = ckernel::MathFidelity::HiFi4;
#endif  // COMPILE_FOR_TRISC
