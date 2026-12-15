// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

#include "tensor_shape.h"

// Metal specific overrides -- No support for partial tiles so hard-code to fixed 32x32 sizes
inline uint32_t get_output_id(uint32_t output) { return (output); }

inline const uint32_t get_output_base_id() {
    const uint32_t OUTPUT_BASE_ID = 16;
    return (OUTPUT_BASE_ID);
}

inline const unsigned char get_output_src_format(const std::uint32_t output_id) { return pack_src_format[output_id]; }

inline const unsigned char get_output_dst_format(const std::uint32_t output_id) { return pack_dst_format[output_id]; }

inline const uint32_t get_output_num_faces(const std::uint32_t output_id) {
    return (uint32_t)pack_tile_num_faces[output_id];
}

inline const uint32_t get_output_partial_face(const std::uint32_t output_id) {
    return (uint32_t)pack_partial_face[output_id];
}

inline const uint32_t get_output_face_r_dim(const std::uint32_t output_id) {
    return (uint32_t)pack_tile_face_r_dim[output_id];
}

inline const uint32_t get_output_narrow_tile(const std::uint32_t output_id) {
    return (uint32_t)pack_narrow_tile[output_id];
}

inline const uint32_t get_output_tile_r_dim(const std::uint32_t output_id) {
    return (uint32_t)pack_tile_r_dim[output_id];
}

inline const uint32_t get_output_tile_c_dim(const std::uint32_t output_id) {
    return (uint32_t)pack_tile_c_dim[output_id];
}

// The pack face geometry tables side by side, so one base address reaches all three fields of a shape.
inline constexpr auto pack_tensor_shape_table = [] {
    constexpr std::uint32_t num_outputs = sizeof(pack_tile_face_r_dim) / sizeof(pack_tile_face_r_dim[0]);
    struct Table {
        std::uint8_t face_r_dim[num_outputs];
        std::uint8_t num_faces_r_dim[num_outputs];
        std::uint8_t num_faces_c_dim[num_outputs];
    } table{};
    for (std::uint32_t i = 0; i < num_outputs; i++) {
        table.face_r_dim[i] = pack_tile_face_r_dim[i];
        table.num_faces_r_dim[i] = pack_num_faces_r_dim[i];
        table.num_faces_c_dim[i] = pack_num_faces_c_dim[i];
    }
    return table;
}();

// True when every output has the same shape (the common case: all CBs hold 32x32 tiles).
inline constexpr bool pack_tensor_shape_uniform = [] {
    constexpr std::uint32_t num_outputs = sizeof(pack_tensor_shape_table.face_r_dim);
    for (std::uint32_t i = 1; i < num_outputs; i++) {
        if (pack_tensor_shape_table.face_r_dim[i] != pack_tensor_shape_table.face_r_dim[0] ||
            pack_tensor_shape_table.num_faces_r_dim[i] != pack_tensor_shape_table.num_faces_r_dim[0] ||
            pack_tensor_shape_table.num_faces_c_dim[i] != pack_tensor_shape_table.num_faces_c_dim[0]) {
            return false;
        }
    }
    return true;
}();

inline ckernel::TensorShape get_output_tensor_shape(const std::uint32_t output_id) {
    if constexpr (pack_tensor_shape_uniform) {
        // A compile-time shape: the fields fold into the callers, no table load.
        return ckernel::TensorShape{
            pack_tensor_shape_table.face_r_dim[0],
            ckernel::MAX_FACE_C_DIM,
            pack_tensor_shape_table.num_faces_r_dim[0],
            pack_tensor_shape_table.num_faces_c_dim[0]};
    }
    return ckernel::TensorShape{
        pack_tensor_shape_table.face_r_dim[output_id],
        ckernel::MAX_FACE_C_DIM,
        pack_tensor_shape_table.num_faces_r_dim[output_id],
        pack_tensor_shape_table.num_faces_c_dim[output_id]};
}
