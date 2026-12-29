// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

#include "ckernel_trisc_common.h"
#include "tensix_types.h"
#include "llk_descriptor_read.h"
#include "tensor_shape.h"

inline std::uint32_t get_operand_id(std::uint32_t operand) { return (operand); }

inline const std::uint32_t get_operand_src_format(const std::uint32_t operand_id) {
    return unpack_src_format[operand_id];
}

// True when an MxFp4 operand runs as the 2x-packed source-register format (MxFp4_2x_B). That format exists on
// base Quasar only; on the 4-row variant an MxFp4 operand keeps the unpack_dst_format[] table format.
inline bool is_operand_mxfp4_2x(const std::uint32_t operand_id) {
    return ckernel::trisc::HAS_MXFP4_2X_SRC_FORMAT &&
           static_cast<DataFormat>(get_operand_src_format(operand_id)) == DataFormat::MxFp4;
}

inline const std::uint32_t get_operand_dst_format(const std::uint32_t operand_id) {
    return unpack_dst_format[operand_id];
}

// UNP_DEST does not widen or narrow (see is_quasar_unpack_reconfig_pair_supported), so the operand width must match the
// DEST width, else SrcA / SrcB. Int8, UInt8 and Int16 copies keep the dest route on 32-bit DEST, because typecast
// needs it and the FPU cannot datacopy Int16 into a 32-bit DEST. Int8 and UInt8 broadcasts stay on SrcB, since the
// to-dest broadcast needs the widths to match. An Int16 broadcast into a 32-bit DEST is not supported: the SrcB
// broadcast runs ELWADD there, which cannot take Int16 either.
// constexpr so compile-time callers (kernel_lib chain.inl) use this same rule instead of a copy.
template <bool is_broadcast = false>
constexpr bool operand_fits_unpack_to_dest(const std::uint32_t operand_id) {
    const auto fmt = static_cast<DataFormat>(unpack_dst_format[operand_id]);
    const bool is_32bit = (fmt == DataFormat::Float32) || (fmt == DataFormat::Int32);
    const bool is_narrow_int = (fmt == DataFormat::Int8) || (fmt == DataFormat::UInt8) || (fmt == DataFormat::Int16);
    return (!is_broadcast && is_narrow_int) || (is_32bit == DST_ACCUM_MODE);
}

inline const std::uint32_t get_operand_num_faces(const std::uint32_t operand_id) {
    return static_cast<std::uint32_t>(ckernel::read_descriptor<unpack_tile_num_faces>(operand_id));
}

inline const std::uint32_t get_operand_face_r_dim(const std::uint32_t operand_id) {
    return static_cast<std::uint32_t>(ckernel::read_descriptor<unpack_tile_face_r_dim>(operand_id));
}

inline const std::uint32_t get_operand_narrow_tile(const std::uint32_t operand_id) {
    return static_cast<std::uint32_t>(ckernel::read_descriptor<unpack_narrow_tile>(operand_id));
}

inline ckernel::TensorShape get_operand_tensor_shape(const std::uint32_t operand_id) {
    return ckernel::TensorShape{
        ckernel::read_descriptor<unpack_tile_face_r_dim>(operand_id),
        ckernel::MAX_FACE_C_DIM,
        ckernel::read_descriptor<unpack_num_faces_r_dim>(operand_id),
        ckernel::read_descriptor<unpack_num_faces_c_dim>(operand_id)};
}

// Compile-time version for future support when operands are passed as compile-time constants.
template <std::uint32_t operand_id>
constexpr ckernel::TensorShape get_operand_tensor_shape() {
    return ckernel::TensorShape{
        unpack_tile_face_r_dim[operand_id],
        ckernel::MAX_FACE_C_DIM,
        unpack_num_faces_r_dim[operand_id],
        unpack_num_faces_c_dim[operand_id]};
}
