// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/tilize_with_val_padding/device/factories/tilize_with_val_padding_factory_helper.hpp"

#include <bit>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/float8.hpp>
#include "ttnn/tensor/types.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
using namespace tt::tt_metal;

namespace ttnn::prim::detail {

uint32_t get_packed_value(const Tensor& tensor, const PadValue& pad_value) {
    return std::visit(
        [&tensor](auto&& pad_value) {
            using T = std::decay_t<decltype(pad_value)>;
            if constexpr (std::is_same_v<T, float>) {
                if (tensor.dtype() == DataType::BFLOAT16) {
                    bfloat16 bfloat_pad_value = bfloat16((pad_value));
                    return pack_two_bfloat16_into_uint32({bfloat_pad_value, bfloat_pad_value});
                }
                if (tensor.dtype() == DataType::UINT16) {
                    uint16_t uint16_pad_value = static_cast<uint16_t>(pad_value);
                    return ttnn::operations::data_movement::pack_two_uint16_into_uint32(
                        {uint16_pad_value, uint16_pad_value});
                }
                if (tensor.dtype() == DataType::FLOAT32) {
                    return std::bit_cast<uint32_t>(static_cast<float>(pad_value));
                }
                if (tensor.dtype() == DataType::INT32) {
                    return ttnn::operations::data_movement::pack_scalar_into_uint32(DataType::INT32, pad_value);
                }
                if (tensor.dtype() == DataType::FP8_E4M3) {  // 4 fp8 bytes per word
                    const float8_e4m3 v(static_cast<float>(pad_value));
                    return pack_four_float8_e4m3_into_uint32(v, v, v, v);
                }
                TT_FATAL(
                    tensor.dtype() == DataType::UINT32, "only supporting bfloat16, float32, and uint32/int32/uint16");
                return ttnn::operations::data_movement::pack_scalar_into_uint32(DataType::UINT32, pad_value);
            }
            if constexpr (std::is_same_v<T, uint32_t>) {
                if (tensor.dtype() == DataType::BFLOAT16) {
                    bfloat16 bfloat_pad_value = bfloat16((float)(pad_value));
                    return pack_two_bfloat16_into_uint32({bfloat_pad_value, bfloat_pad_value});
                }
                if (tensor.dtype() == DataType::UINT16) {
                    uint16_t uint16_pad_value = static_cast<uint16_t>(pad_value);
                    return ttnn::operations::data_movement::pack_two_uint16_into_uint32(
                        {uint16_pad_value, uint16_pad_value});
                }
                if (tensor.dtype() == DataType::FP8_E4M3) {  // 4 fp8 bytes per word
                    const float8_e4m3 v(static_cast<float>(pad_value));
                    return pack_four_float8_e4m3_into_uint32(v, v, v, v);
                }
                TT_FATAL(
                    tensor.dtype() == DataType::FLOAT32 or tensor.dtype() == DataType::INT32 or
                        tensor.dtype() == DataType::UINT32,
                    "only supporting bfloat16, float32, and int32/uint32/uint16");
                return ((pad_value));
            }
            TT_THROW("type not supported");
        },
        pad_value);
}

tt::DataFormat get_dfb_data_format(DataType dtype, tt::ARCH arch) {
    const tt::DataFormat format = datatype_to_dataformat_converter(dtype);
    // Quasar rejects UInt16 as a DFB format. The tilize kernels only move the 16-bit values, so Int16 holds them bit
    // for bit, as in get_untilize_with_unpadding_dfb_data_format.
    if (arch == tt::ARCH::QUASAR && format == tt::DataFormat::UInt16) {
        return tt::DataFormat::Int16;
    }
    return format;
}

}  // namespace ttnn::prim::detail
