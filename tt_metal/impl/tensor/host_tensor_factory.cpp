// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/bfloat4.hpp>
#include <tt-metalium/data_formats/bfloat8.hpp>
#include <tt-metalium/memory/tensor/host_tensor.hpp>
#include <tt-metalium/memory/tensor/tensor_apis.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/experimental/tensor_apis_with_pad_values.hpp>
#include <tt-metalium/experimental/host_bfp_conversion.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/memory/utils/memory_pin.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include "mx_host_packing.hpp"
#include "tensor_impl.hpp"
#include "impl/data_format/bfp_tile_encode.hpp"
#include "common/executor.hpp"

#include <tt_stl/joined_tasks.hpp>
#include <tt_stl/span.hpp>
#include <tt_stl/fmt.hpp>

#include <algorithm>
#include <bit>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace tt::tt_metal {

namespace detail {

// Encode face rows directly from the logical matrix. The ordinary path first
// creates a full-size tile-layout buffer, only to read it once for BFP packing.
// A row stride also allows mesh column slices to bypass a contiguous copy.
// Keep the ordinary path for padding, nonstandard tiles and other source types.
template <typename T>
std::optional<HostTensor> try_encode_bfp_matrix(
    std::span<const T> buffer, const TensorSpec& spec, size_t row_stride = 0) {
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, bfloat16>) {
        const auto dtype = spec.data_type();
        const auto& tile = spec.tile();
        if ((dtype != DataType::BFLOAT4_B && dtype != DataType::BFLOAT8_B) || spec.layout() != Layout::TILE ||
            spec.logical_2d_shape() != spec.physical_shape() || tile.get_height() != 32 || tile.get_width() != 32 ||
            tile.get_face_shape()[0] != 16 || tile.get_face_shape()[1] != 16 || tile.get_transpose_within_face() ||
            tile.get_transpose_of_faces() || std::endian::native != std::endian::little) {
            return std::nullopt;
        }
        const size_t width = spec.physical_shape().width();
        const size_t height = spec.physical_shape().height();
        if (width % 32 != 0 || height % 32 != 0) {
            return std::nullopt;
        }
        row_stride = row_stride == 0 ? width : row_stride;
        if (row_stride < width || (height != 0 && width != 0 &&
                                   (buffer.size() < width || height - 1 > (buffer.size() - width) / row_stride))) {
            return std::nullopt;
        }
        auto encode = [&]<int bits>() {
            const BfpTileGeometry geometry(tile);
            const size_t tile_count = height * width / (geometry.height * geometry.width);
            const size_t bytes = tile_count * geometry.packed_bytes<bits>();
            TT_FATAL(
                bytes == spec.compute_packed_buffer_size_bytes(),
                "BFP encoder buffer size {} differs from tensor specification {}",
                bytes,
                spec.compute_packed_buffer_size_bytes());
            const size_t words = bytes / sizeof(uint32_t);
            // Workers initialize their own output pages. The array owner stays
            // attached to HostBuffer through every host-tensor copy and upload.
            auto packed = std::make_shared_for_overwrite<uint32_t[]>(words);
            encode_bfp_tiles<bits>(
                buffer.data(),
                reinterpret_cast<uint8_t*>(packed.get()),
                tile_count,
                geometry,
                true,
                row_stride,
                width / geometry.width);
            HostBuffer output(ttsl::Span<uint32_t>(packed.get(), words), MemoryPin(packed));
            return HostTensor::from_buffer(std::move(output), spec);
        };
        return dtype == DataType::BFLOAT8_B ? encode.template operator()<7>() : encode.template operator()<3>();
    }
    return std::nullopt;
}

}  // namespace detail

namespace experimental {
HostBuffer copy_transposed_bfloat16(std::span<const bfloat16> input, size_t rows, size_t columns) {
    TT_FATAL(columns != 0 && input.size() / columns == rows && input.size() % columns == 0, "Invalid matrix size");

    constexpr size_t block = 16;
    auto output = std::make_shared_for_overwrite<bfloat16[]>(input.size());
    const size_t row_blocks = (rows + block - 1) / block;
    auto copy_blocks = [&](size_t begin, size_t end) {
        for (size_t row_block = begin; row_block < end; ++row_block) {
            const size_t row = row_block * block;
            const size_t row_end = std::min(rows, row + block);
            for (size_t column = 0; column < columns; column += block) {
                const size_t column_end = std::min(columns, column + block);
                for (size_t i = row; i < row_end; ++i) {
                    for (size_t j = column; j < column_end; ++j) {
                        output[i * columns + j] = input[j * rows + i];
                    }
                }
            }
        }
    };

    auto& executor = detail::GetExecutor();
    const size_t chunks = std::min({row_blocks, executor.num_workers(), size_t{8}});
    // Each task owns complete output rows. Workers already in this pool copy
    // inline so nested conversions never wait for work from the same pool.
    if (chunks < 2 || executor.this_worker_id() != -1) {
        copy_blocks(0, row_blocks);
    } else {
        ttsl::run_joined_tasks(chunks, [&](size_t chunk) {
            return detail::async(
                [&, chunk] { copy_blocks(row_blocks * chunk / chunks, row_blocks * (chunk + 1) / chunks); });
        });
    }
    return HostBuffer(ttsl::Span<bfloat16>(output.get(), input.size()), MemoryPin(output));
}

template <typename T>
std::optional<HostTensor> try_create_bfp_host_tensor(
    std::span<const T> buffer, const TensorSpec& spec, size_t row_stride) {
    return detail::try_encode_bfp_matrix(buffer, spec, row_stride);
}

template std::optional<HostTensor> try_create_bfp_host_tensor<float>(std::span<const float>, const TensorSpec&, size_t);
template std::optional<HostTensor> try_create_bfp_host_tensor<bfloat16>(
    std::span<const bfloat16>, const TensorSpec&, size_t);
}  // namespace experimental

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

template <typename T>
HostTensor from_span_impl(std::span<const T> buffer, const TensorSpec& spec, T pad_value) {
    auto buffer_dtype = convert_to_data_type<T>();
    auto buffer_spec = TensorSpec(
        spec.logical_shape(),
        experimental::tensor_layout_with_custom_alignment(
            buffer_dtype, spec.page_config(), spec.memory_config(), spec.tensor_layout().get_alignment()));

    size_t volume = spec.logical_shape().volume();

    TT_FATAL(
        spec.layout() != Layout::ROW_MAJOR || spec.logical_2d_shape() != spec.physical_shape(),
        "Logical matches physical, don't support that case, use Tensor::from_span instead!");

    TT_FATAL(
        buffer.size() == volume, "Current buffer size is {} different from shape volume {}", buffer.size(), volume);
    if (spec.data_type() == DataType::BFLOAT8_B || spec.data_type() == DataType::BFLOAT4_B || is_mx(spec.data_type())) {
        TT_FATAL(spec.layout() == Layout::TILE, "Block float and MX types are only supported in TILE layout");
    }
    if (auto packed = detail::try_encode_bfp_matrix(buffer, spec)) {
        return std::move(*packed);
    }

    auto host_buffer = HostBuffer(tensor_impl::encode_tensor_data(ttsl::make_const_span(buffer), spec, pad_value));

    auto res = HostTensor::from_buffer(std::move(host_buffer), std::move(buffer_spec));
    return to_dtype(res, spec.data_type());
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

template <typename T>
HostTensor host_tensor_from_span_with_pad_value(std::span<const T> buffer, TensorSpec spec, T pad_value) {
    if (spec.layout() != Layout::ROW_MAJOR || spec.logical_2d_shape() != spec.physical_shape()) {
        // If the logical shape doesn't match the physical shape, we need to encode the data
        // and write the result to a new buffer. This branch avoids the extra copy that
        // would otherwise occur in the from_vector function call.
        return CMAKE_UNIQUE_NAMESPACE::from_span_impl(buffer, spec, pad_value);
    }
    return host_tensor_from_vector_with_pad_value(
        std::vector<T>(buffer.begin(), buffer.end()), std::move(spec), pad_value);
}

template <typename T>
HostTensor HostTensor::from_span(std::span<const T> buffer, TensorSpec spec) {
    return host_tensor_from_span_with_pad_value(buffer, std::move(spec), T{0});
}

template <typename T>
HostTensor HostTensor::from_borrowed_data(ttsl::Span<T> buffer, const Shape& shape, MemoryPin pin) {
    size_t volume = shape.volume();
    TT_FATAL(buffer.size() == volume, "Buffer size {} differs from shape volume {}", buffer.size(), volume);

    auto host_buffer = HostBuffer(buffer, std::move(pin));
    auto buffer_dtype = convert_to_data_type<T>();
    TensorSpec tensor_spec(shape, TensorLayout(buffer_dtype, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));

    return HostTensor::from_buffer(std::move(host_buffer), std::move(tensor_spec));
}

template <typename T>
HostTensor host_tensor_from_vector_with_pad_value(const std::vector<T>& buffer, TensorSpec spec, T pad_value) {
    return host_tensor_from_span_with_pad_value(ttsl::make_const_span(buffer), std::move(spec), pad_value);
}

template <typename T>
// NOLINTNEXTLINE(performance-unnecessary-value-param) -- Preserve the by-value factory API and caller move semantics.
HostTensor host_tensor_from_vector_with_pad_value(std::vector<T>&& buffer, TensorSpec spec, T pad_value) {
    size_t volume = spec.logical_shape().volume();
    TT_FATAL(buffer.size() == volume, "Buffer size {} differs from shape volume {}", buffer.size(), volume);

    if (spec.data_type() == DataType::BFLOAT8_B || spec.data_type() == DataType::BFLOAT4_B || is_mx(spec.data_type())) {
        TT_FATAL(spec.layout() == Layout::TILE, "Block float and MX types only supported in TILE layout");
    }
    if (auto packed = detail::try_encode_bfp_matrix(ttsl::make_const_span(buffer), spec)) {
        return std::move(*packed);
    }

    auto buffer_dtype = convert_to_data_type<T>();
    auto buffer_spec = TensorSpec(
        spec.logical_shape(),
        experimental::tensor_layout_with_custom_alignment(
            buffer_dtype, spec.page_config(), spec.memory_config(), spec.tensor_layout().get_alignment()));

    auto host_buffer =
        buffer_spec.layout() == Layout::ROW_MAJOR && buffer_spec.logical_2d_shape() == buffer_spec.physical_shape()
            ? HostBuffer(std::move(buffer))
            : HostBuffer(tensor_impl::encode_tensor_data(ttsl::make_const_span(buffer), spec, pad_value));

    auto res = HostTensor::from_buffer(std::move(host_buffer), std::move(buffer_spec));
    return to_dtype(res, spec.data_type());
}

template <typename T>
HostTensor HostTensor::from_vector(const std::vector<T>& buffer, TensorSpec spec) {
    return host_tensor_from_vector_with_pad_value(buffer, std::move(spec), T{0});
}

template <typename T>
HostTensor HostTensor::from_vector(std::vector<T>&& buffer, TensorSpec spec) {
    return host_tensor_from_vector_with_pad_value(std::move(buffer), std::move(spec), T{0});
}

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

template <typename T>
std::vector<T> to_vector_generic(const HostTensor& tensor) {
    TT_FATAL(
        tensor.dtype() == convert_to_data_type<T>(),
        "Unsupported data type for to_vector: got {}, expected: {}",
        tensor.dtype(),
        convert_to_data_type<T>());

    const auto& tensor_spec = tensor.tensor_spec();
    auto data = host_buffer::get_as<const T>(tensor);
    if (tensor_spec.layout() == Layout::ROW_MAJOR && tensor_spec.logical_2d_shape() == tensor_spec.physical_shape()) {
        return std::vector<T>(data.begin(), data.end());
    }
    return tensor_impl::decode_tensor_data(data, tensor_spec);
}

std::vector<float> to_vector_float(const HostTensor& tensor) {
    switch (tensor.dtype()) {
        case DataType::BFLOAT16: {
            auto buffer = host_buffer::get_as<bfloat16>(tensor);
            std::vector<float> physical_data;
            physical_data.reserve(buffer.size());
            std::transform(buffer.begin(), buffer.end(), std::back_inserter(physical_data), [](bfloat16 val) {
                return static_cast<float>(val);
            });
            const auto& tensor_spec = tensor.tensor_spec();
            if (tensor_spec.layout() == Layout::ROW_MAJOR &&
                tensor_spec.logical_2d_shape() == tensor_spec.physical_shape()) {
                return physical_data;
            }
            return tensor_impl::decode_tensor_data(ttsl::make_const_span(physical_data), tensor_spec);
        }
        case DataType::FLOAT32: {
            auto buffer = host_buffer::get_as<float>(tensor);
            return tensor_impl::decode_tensor_data(buffer, tensor.tensor_spec());
        }
        case DataType::BFLOAT8_B:
        case DataType::BFLOAT4_B: {
            const auto& tile = tensor.tensor_spec().tile();
            auto buffer = host_buffer::get_as<uint32_t>(tensor);
            std::vector<float> unpacked_data =
                tensor.dtype() == DataType::BFLOAT8_B
                    ? unpack_bfp8_tiles_into_float_vec(buffer, /*row_major_output=*/false, /*is_exp_a=*/false, tile)
                    : unpack_bfp4_tiles_into_float_vec(buffer, /*row_major_output=*/false, /*is_exp_a=*/false, tile);
            return tensor_impl::decode_tensor_data(ttsl::make_const_span(unpacked_data), tensor.tensor_spec());
        }
        case DataType::MXFP8_E4M3:
        case DataType::MXFP8_E5M2:
        case DataType::MXFP6_E2M3:
        case DataType::MXFP6_E3M2:
        case DataType::MXFP4:
        case DataType::MXINT8:
        case DataType::MXINT4:
        case DataType::MXINT2: {
            auto buffer = host_buffer::get_as<uint32_t>(tensor);
            std::vector<float> unpacked_data = tensor_impl::unpack_mx_tiles_into_float_vec(
                tensor.dtype(), buffer, /*row_major_output=*/false, tensor.tensor_spec().tile());
            return tensor_impl::decode_tensor_data(ttsl::make_const_span(unpacked_data), tensor.tensor_spec());
        }
        default: {
            TT_THROW("Cannot convert HostTensor to vector<float> for data type: {}", tensor.dtype());
        }
    }
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

template <typename T>
std::vector<T> HostTensor::to_vector() const {
    if constexpr (std::is_same_v<T, float>) {
        return CMAKE_UNIQUE_NAMESPACE::to_vector_float(*this);
    }
    return CMAKE_UNIQUE_NAMESPACE::to_vector_generic<T>(*this);
}

// ============================================================================
// Explicit template instantiations
// ============================================================================

template HostTensor host_tensor_from_span_with_pad_value<bfloat16>(ttsl::Span<const bfloat16>, TensorSpec, bfloat16);
template HostTensor host_tensor_from_span_with_pad_value<float>(ttsl::Span<const float>, TensorSpec, float);
template HostTensor host_tensor_from_span_with_pad_value<int32_t>(ttsl::Span<const int32_t>, TensorSpec, int32_t);
template HostTensor host_tensor_from_span_with_pad_value<uint32_t>(ttsl::Span<const uint32_t>, TensorSpec, uint32_t);
template HostTensor host_tensor_from_span_with_pad_value<uint16_t>(ttsl::Span<const uint16_t>, TensorSpec, uint16_t);
template HostTensor host_tensor_from_span_with_pad_value<uint8_t>(ttsl::Span<const uint8_t>, TensorSpec, uint8_t);
template HostTensor host_tensor_from_span_with_pad_value<int8_t>(ttsl::Span<const int8_t>, TensorSpec, int8_t);

template HostTensor HostTensor::from_span<bfloat16>(ttsl::Span<const bfloat16>, TensorSpec);
template HostTensor HostTensor::from_span<float>(ttsl::Span<const float>, TensorSpec);
template HostTensor HostTensor::from_span<int32_t>(ttsl::Span<const int32_t>, TensorSpec);
template HostTensor HostTensor::from_span<uint32_t>(ttsl::Span<const uint32_t>, TensorSpec);
template HostTensor HostTensor::from_span<uint16_t>(ttsl::Span<const uint16_t>, TensorSpec);
template HostTensor HostTensor::from_span<uint8_t>(ttsl::Span<const uint8_t>, TensorSpec);
template HostTensor HostTensor::from_span<int8_t>(ttsl::Span<const int8_t>, TensorSpec);

template HostTensor HostTensor::from_borrowed_data<bfloat16>(ttsl::Span<bfloat16>, const Shape&, MemoryPin);
template HostTensor HostTensor::from_borrowed_data<float>(ttsl::Span<float>, const Shape&, MemoryPin);
template HostTensor HostTensor::from_borrowed_data<int32_t>(ttsl::Span<int32_t>, const Shape&, MemoryPin);
template HostTensor HostTensor::from_borrowed_data<uint32_t>(ttsl::Span<uint32_t>, const Shape&, MemoryPin);
template HostTensor HostTensor::from_borrowed_data<uint16_t>(ttsl::Span<uint16_t>, const Shape&, MemoryPin);
template HostTensor HostTensor::from_borrowed_data<uint8_t>(ttsl::Span<uint8_t>, const Shape&, MemoryPin);
template HostTensor HostTensor::from_borrowed_data<int8_t>(ttsl::Span<int8_t>, const Shape&, MemoryPin);

template HostTensor host_tensor_from_vector_with_pad_value<bfloat16>(
    const std::vector<bfloat16>&, TensorSpec, bfloat16);
template HostTensor host_tensor_from_vector_with_pad_value<float>(const std::vector<float>&, TensorSpec, float);
template HostTensor host_tensor_from_vector_with_pad_value<int32_t>(const std::vector<int32_t>&, TensorSpec, int32_t);
template HostTensor host_tensor_from_vector_with_pad_value<uint32_t>(
    const std::vector<uint32_t>&, TensorSpec, uint32_t);
template HostTensor host_tensor_from_vector_with_pad_value<uint16_t>(
    const std::vector<uint16_t>&, TensorSpec, uint16_t);
template HostTensor host_tensor_from_vector_with_pad_value<uint8_t>(const std::vector<uint8_t>&, TensorSpec, uint8_t);
template HostTensor host_tensor_from_vector_with_pad_value<int8_t>(const std::vector<int8_t>&, TensorSpec, int8_t);

template HostTensor host_tensor_from_vector_with_pad_value<bfloat16>(std::vector<bfloat16>&&, TensorSpec, bfloat16);
template HostTensor host_tensor_from_vector_with_pad_value<float>(std::vector<float>&&, TensorSpec, float);
template HostTensor host_tensor_from_vector_with_pad_value<int32_t>(std::vector<int32_t>&&, TensorSpec, int32_t);
template HostTensor host_tensor_from_vector_with_pad_value<uint32_t>(std::vector<uint32_t>&&, TensorSpec, uint32_t);
template HostTensor host_tensor_from_vector_with_pad_value<uint16_t>(std::vector<uint16_t>&&, TensorSpec, uint16_t);
template HostTensor host_tensor_from_vector_with_pad_value<uint8_t>(std::vector<uint8_t>&&, TensorSpec, uint8_t);
template HostTensor host_tensor_from_vector_with_pad_value<int8_t>(std::vector<int8_t>&&, TensorSpec, int8_t);

template HostTensor HostTensor::from_vector<bfloat16>(const std::vector<bfloat16>&, TensorSpec);
template HostTensor HostTensor::from_vector<float>(const std::vector<float>&, TensorSpec);
template HostTensor HostTensor::from_vector<int32_t>(const std::vector<int32_t>&, TensorSpec);
template HostTensor HostTensor::from_vector<uint32_t>(const std::vector<uint32_t>&, TensorSpec);
template HostTensor HostTensor::from_vector<uint16_t>(const std::vector<uint16_t>&, TensorSpec);
template HostTensor HostTensor::from_vector<uint8_t>(const std::vector<uint8_t>&, TensorSpec);
template HostTensor HostTensor::from_vector<int8_t>(const std::vector<int8_t>&, TensorSpec);

template HostTensor HostTensor::from_vector<bfloat16>(std::vector<bfloat16>&&, TensorSpec);
template HostTensor HostTensor::from_vector<float>(std::vector<float>&&, TensorSpec);
template HostTensor HostTensor::from_vector<int32_t>(std::vector<int32_t>&&, TensorSpec);
template HostTensor HostTensor::from_vector<uint32_t>(std::vector<uint32_t>&&, TensorSpec);
template HostTensor HostTensor::from_vector<uint16_t>(std::vector<uint16_t>&&, TensorSpec);
template HostTensor HostTensor::from_vector<uint8_t>(std::vector<uint8_t>&&, TensorSpec);
template HostTensor HostTensor::from_vector<int8_t>(std::vector<int8_t>&&, TensorSpec);

template std::vector<float> HostTensor::to_vector() const;
template std::vector<bfloat16> HostTensor::to_vector() const;
template std::vector<int32_t> HostTensor::to_vector() const;
template std::vector<uint32_t> HostTensor::to_vector() const;
template std::vector<uint16_t> HostTensor::to_vector() const;
template std::vector<uint8_t> HostTensor::to_vector() const;
template std::vector<int8_t> HostTensor::to_vector() const;

}  // namespace tt::tt_metal
