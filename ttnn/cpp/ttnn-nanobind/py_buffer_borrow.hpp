// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/float8.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/memory/utils/memory_pin.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

// Borrowing a Python buffer as a HostBuffer, shared by the Tensor constructor (pytensor.cpp) and
// host_tensor_from_bytes (tensor.cpp) so that the pin, the GIL rule and the data type table live in one place.
namespace ttnn::tensor::py_buffer {

// The element size of a data type a Python buffer can be borrowed as, or nullopt: block-float and MX formats are
// sized by the device runtime and cannot be reinterpreted from fixed-width bytes. FP8_E4M3 is one byte per element
// and ROW_MAJOR only, so its bytes are its storage, every pattern included (subnormals, both NaNs).
inline std::optional<size_t> borrowable_element_size(tt::tt_metal::DataType dtype) {
    using tt::tt_metal::DataType;
    switch (dtype) {
        case DataType::BFLOAT16: return sizeof(bfloat16);
        case DataType::FLOAT32: return sizeof(float);
        case DataType::UINT32: return sizeof(uint32_t);
        case DataType::INT32: return sizeof(int32_t);
        case DataType::UINT16: return sizeof(uint16_t);
        case DataType::UINT8: return sizeof(uint8_t);
        case DataType::INT8: return sizeof(int8_t);
        case DataType::FP8_E4M3: return sizeof(float8_e4m3);
        default: return std::nullopt;
    }
}

// A HostBuffer over the memory of `buffer`: `elements` elements of `dtype` starting at its data pointer, no copy.
// The caller has checked that the buffer is contiguous and holds exactly `elements * borrowable_element_size(dtype)`
// bytes; this checks the alignment the element type needs and refuses data types that cannot be borrowed.
//
// The HostBuffer pins the Python object: a heap copy of the ndarray handle lives in the pin and is released with the
// last copy of the HostBuffer. nanobind guarantees the GIL for the thread that calls into C++, but that last release
// may run on a thread without it, so the deleter reacquires the GIL before dropping the Python reference.
//
// A read-only array (nb::ro) is accepted: HostBuffer has no read-only flavour, so the span is writable in type only,
// and nothing may write through it.
//
// With `copy_if_unaligned`, data that is not aligned for the element type (for example a tensor that views a
// safetensors mmap at an odd offset) is copied into an owned, aligned buffer instead of being refused.
template <typename... Args>
tt::tt_metal::HostBuffer borrow_py_buffer(
    const nanobind::ndarray<Args...>& buffer,
    tt::tt_metal::DataType dtype,
    size_t elements,
    bool copy_if_unaligned = false) {
    using Array = nanobind::ndarray<Args...>;
    using tt::tt_metal::DataType;
    using tt::tt_metal::HostBuffer;

    tt::tt_metal::MemoryPin pin(std::shared_ptr<Array>(new Array(buffer), [](Array* pinned) {
        nanobind::gil_scoped_acquire gil;
        delete pinned;
    }));
    std::byte* data = const_cast<std::byte*>(static_cast<const std::byte*>(buffer.data()));

    auto borrow = [&]<typename T>() -> HostBuffer {
        if (copy_if_unaligned && reinterpret_cast<uintptr_t>(data) % alignof(T) != 0) {
            std::vector<T> copy(elements);
            std::memcpy(copy.data(), data, elements * sizeof(T));
            return HostBuffer(std::move(copy));
        }
        TT_FATAL(
            reinterpret_cast<uintptr_t>(data) % alignof(T) == 0,
            "Cannot borrow a Python buffer as {}: its data starts at address {:#x}, which is not aligned to {} bytes",
            dtype,
            reinterpret_cast<uintptr_t>(data),
            alignof(T));
        return HostBuffer(ttsl::Span<T>(reinterpret_cast<T*>(data), elements), pin);
    };
    switch (dtype) {
        case DataType::BFLOAT16: return borrow.template operator()<bfloat16>();
        case DataType::FLOAT32: return borrow.template operator()<float>();
        case DataType::UINT32: return borrow.template operator()<uint32_t>();
        case DataType::INT32: return borrow.template operator()<int32_t>();
        case DataType::UINT16: return borrow.template operator()<uint16_t>();
        case DataType::UINT8: return borrow.template operator()<uint8_t>();
        case DataType::INT8: return borrow.template operator()<int8_t>();
        case DataType::FP8_E4M3: return borrow.template operator()<float8_e4m3>();
        default: TT_THROW("Cannot borrow a Python buffer as {}: only fixed-width data types can be borrowed", dtype);
    }
}

}  // namespace ttnn::tensor::py_buffer
