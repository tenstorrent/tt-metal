// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"

#include <cstdint>
#include <type_traits>

// The type that get_value_from_tile and write_value_to_tile use for an element of data_format_size bytes.
template <uint32_t data_format_size>
using type_from_data_format_size_t = std::conditional_t<
    data_format_size == sizeof(uint8_t),
    uint8_t,
    std::conditional_t<
        data_format_size == sizeof(uint32_t),
        uint32_t,
        std::conditional_t<data_format_size == sizeof(uint64_t), uint64_t, uint16_t>>>;

template <typename T>
FORCE_INLINE uint32_t read_data_from_type(const uint32_t l1_addr, const uint32_t count) {
    volatile tt_l1_ptr T* ptr = reinterpret_cast<volatile tt_l1_ptr T*>(l1_addr);
    return ptr[count];
}

FORCE_INLINE uint32_t get_value_from_tile(
    const uint32_t l1_read_addr, const uint32_t count, const uint32_t input_index_tensor_data_format_size) {
    switch (input_index_tensor_data_format_size) {
        case sizeof(uint8_t): {  // 1
            return read_data_from_type<uint8_t>(l1_read_addr, count);
        }
        case sizeof(uint16_t): {  // 2
            return read_data_from_type<uint16_t>(l1_read_addr, count);
        }
        case sizeof(uint32_t): {  // 4
            return read_data_from_type<uint32_t>(l1_read_addr, count);
        }
        case sizeof(uint64_t): {  // 8
            return read_data_from_type<uint64_t>(l1_read_addr, count);
        }
        default: {
            return read_data_from_type<uint16_t>(l1_read_addr, count);
        }
    }
}

template <typename T>
FORCE_INLINE void write_data_from_type(const uint32_t l1_addr, const uint32_t count, const uint32_t value) {
    volatile tt_l1_ptr T* ptr = reinterpret_cast<volatile tt_l1_ptr T*>(l1_addr);
    ptr[count] = value;
}

FORCE_INLINE void write_value_to_tile(
    const uint32_t l1_read_addr, const uint32_t count, const uint32_t data_format_size, const uint32_t value) {
    switch (data_format_size) {
        case sizeof(uint8_t): {  // 1
            write_data_from_type<uint8_t>(l1_read_addr, count, value);
            break;
        }
        case sizeof(uint16_t): {  // 2
            write_data_from_type<uint16_t>(l1_read_addr, count, value);
            break;
        }
        case sizeof(uint32_t): {  // 4
            write_data_from_type<uint32_t>(l1_read_addr, count, value);
            break;
        }
        case sizeof(uint64_t): {  // 8
            write_data_from_type<uint64_t>(l1_read_addr, count, value);
            break;
        }
        default: {
            write_data_from_type<uint16_t>(l1_read_addr, count, value);
            break;
        }
    }
}

// RM helpers: read/write at a linear element offset within a stick; tile-helper dispatch reused (no face math).
FORCE_INLINE uint32_t
get_value_from_stick(const uint32_t l1_read_addr, const uint32_t element_offset, const uint32_t data_format_size) {
    return get_value_from_tile(l1_read_addr, element_offset, data_format_size);
}

FORCE_INLINE void write_value_to_stick(
    const uint32_t l1_write_addr,
    const uint32_t element_offset,
    const uint32_t data_format_size,
    const uint32_t value) {
    write_value_to_tile(l1_write_addr, element_offset, data_format_size, value);
}
