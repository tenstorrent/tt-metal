// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

/**
 * @brief Offsets into a memory region, each in its own unit: ElementOffset counts elements and ByteOffset counts bytes.
 *
 * Pass one to check_memory_access() of a LocalTensorAccessor or a Scratchpad to give the unit of the range:
 * @code
 *   LocalTensorAccessor<uint32_t> t(tensor::t);
 *   AccessValidity second_element = check_memory_access(t, ElementOffset{1});
 * @endcode
 * The constructors are explicit, so a call site must spell out the unit, as in ElementOffset{n}:
 * check_memory_access(t, 1) does not compile. ElementOffset{} is offset 0, and so is ByteOffset{}.
 *
 * ElementOffset is an offset in elements of the region's element type T.
 */
struct ElementOffset {
    explicit ElementOffset() = default;
    constexpr explicit ElementOffset(std::uint32_t count) : num_elements(count) {}

    std::uint32_t num_elements;
};

// An offset in bytes.
struct ByteOffset {
    explicit ByteOffset() = default;
    constexpr explicit ByteOffset(std::uint32_t count) : num_bytes(count) {}

    std::uint32_t num_bytes;
};

static_assert(
    std::is_trivial_v<ElementOffset> && std::is_standard_layout_v<ElementOffset>,
    "ElementOffset is plain old data (POD)");
static_assert(
    std::is_trivial_v<ByteOffset> && std::is_standard_layout_v<ByteOffset>, "ByteOffset is plain old data (POD)");
