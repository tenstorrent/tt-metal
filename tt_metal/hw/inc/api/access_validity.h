// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

/**
 * @brief The result of check_memory_access: whether a range of memory is valid to access through a LocalTensorAccessor,
 * a Scratchpad or an LLK operand.
 */
enum class AccessValidity : std::uint8_t {
    // Every unit of the range is in memory that the object considers valid. An empty range is valid.
    Valid,
    // At least one unit of the range is not.
    Invalid,
    // There is no check information: a LocalTensorAccessor or an LLK operand outside LLK debug mode, an object made
    // with BoundsCheckPolicy::Off (or an LLK operand whose source was), a LocalTensorAccessor that does not know which
    // of its pages hold tensor data (for example, one made from a raw L1 address) or an LLK operand on one, or an LLK
    // operand made from a raw L1 address.
    Unknown,
};
