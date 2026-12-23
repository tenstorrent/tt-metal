// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

/**
 * @brief The bounds check of a LocalTensorAccessor or a Scratchpad.
 *
 * Pass it to the constructor. It applies to every access through the object: element access, scoped_lock(), NoC
 * transfers, and the LLK operands that operand() makes.
 * @code
 *   LocalTensorAccessor<uint32_t> in(tensor::in);                            // BoundsCheckPolicy::Default
 *   LocalTensorAccessor<uint32_t> out(tensor::out, BoundsCheckPolicy::Off);  // no bounds check
 *   Scratchpad<uint32_t> pad(scratch::pad, BoundsCheckPolicy::Off);
 * @endcode
 */
enum class BoundsCheckPolicy : std::uint8_t {
    // The object's checks. A Scratchpad checks each access against its size. In LLK debug mode, a LocalTensorAccessor
    // checks that each access touches only pages that hold tensor data, when it knows which pages do (an L1 tensor
    // bound through a Metal 2.0 token). A value outside BoundsCheckPolicy is Default.
    Default,
    // No bounds check.
    Off,
};
