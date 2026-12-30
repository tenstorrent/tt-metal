// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_metal {

/// Physical memory that data is stored in.
enum class MemoryType : uint8_t {
    Sram = 0,
    Dram = 1,
};

}  // namespace tt::tt_metal
