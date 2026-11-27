// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_metal {

// How a MetalContext reaches its chips. Decided in MetalContext::initialize() and constant until the next
// initialize(); MetalContext::chip_access() is the one place that holds it.
//   Live  the context resets, loads and launches its chips, as always.
//   None  the context builds its host state for the board that is there and reads or writes no chip.
enum class ChipAccess : uint8_t { Live, None };

}  // namespace tt::tt_metal
