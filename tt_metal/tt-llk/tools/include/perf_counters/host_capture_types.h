// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Bits of the flags column that every tt-metal host capture family (rows written per slow-dispatch program) shares.
// A family adds its own bits above these in its own types header.

namespace llk::perf::host_capture
{

inline constexpr std::uint32_t FLAG_OVERLAPPED     = 1u << 0; // another program was in flight on the device
inline constexpr std::uint32_t FLAG_NOT_FINISHED   = 1u << 3; // nobody waited for the program; closed when the device closed
inline constexpr std::uint32_t FLAG_SERVICE_ACTIVE = 1u << 4; // a service workload or an internal program ran on the device in the window

} // namespace llk::perf::host_capture
