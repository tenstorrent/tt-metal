// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ============================================================================
// Core type detection - constexpr bools for use with constexpr if
// ============================================================================
#if defined(MOE_GATE_READER)
inline constexpr bool is_reader = true;
inline constexpr bool is_writer = false;
inline constexpr bool is_trisc = false;
#include "api/debug/kernel_profiler.hpp"
#elif defined(MOE_GATE_WRITER)
inline constexpr bool is_reader = false;
inline constexpr bool is_writer = true;
inline constexpr bool is_trisc = false;
#include "api/debug/kernel_profiler.hpp"
#elif defined(COMPILE_FOR_TRISC)
inline constexpr bool is_reader = false;
inline constexpr bool is_writer = false;
inline constexpr bool is_trisc = true;
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/blank.h"
#endif

// ============================================================================
// Type helper: Select type based on current core
// Usage: using RTArgs = SelectByRISCV<ReaderArgs, WriterArgs, ComputeArgs>;
// Note: the reader and writer roles come from the factory defines MOE_GATE_READER / MOE_GATE_WRITER
// ============================================================================
namespace unified_kernels {

template <typename Reader, typename Writer, typename Compute>
using SelectByRISCV = std::conditional_t<is_reader, Reader, std::conditional_t<is_writer, Writer, Compute>>;

}  // namespace unified_kernels
