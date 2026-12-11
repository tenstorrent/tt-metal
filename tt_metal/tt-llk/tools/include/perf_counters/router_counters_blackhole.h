// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "perf_counters/router_counters_types.h"

// Blackhole: two output ports, 16 virtual channels each, two words per counter (lower, upper). A capture reads the
// lower word; the upper word is not read.
// noc_parameters.h is authoritative for these values; test_registers_match_the_metal_noc_headers guards this copy.

namespace llk::perf::router
{

inline constexpr std::uint32_t ROUTER_REGS_BASE  = 0xFFB20000; // NoC register space base
inline constexpr std::uint32_t ROUTER_NOC_STRIDE = 0x10000;
inline constexpr std::uint32_t ROUTER_NOCS       = 2;
inline constexpr std::uint32_t ROUTER_VC_STRIDE  = 8; // two words per virtual channel, low word first
inline constexpr std::uint32_t COUNTER_BITS      = 32;
inline constexpr CountKind COUNT_KIND            = CountKind::HEAD_FLIT;

// clang-format off
inline constexpr std::array<Bank, 2> router_banks = {
    {
    {RouterPort::OUT_PORT1, 0x500},
    {RouterPort::OUT_PORT2, 0x580}}};
// clang-format on

} // namespace llk::perf::router
