// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "perf_counters/dram_counters_types.h"

// Blackhole DRAM channel tiles: where the host reads their NIU counters. Include through perf_counters/dram_counters_inventory.h.

namespace llk::perf::dram::blackhole
{

inline constexpr Layout layout = {0xFFB20200ull, 0x10000u, 0u, 1u, 0u, 64u, 2u};

} // namespace llk::perf::dram::blackhole
