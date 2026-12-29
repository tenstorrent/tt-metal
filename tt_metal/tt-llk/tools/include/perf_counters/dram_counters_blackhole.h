// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "perf_counters/dram_counters_types.h"
#include "perf_counters/noc_counters_blackhole.h"

// Blackhole DRAM channel tiles: where the host reads their NIU counters. Include through perf_counters/dram_counters_inventory.h.

namespace llk::perf::dram::blackhole
{

inline constexpr Layout layout = {0xFFB20200ull, 0x10000u, 0u, 1u, 0u, 64u, 2u};

// A tile reads its registers the way a worker reads its own, so the NoC family constants must agree.
static_assert(
    layout.niu_base == noc::NIU_STATUS_BASE && layout.noc_instance_stride == noc::NIU_NOC_STRIDE &&
    layout.word_bytes == noc::blackhole::NIU_DATA_WORD_BYTES && layout.num_nocs == noc::NIU_NOCS);

} // namespace llk::perf::dram::blackhole
