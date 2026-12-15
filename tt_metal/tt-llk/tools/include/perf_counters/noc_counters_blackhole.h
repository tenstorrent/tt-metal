// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "perf_counters/noc_counters_tt1xx.h"

// Blackhole Tensix NIU data word size. Include through perf_counters/noc_counters_inventory.h.

namespace llk::perf::noc::blackhole
{

// Bytes in one data word of the *_DATA_WORD_* counters: a 64-byte flit (tt-isa-documentation BlackholeA0/NoC/Counters.md).
inline constexpr std::uint32_t NIU_DATA_WORD_BYTES = 64;

} // namespace llk::perf::noc::blackhole
