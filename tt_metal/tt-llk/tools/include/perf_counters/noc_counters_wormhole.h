// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "perf_counters/noc_counters_tt1xx.h"

// Wormhole Tensix NIU data word size. Include through perf_counters/noc_counters_inventory.h.

namespace llk::perf::noc::wormhole
{

// Bytes in one data word of the *_DATA_WORD_* counters: a 32-byte flit (tt-isa-documentation WormholeB0/NoC/Counters.md).
inline constexpr std::uint32_t NIU_DATA_WORD_BYTES = 32;

} // namespace llk::perf::noc::wormhole
