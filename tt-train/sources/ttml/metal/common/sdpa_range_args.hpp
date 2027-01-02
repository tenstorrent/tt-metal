// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Runtime argument layouts of the SDPA kernels' tile range mode (KV_RANGES), shared by the program factories and the
// kernels. Plain C++17, no kernel or host includes.
namespace sdpa_range_args {

// A row's two half-open tile ranges: [start0, end0, start1, end1).
constexpr uint32_t kValuesPerRow = 4U;

// Forward: the reader's and the compute kernel's range arguments start with the core's item count, then hold each
// item's K/V step ranges (reader) or step count (compute) in work-list order.

// dQ: each query tile row's key tile ranges after the reader's fixed arguments, its key tile count after the compute
// kernel's.
constexpr uint32_t kQReaderFixedArgs = 10U;
constexpr uint32_t kQComputeFixedArgs = 1U;

// dK/dV: work units after each kernel's fixed arguments, one of which holds the unit count.
//   reader:  first key row, key rows, first query head, end query head, query tile ranges
//   compute: first query head, end query head, query tiles, key rows
//   writer:  first key row, key rows, first query head, end query head
constexpr uint32_t kKVReaderUnitCountIdx = 7U;
constexpr uint32_t kKVReaderFixedArgs = 9U;
constexpr uint32_t kKVReaderUnitArgs = 4U + kValuesPerRow;
constexpr uint32_t kKVComputeUnitCountIdx = 0U;
constexpr uint32_t kKVComputeFixedArgs = 1U;
constexpr uint32_t kKVComputeUnitArgs = 4U;
constexpr uint32_t kKVWriterUnitCountIdx = 2U;
constexpr uint32_t kKVWriterFixedArgs = 4U;
constexpr uint32_t kKVWriterUnitArgs = 4U;

}  // namespace sdpa_range_args
