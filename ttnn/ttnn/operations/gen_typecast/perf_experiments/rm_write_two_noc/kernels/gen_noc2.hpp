// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// perf_experiments/rm_write_two_noc: NoC choice per bank run for the two-NoC variants.
// Requires the kernel to be built in DM_DYNAMIC_NOC mode: in DM_DEDICATED_NOC mode BRISC and NCRISC each own
// one NoC's command buffers and hardware issue counters, so a second NoC from the same RISC collides with the
// other RISC (Perf 1 hang). Dynamic mode gives each RISC its own command buffers on both NoCs and software
// (L1) per-RISC per-NoC counters, so noc_async_*(..., noc) + per-NoC barriers are safe.
#pragma once

#include <cstdint>

namespace gen_noc2 {
// Run n of a block goes on NoC (n & 1); the writer adds 1 under G6_NOC2_WR_SWAP (opposite parity to the reader).
FORCE_INLINE uint8_t pick(uint32_t n, uint64_t /*noc0_addr*/) { return static_cast<uint8_t>(n & 1); }
}  // namespace gen_noc2
