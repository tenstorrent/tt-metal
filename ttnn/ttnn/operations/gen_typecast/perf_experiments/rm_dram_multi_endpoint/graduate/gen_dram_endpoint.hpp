// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// DRAM write endpoint split (Perf, rm_dram_multi_endpoint). Raw NoC address rewrite, no helper: TensorAccessor
// always sends a bank's traffic through the ONE node the firmware bank table names for the issuing NoC
// (dram_bank_to_noc_xy[noc][bank]); no dataflow helper offers another node.
//
// Blackhole GDDR channels have 3 NoC nodes (translated x = 17 + c / 4, y = 12 + 3 * (c % 4) + port, local address
// identical on every node). Measured (perf_experiments/rm_dram_multi_endpoint/probe): NoC1 traffic reaches the
// bank through its NoC1-preferred node AND its NoC0-preferred node (dram_bank_to_noc_xy[0][bank]); the third node
// aliases other memory; NoC0 traffic has no correct alternate. The writer (NoC1) alternates the two correct nodes
// on every DRAM transfer, so each bank's writes enter through two NoC endpoints instead of one (F322 -13%,
// F317 -8%, Q2218 TILE flat). Addresses that are not translated DRAM nodes (L1 banks, non-virtualized DRAM)
// pass through untouched.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"

namespace gen_ep_grad {

constexpr uint32_t kDramX0 = 17;
constexpr uint32_t kDramY0 = 12;
constexpr uint64_t kLocalMask = (static_cast<uint64_t>(1) << NOC_ADDR_LOCAL_BITS) - 1;

// Channel key (0..7) of a translated DRAM node, 8 when (x, y) is not one.
FORCE_INLINE uint32_t channel_key(uint32_t x, uint32_t y) {
    const uint32_t dy = y - kDramY0;
    if (x < kDramX0 || x > kDramX0 + 1 || dy >= 12) {
        return 8;
    }
    const uint32_t q = dy >= 9 ? 3 : (dy >= 6 ? 2 : (dy >= 3 ? 1 : 0));
    return (x - kDramX0) * 4 + q;
}

// Alternates a NoC1 DRAM address between the bank's NoC1-preferred node (as given) and its NoC0-preferred node.
struct WriteEndpointSplit {
    uint64_t alt_hi[9] = {};  // per channel key: NoC0-preferred node in the address' xy bits (key 8: unused)
    uint32_t use_alt = 0;

    FORCE_INLINE void init() {
        use_alt = (get_absolute_logical_y() + get_absolute_logical_x()) & 1;  // neighbours start on different nodes
        if (noc_index != 1) {
            return;  // NoC0 traffic: no correct alternate node (alt_hi stays 0 -> apply() is a no-op)
        }
        for (uint32_t b = 0; b < NUM_DRAM_BANKS; ++b) {
            const uint32_t own = dram_bank_to_noc_xy[noc_index][b] >> NOC_COORD_REG_OFFSET;
            const uint32_t n0 = dram_bank_to_noc_xy[0][b] >> NOC_COORD_REG_OFFSET;
            const uint32_t c = channel_key(own & NOC_NODE_ID_MASK, (own >> NOC_ADDR_NODE_ID_BITS) & NOC_NODE_ID_MASK);
            if (c < 8) {
                alt_hi[c] = static_cast<uint64_t>(n0) << NOC_ADDR_LOCAL_BITS;
            }
        }
    }

    FORCE_INLINE uint64_t apply(uint64_t a) {
        const uint32_t x = static_cast<uint32_t>(a >> NOC_ADDR_LOCAL_BITS) & NOC_NODE_ID_MASK;
        const uint32_t y = static_cast<uint32_t>(a >> (NOC_ADDR_LOCAL_BITS + NOC_ADDR_NODE_ID_BITS)) & NOC_NODE_ID_MASK;
        const uint32_t c = channel_key(x, y);
        if (c == 8 || alt_hi[c] == 0) {
            return a;
        }
        const uint32_t alt = use_alt;
        use_alt ^= 1;
        return alt ? ((a & kLocalMask) | alt_hi[c]) : a;
    }
};

}  // namespace gen_ep_grad
