// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rm_dram_multi_endpoint experiment: send a DRAM bank-run transfer through another NoC endpoint of the SAME bank.
//
// Blackhole: each GDDR channel has 3 NoC nodes (translated x = 17 + c / 4, y = 12 + 3 * (c % 4) + port). The
// firmware bank table names one preferred node per NoC: dram_bank_to_noc_xy[noc][bank] (soc descriptor
// worker_endpoint). Measured with probe/ (test_port_probe.py), translated coordinates, single core:
//   - NoC1 (writer, BRISC): the NoC1-preferred node AND the NoC0-preferred node reach the bank's memory; the
//     third node aliases some OTHER memory (writes lost, reads return foreign data).
//   - NoC0 (reader, NCRISC): only the NoC0-preferred node is correct; both other nodes alias other memory.
// So the only usable alternate endpoint is: NoC1 traffic through the bank's NoC0-preferred node. Local address
// is unchanged (all nodes of a channel have address_offset 0).
//
// Modes (EP_MODE) — "alt" = dram_bank_to_noc_xy[0][bank] instead of the accessor's dram_bank_to_noc_xy[noc][bank]:
//   0  off (accessor's node).
//   1  static: channel c of this core uses alt when bit c of `tbl` is set (tbl chosen per core by the host).
//   2  toggle: alternate accessor / alt node on every transfer (seeded per core).
//   3  raw-port (UNSAFE, probe only): port = (tbl >> 2c) & 3 of the channel's 3 translated nodes.

#pragma once

#include <cstdint>

#include "internal/firmware_common.h"

namespace gen_ep {

constexpr uint32_t kYShift = NOC_ADDR_LOCAL_BITS + NOC_ADDR_NODE_ID_BITS;
constexpr uint64_t kYMask = static_cast<uint64_t>(NOC_NODE_ID_MASK) << kYShift;
constexpr uint64_t kLocalMask = (static_cast<uint64_t>(1) << NOC_ADDR_LOCAL_BITS) - 1;
constexpr uint32_t kDramX0 = 17;
constexpr uint32_t kDramY0 = 12;

// Channel key of a translated DRAM node, or 8 when the address is not one.
FORCE_INLINE uint32_t channel_key(uint32_t x, uint32_t y) {
    const uint32_t dy = y - kDramY0;
    if (x < kDramX0 || x > kDramX0 + 1 || dy >= 12) {
        return 8;
    }
    const uint32_t q = dy >= 9 ? 3 : (dy >= 6 ? 2 : (dy >= 3 ? 1 : 0));
    return (x - kDramX0) * 4 + q;
}

template <uint32_t mode>
struct Selector {
    uint32_t tbl = 0;
    uint32_t ctr = 0;
    uint64_t alt_hi[9] = {};  // per channel key: NoC0-preferred node, pre-shifted to the address' xy bits

    template <uint32_t num_banks>
    FORCE_INLINE void init_alt() {
        for (uint32_t b = 0; b < num_banks; ++b) {
            const uint32_t own = dram_bank_to_noc_xy[noc_index][b] >> NOC_COORD_REG_OFFSET;
            const uint32_t n0 = dram_bank_to_noc_xy[0][b] >> NOC_COORD_REG_OFFSET;
            const uint32_t c = channel_key(own & NOC_NODE_ID_MASK, (own >> NOC_ADDR_NODE_ID_BITS) & NOC_NODE_ID_MASK);
            alt_hi[c] = static_cast<uint64_t>(n0) << NOC_ADDR_LOCAL_BITS;
        }
    }

    FORCE_INLINE uint64_t apply(uint64_t a) {
        if constexpr (mode == 0) {
            return a;
        } else {
            const uint32_t x = static_cast<uint32_t>(a >> NOC_ADDR_LOCAL_BITS) & NOC_NODE_ID_MASK;
            const uint32_t y = static_cast<uint32_t>(a >> kYShift) & NOC_NODE_ID_MASK;
            const uint32_t c = channel_key(x, y);
            if (c == 8) {
                return a;
            }
            if constexpr (mode == 3) {
                const uint32_t port = (tbl >> (2 * c)) & 3;
                return (a & ~kYMask) | (static_cast<uint64_t>(kDramY0 + 3 * (c & 3) + port) << kYShift);
            } else {
                bool use_alt;
                if constexpr (mode == 1) {
                    use_alt = (tbl >> c) & 1;
                } else {
                    use_alt = ctr;
                    ctr ^= 1;
                }
                return use_alt ? ((a & kLocalMask) | alt_hi[c]) : a;
            }
        }
    }
};

}  // namespace gen_ep
