// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TODO(saturn-mock): temporary TT-sim-only kludge (test_tt_fabric saturn_mock mode, see
// tt_fabric_test_saturn_mock.hpp).
//
// Payload producer of a saturn_mock sender core. Walks the core's config table (tt_fabric_saturn_mock_common.hpp) in
// the sender's round-robin order and fills one payload DFB entry per payload packet with the infra's pattern (word i
// = packet seed + i). Header-only packets (inline write, atomic inc) take no entry.
//
// Runtime args: table_l1.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "tt_fabric_saturn_mock_common.hpp"

using namespace tt::tt_fabric::fabric_tests;
using namespace tt::tt_fabric::fabric_tests::saturn_mock;

constexpr uint32_t kMaxConfigs = get_arg(args::max_configs);

namespace {
volatile uint32_t* uncached(uint32_t l1_addr) {
    return reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(l1_addr) + MEM_L1_UNCACHED_BASE);
}
}  // namespace

void kernel_main() {
    const uint32_t table_l1 = get_vararg(0);
    volatile uint32_t* table = uncached(table_l1);
    const uint32_t num_configs = table[kHdrNumConfigs];
    volatile uint32_t* cfgs = table + kHdrWords;

    uint32_t sent[kMaxConfigs];
    uint32_t seed[kMaxConfigs];
    for (uint32_t c = 0; c < num_configs; c++) {
        sent[c] = 0;
        seed[c] = cfgs[c * kCfgWords + kCfgSeed];
    }

    DataflowBuffer payload(dfb::payload);
    bool more = true;
    while (more) {
        more = false;
        for (uint32_t c = 0; c < num_configs; c++) {
            volatile uint32_t* cfg = cfgs + c * kCfgWords;
            if (sent[c] == cfg[kCfgNumPackets]) {
                continue;
            }
            more = true;
            if (op_has_payload(cfg[kCfgOp])) {
                const uint32_t words = (cfg[kCfgPayloadBytes] + 3) / 4;
                payload.reserve_back(1);
                // On Quasar DM the DFB write pointer is already the uncached L1 alias.
                auto* entry = reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(payload.get_write_ptr()));
                for (uint32_t i = 0; i < words; i++) {
                    entry[i] = payload_word(seed[c], i);
                }
                payload.push_back(1);
            }
            seed[c] = prng_next(seed[c]);
            sent[c]++;
        }
    }
}
