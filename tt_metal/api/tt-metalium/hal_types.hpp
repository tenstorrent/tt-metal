// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_metal {

using DeviceAddr = std::uint64_t;

enum class HalProcessorClassType : uint8_t { DM = 0, COMPUTE = 1 };

enum class HalProgrammableCoreType { TENSIX = 0, ACTIVE_ETH = 1, IDLE_ETH = 2, DRAM = 3, DISPATCH = 4, COUNT = 5 };

static constexpr uint32_t NumHalProgrammableCoreTypes = static_cast<uint32_t>(HalProgrammableCoreType::COUNT);

// TODO: Move to llrt/hal.hpp after device function cleanup
enum class HalL1MemAddrType : uint8_t {
    BASE,
    BARRIER,
    MAILBOX,
    LAUNCH,
    WATCHER,
    DPRINT_BUFFERS,
    PROFILER,
    KERNEL_CONFIG,  // End is start of unreserved memory
    UNRESERVED,     // For ethernet and DRAM cores
    DEFAULT_UNRESERVED,
    CORE_INFO,
    GO_MSG,
    LAUNCH_MSG_BUFFER_RD_PTR,
    GO_MSG_INDEX,
    LOCAL,
    BANK_TO_NOC_SCRATCH,
    LOGICAL_TO_VIRTUAL_SCRATCH,
    APP_SYNC_INFO,
    APP_ROUTING_INFO,
    RETRAIN_COUNT,
    RETRAIN_FORCE,
    CRC_ERR,          // Link status - CRC error count
    CORR_CW,          // Link status - Corrected Codewords count
    UNCORR_CW,        // Link status - Uncorrected Codewords count
    TXQ0_RESEND_CNT,  // Link status - TX queue 0 packet resend count (Blackhole only)
    TXQ1_RESEND_CNT,  // Link status - TX queue 1 packet resend count (Blackhole only)
    TXQ2_RESEND_CNT,  // Link status - TX queue 2 packet resend count (Blackhole only)
    RXQ0_PKT_DROP,    // Link status - RX queue 0 packet drop count (Blackhole only)
    RXQ1_PKT_DROP,    // Link status - RX queue 1 packet drop count (Blackhole only)
    RXQ2_PKT_DROP,    // Link status - RX queue 2 packet drop count (Blackhole only)
    LINK_UP,          // Link status - Link up status
    FABRIC_TELEMETRY,
    ROUTING_TABLE,
    ROUTER_STATE,
    ROUTER_COMMAND,
    ETH_FW_MAILBOX,
    TENSIX_FABRIC_CONNECTIONS,
    FABRIC_CONNECTION_LOCK,
    T6_NEO_WORKER_TXN_COUNTERS,  // Quasar Tensix Neo per-RISC worker transaction counter banks
    T6_NEO_WORKER_CONNECTIONS,   // Quasar Tensix Neo per-RISC worker -> fabric connection records
    COUNT                        // Keep this last so it always indicates number of enum options
};

enum class HalMemType : uint8_t { L1 = 0, DRAM = 1, HOST = 2, COUNT = 3 };

}  // namespace tt::tt_metal
