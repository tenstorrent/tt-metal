// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

#ifndef ETH_FW_L1_MAP_H
#define ETH_FW_L1_MAP_H

#include <stdint.h>

namespace bh_eth {

// ETH FW L1 memory map: the address and size of each region that the FW shares.

constexpr uint32_t BOOT_PARAMS_ADDR = (0x7C000);
constexpr uint32_t BOOT_PARAMS_DWS = (64);
constexpr uint32_t BOOT_PARAMS_SIZE = (BOOT_PARAMS_DWS * 4); // 256 bytes => 0x7C100

constexpr uint32_t BOOT_PARAMS_SERDES_ADDR = (BOOT_PARAMS_ADDR + BOOT_PARAMS_SIZE); // 0x7C100
constexpr uint32_t BOOT_PARAMS_SERDES_DWS = (64);
constexpr uint32_t BOOT_PARAMS_SERDES_SIZE = (BOOT_PARAMS_SERDES_DWS * 4); // 256 bytes => 0x7C200

constexpr uint32_t ETH_SCHED_ADDR = (BOOT_PARAMS_SERDES_ADDR + BOOT_PARAMS_SERDES_SIZE); // 0x7C200
constexpr uint32_t ETH_SCHED_DWS = (128);
constexpr uint32_t ETH_SCHED_SIZE = (ETH_SCHED_DWS * 4); // 512 bytes => 0x7C400

constexpr uint32_t DEBUG_BUF_ADDR = (ETH_SCHED_ADDR + ETH_SCHED_SIZE); // 0x7C400
constexpr uint32_t DEBUG_BUF_DWS = (512);
constexpr uint32_t DEBUG_BUF_SIZE = (DEBUG_BUF_DWS * 4); // 2048 bytes => 0x7CC00

constexpr uint32_t BOOT_RESULTS_ADDR = (DEBUG_BUF_ADDR + DEBUG_BUF_SIZE); // 0x7CC00
constexpr uint32_t BOOT_RESULTS_DWS = (256);
constexpr uint32_t BOOT_RESULTS_SIZE = (BOOT_RESULTS_DWS * 4); // 1024 bytes => 0x7D000

constexpr uint32_t ETH_MAILBOX_ADDR = (BOOT_RESULTS_ADDR + BOOT_RESULTS_SIZE); // 0x7D000
constexpr uint32_t ETH_MAILBOX_DWS = (16);
constexpr uint32_t ETH_MAILBOX_SIZE = (ETH_MAILBOX_DWS * 4); // 64 bytes => 0x7D040

// Dynamic NOC counter addresses
constexpr uint32_t ETH_NOC_COUNTER_ADDR = (ETH_MAILBOX_ADDR + ETH_MAILBOX_SIZE); // 0x7D040
constexpr uint32_t ETH_NOC_COUNTER_DWS = (80); // Num barrier types * num nocs * num procs * size of each counter
constexpr uint32_t ETH_NOC_COUNTER_SIZE = (ETH_NOC_COUNTER_DWS * 4); // 320 bytes => 0x7D180

// There is a 3K-64 byte gap between the eth mailboxes and the 8K buffer, can be used for other purposes
// 384 DWs (1.5KB) carved out of the tail of this gap for the serdes cfg buffer below
constexpr uint32_t ERISC_PLATFORM_GAP_ADDR = (ETH_NOC_COUNTER_ADDR + ETH_NOC_COUNTER_SIZE); // 0x7D180
// 3K block minus mailbox(16) + noc counter(80) + serdes cfg(384)
constexpr uint32_t ERISC_PLATFORM_GAP_DWS = (768 - 16 - 80 - 384);
constexpr uint32_t ERISC_PLATFORM_GAP_SIZE = (ERISC_PLATFORM_GAP_DWS * 4); // 1152 bytes => 0x7D600

// 1.5KB reserved for the serdes cfg loaded in before LIVE_STATUS_RESERVE_ADDR
constexpr uint32_t SERDES_CFG_BUF_ADDR = (ERISC_PLATFORM_GAP_ADDR + ERISC_PLATFORM_GAP_SIZE); // 0x7D600
constexpr uint32_t SERDES_CFG_BUF_DWS = (384);
constexpr uint32_t SERDES_CFG_BUF_SIZE = (SERDES_CFG_BUF_DWS * 4); // 1536 bytes => 0x7DC00

// Some L1 space reserved for copying eth live status if needed
// eth_live_status_t is 64 DWs, reserve 4x space for each mailbox to be able to copy into its own space
constexpr uint32_t LIVE_STATUS_RESERVE_ADDR = (SERDES_CFG_BUF_ADDR + SERDES_CFG_BUF_SIZE); // 0x7DC00
constexpr uint32_t LIVE_STATUS_RESERVE_DWS = (256);
constexpr uint32_t LIVE_STATUS_RESERVE_SIZE = (LIVE_STATUS_RESERVE_DWS * 4); // 1024 bytes => 0x7E000

constexpr uint32_t TMP_8K_BUF_ADDR = (LIVE_STATUS_RESERVE_ADDR + LIVE_STATUS_RESERVE_SIZE); // 0x7E000
constexpr uint32_t TMP_8K_BUF_DWS = (2048);
constexpr uint32_t TMP_8K_BUF_SIZE = (TMP_8K_BUF_DWS * 4); // 8192 bytes => 0x80000
/************************ This is the end of the 16K ERISC_PLATFORM block, and also the end of the L1 space ************************/

// The port-info service uses queue 2 in raw mode. Its two 64-byte frame areas are in the queue 2 part of the temp
// buffer, where each queue has a 2048-byte raw slot.
constexpr uint32_t ETH_PORT_INFO_QUEUE = 2;
constexpr uint32_t ETH_PORT_INFO_RX_ADDR = (TMP_8K_BUF_ADDR + ETH_PORT_INFO_QUEUE * 2048); // 0x7F000 - RX slot
constexpr uint32_t ETH_PORT_INFO_TX_ADDR = (ETH_PORT_INFO_RX_ADDR + 64);                   // 0x7F040 - TX staging

constexpr uint32_t NUM_SERDES_LANES = 8;

} // namespace bh_eth

#endif
