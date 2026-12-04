// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// This header provides static asserts. Consumers really do want it even if they don't use any symbol from it.
// IWYU pragma: always_keep

#include "dev_mem_map.h"
#include "hostdev/dev_msgs.h"
#include "hostdev/device_events.h"
#include "noc/noc_parameters.h"
#include "hostdevcommon/fabric_common.h"

// Validate assumptions on mailbox layout on host compile
// Constexpr definitions allow for printing of breaking values at compile time
static_assert(MEM_MAILBOX_BASE + sizeof(mailboxes_t) <= MEM_MAILBOX_END);
static constexpr uint32_t TENSIX_LAUNCH_CHECK =
    (MEM_MAILBOX_BASE + offsetof(mailboxes_t, launch)) % TT_ARCH_MAX_NOC_WRITE_ALIGNMENT;
static constexpr uint32_t TENSIX_PROFILER_CHECK =
    (MEM_MAILBOX_BASE + offsetof(mailboxes_t, profiler)) % TT_ARCH_MAX_NOC_WRITE_ALIGNMENT;
static_assert(TENSIX_LAUNCH_CHECK == 0);
static_assert(TENSIX_PROFILER_CHECK == 0);
static_assert(sizeof(launch_msg_t) % TT_ARCH_MAX_NOC_WRITE_ALIGNMENT == 0);
static_assert((MEM_MAILBOX_BASE + offsetof(mailboxes_t, go_message_index)) % TT_ARCH_MAX_NOC_WRITE_ALIGNMENT == 0);
static_assert(offsetof(subordinate_map_t, dm1) == 0);
static_assert(sizeof(l1_ecc_halt_slot_t) <= MEM_L1_ECC_HALT_SIZE);
static_assert(arc_pmm_record_addr_fits(MEM_L1_ECC_HALT_BASE));
// The BRISC handler's coordinates, from NOC_NODE_ID, must fit the message's x and y fields.
static_assert(NOC_NODE_ID_MASK == arc_pmm_message_coord_mask);
// The tile event record header ARC reads: magic, type, cause, then data.
static_assert(offsetof(l1_ecc_halt_msg_t, magic) == 0);
static_assert(offsetof(l1_ecc_halt_msg_t, type) == 4);
static_assert(offsetof(l1_ecc_halt_msg_t, reason) == 8);
static_assert(offsetof(l1_ecc_halt_msg_t, ecc_ctrl) == 12);
// A NoC write's source must have its destination's offset within 16 B.
static_assert((MEM_L1_ECC_HALT_BASE + offsetof(l1_ecc_halt_slot_t, pmm_message)) % 16 == arc_pmm_message_addr % 16);

static_assert(sizeof(tt::tt_fabric::routing_l1_info_t) == MEM_ROUTING_TABLE_SIZE, "Struct size mismatch!");
static_assert(
    sizeof(tt::tt_fabric::tensix_fabric_connections_l1_info_t) == MEM_TENSIX_FABRIC_CONNECTIONS_SIZE,
    "Struct size mismatch!");
static_assert(
    offsetof(tt::tt_fabric::tensix_fabric_connections_l1_info_t, read_write) ==
        MEM_TENSIX_FABRIC_OFFSET_OF_ALIGNED_INFO,
    "Read-write connections offset must be 432 bytes!");
static_assert(
    sizeof(tt::tt_fabric::tensix_fabric_connections_l1_info_t) % 16 == 0, "Struct size must be 16-byte aligned!");
static_assert(MEM_TENSIX_ROUTING_TABLE_BASE % 16 == 0, "Tensix routing table base must be 16-byte aligned");
static_assert(MEM_ROUTING_TABLE_SIZE % 16 == 0, "Tensix routing table size must be 16-byte aligned");
static_assert(MEM_TENSIX_FABRIC_CONNECTIONS_BASE % 16 == 0, "Tensix fabric connections base must be 16-byte aligned");
static_assert(MEM_TENSIX_FABRIC_CONNECTIONS_SIZE % 16 == 0, "Tensix fabric connections size must be 16-byte aligned");
static_assert(
    MEM_TENSIX_FABRIC_CONNECTIONS_BASE - MEM_TENSIX_ROUTING_TABLE_BASE == sizeof(tt::tt_fabric::routing_l1_info_t));
