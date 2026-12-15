// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifndef FABRIC_ALL_TO_ALL
#error "a2a/api.h requires FABRIC_ALL_TO_ALL to be defined"
#endif

#include <cstdint>
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"

namespace tt::tt_fabric::a2a::experimental {

// clang-format off
/**
 * Issues a unicast write from local L1 memory to a destination NOC address via the all-to-all crossbar.
 * No EDM router or packet header is involved; the write goes directly through the ATT flat-address table.
 *
 * Return value: None
 *
 * | Argument                   | Description                             | Type                                       | Required |
 * |----------------------------|-----------------------------------------|--------------------------------------------|----------|
 * | dst_dev_id                 | Destination device id                   | uint8_t                                    | True     |
 * | dst_mesh_id                | Destination mesh id                     | uint16_t                                   | True     |
 * | src_addr                   | Source L1 address                       | uint32_t                                   | True     |
 * | size                       | Payload size in bytes                   | uint32_t                                   | True     |
 * | noc_unicast_command_header | Destination NOC command header          | tt::tt_fabric::NocUnicastCommandHeader     | True     |
 */
// clang-format on
FORCE_INLINE void fabric_unicast_noc_unicast_write(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header);

// clang-format off
/**
 * Issues a unicast scatter write from local L1 to destination chunks (up to four chunks) via the all-to-all crossbar.
 *
 * Return value: None
 *
 * | Argument                           | Description                             | Type                                           | Required |
 * |------------------------------------|-----------------------------------------|------------------------------------------------|----------|
 * | dst_dev_id                         | Destination device id                   | uint8_t                                        | True     |
 * | dst_mesh_id                        | Destination mesh id                     | uint16_t                                       | True     |
 * | src_addr                           | Source L1 address                       | uint32_t                                       | True     |
 * | size                               | Total payload size in bytes             | uint32_t                                       | True     |
 * | noc_unicast_scatter_command_header | Scatter write command header            | tt::tt_fabric::NocUnicastScatterCommandHeader  | True     |
 */
// clang-format on
FORCE_INLINE void fabric_unicast_noc_scatter_write(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header);

// clang-format off
/**
 * Multicast unicast write: issues a unicast write to each device in the destination list via the
 * all-to-all crossbar. Called by the mesh layer after resolving a MeshMcastRange to device IDs.
 *
 * Return value: None
 *
 * | Argument                   | Description                                        | Type                                       | Required |
 * |----------------------------|----------------------------------------------------|--------------------------------------------|----------|
 * | dst_dev_ids                | Array of destination device ids (from mesh layer)  | const uint8_t*                             | True     |
 * | num_devs                   | Number of destination devices                      | uint8_t                                    | True     |
 * | dst_mesh_id                | Destination mesh id                                | uint16_t                                   | True     |
 * | src_addr                   | Source L1 address                                  | uint32_t                                   | True     |
 * | size                       | Payload size in bytes                              | uint32_t                                   | True     |
 * | noc_unicast_command_header | Destination NOC command header                     | tt::tt_fabric::NocUnicastCommandHeader     | True     |
 */
// clang-format on
FORCE_INLINE void fabric_multicast_noc_unicast_write(
    const uint8_t* dst_dev_ids,
    uint8_t num_devs,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header);

// clang-format off
/**
 * Multicast scatter write: issues a scatter write to each device in the destination list via the
 * all-to-all crossbar. Called by the mesh layer after resolving a MeshMcastRange to device IDs.
 *
 * Return value: None
 *
 * | Argument                           | Description                                        | Type                                           | Required |
 * |------------------------------------|----------------------------------------------------|------------------------------------------------|----------|
 * | dst_dev_ids                        | Array of destination device ids (from mesh layer)  | const uint8_t*                                 | True     |
 * | num_devs                           | Number of destination devices                      | uint8_t                                        | True     |
 * | dst_mesh_id                        | Destination mesh id                                | uint16_t                                       | True     |
 * | src_addr                           | Source L1 address                                  | uint32_t                                       | True     |
 * | size                               | Total payload size in bytes                        | uint32_t                                       | True     |
 * | noc_unicast_scatter_command_header | Scatter write command header                       | tt::tt_fabric::NocUnicastScatterCommandHeader  | True     |
 */
// clang-format on
FORCE_INLINE void fabric_multicast_noc_scatter_write(
    const uint8_t* dst_dev_ids,
    uint8_t num_devs,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header);

// clang-format off
/**
 * Adds a value to a 32-bit word at a destination NOC address via the all-to-all crossbar. On another device the
 * write goes to the word's posted-atomic window, which turns it into an increment; on the sender's own device the
 * NoC increments the word itself. With the header's flush flag set, this core's earlier writes land first.
 *
 * Return value: None
 *
 * | Argument                              | Description                             | Type                                            | Required |
 * |---------------------------------------|-----------------------------------------|-------------------------------------------------|----------|
 * | dst_dev_id                            | Destination device id                   | uint8_t                                         | True     |
 * | dst_mesh_id                           | Destination mesh id                     | uint16_t                                        | True     |
 * | noc_unicast_atomic_inc_command_header | Atomic increment command header         | tt::tt_fabric::NocUnicastAtomicIncCommandHeader | True     |
 */
// clang-format on
FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header);

// clang-format off
/**
 * Writes a payload to a destination NOC address, waits for the write to land, then increments a semaphore word on
 * the same device, via the all-to-all crossbar.
 *
 * Return value: None
 *
 * | Argument                                   | Description                             | Type                                                 | Required |
 * |--------------------------------------------|-----------------------------------------|------------------------------------------------------|----------|
 * | dst_dev_id                                 | Destination device id                   | uint8_t                                              | True     |
 * | dst_mesh_id                                | Destination mesh id                     | uint16_t                                             | True     |
 * | src_addr                                   | Source L1 address                       | uint32_t                                             | True     |
 * | size                                       | Payload size in bytes                   | uint32_t                                             | True     |
 * | noc_fused_unicast_atomic_inc_command_header | Write and semaphore command header     | tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader | True     |
 */
// clang-format on
FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header);

// clang-format off
/**
 * Writes a payload in two chunks to two destination NOC addresses, waits for the writes to land, then increments a
 * semaphore word on the same device, via the all-to-all crossbar. The second chunk takes the rest of size.
 *
 * Return value: None
 *
 * | Argument                                            | Description                        | Type                                                        | Required |
 * |-----------------------------------------------------|------------------------------------|-------------------------------------------------------------|----------|
 * | dst_dev_id                                          | Destination device id              | uint8_t                                                     | True     |
 * | dst_mesh_id                                         | Destination mesh id                | uint16_t                                                    | True     |
 * | src_addr                                            | Source L1 address                  | uint32_t                                                    | True     |
 * | size                                                | Total payload size in bytes        | uint32_t                                                    | True     |
 * | noc_unicast_scatter_atomic_inc_fused_command_header | Chunks and semaphore command header | tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader | True     |
 */
// clang-format on
FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header);

// clang-format off
/**
 * Atomic increment to the same NOC address on each of a list of devices (software fan-out over the crossbar).
 *
 * | Argument                              | Description                             | Type                                            | Required |
 * |---------------------------------------|-----------------------------------------|-------------------------------------------------|----------|
 * | dst_dev_ids                           | Destination device ids                  | const uint8_t*                                  | True     |
 * | num_devs                              | Number of destination devices           | uint8_t                                         | True     |
 * | dst_mesh_id                           | Destination mesh id                     | uint16_t                                        | True     |
 * | noc_unicast_atomic_inc_command_header | Atomic increment command header         | tt::tt_fabric::NocUnicastAtomicIncCommandHeader | True     |
 */
// clang-format on
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    const uint8_t* dst_dev_ids,
    uint8_t num_devs,
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header);

// clang-format off
/**
 * Fused unicast write + atomic increment to each of a list of devices (software fan-out over the crossbar).
 *
 * | Argument                                    | Description                         | Type                                                 | Required |
 * |---------------------------------------------|-------------------------------------|------------------------------------------------------|----------|
 * | dst_dev_ids                                 | Destination device ids              | const uint8_t*                                       | True     |
 * | num_devs                                    | Number of destination devices       | uint8_t                                              | True     |
 * | dst_mesh_id                                 | Destination mesh id                 | uint16_t                                             | True     |
 * | src_addr                                    | Source L1 address                   | uint32_t                                             | True     |
 * | size                                        | Payload size in bytes               | uint32_t                                             | True     |
 * | noc_fused_unicast_atomic_inc_command_header | Write and semaphore command header  | tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader | True     |
 */
// clang-format on
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    const uint8_t* dst_dev_ids,
    uint8_t num_devs,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header);

// clang-format off
/**
 * Fused scatter write + atomic increment to each of a list of devices (software fan-out over the crossbar).
 *
 * | Argument                                            | Description                         | Type                                                        | Required |
 * |-----------------------------------------------------|-------------------------------------|-------------------------------------------------------------|----------|
 * | dst_dev_ids                                         | Destination device ids              | const uint8_t*                                              | True     |
 * | num_devs                                            | Number of destination devices       | uint8_t                                                     | True     |
 * | dst_mesh_id                                         | Destination mesh id                 | uint16_t                                                    | True     |
 * | src_addr                                            | Source L1 address                   | uint32_t                                                    | True     |
 * | size                                                | Total payload size in bytes         | uint32_t                                                    | True     |
 * | noc_unicast_scatter_atomic_inc_fused_command_header | Chunks and semaphore command header | tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader | True     |
 */
// clang-format on
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    const uint8_t* dst_dev_ids,
    uint8_t num_devs,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header);

}  // namespace tt::tt_fabric::a2a::experimental

// API IMPL files for new architectures will be included here as they are added
#if defined(ARCH_QUASAR) && defined(IP_VARIANT_HORIZON)
#include "tt_metal/fabric/hw/inc/a2a/tt-2xx/quasar_horizon/api_impl.h"
#else
#error "a2a (all-to-all) API is only supported on Horizon (ARCH_QUASAR + IP_VARIANT_HORIZON)"
#endif
