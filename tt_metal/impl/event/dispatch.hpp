// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/vocabulary/device_types.hpp>

#include <tt_stl/span.hpp>
#include "dispatch/host_cq.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal {

// Used so host knows data in completion queue is just an event ID
struct ReadEventDescriptor {
    uint32_t event_id;
    uint32_t global_offset{0};

    explicit ReadEventDescriptor(uint32_t event) : event_id(event) {}

    void set_global_offset(uint32_t offset) { global_offset = offset; }
    uint32_t get_global_event_id() const { return global_offset + event_id; }
};

namespace event_dispatch {

void issue_record_event_commands(
    distributed::MeshDevice* device,
    ChipId device_id,
    uint32_t event_id,
    HostCq& cq,
    uint32_t num_command_queues,
    ttsl::Span<const SubDeviceId> sub_device_ids,
    ttsl::Span<const uint32_t> expected_num_workers_completed,
    bool notify_host = true,
    bool clear_count = false);

void issue_wait_for_event_commands(HostCq& cq, uint8_t event_cq_id, uint32_t event_id);

void read_events_from_completion_queue(ReadEventDescriptor& event_descriptor, HostCq& cq);

}  // namespace event_dispatch

}  // namespace tt::tt_metal
