// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/experimental/fabric/control_plane.hpp>  // FabricConnectionInfo
#include "tt_metal/llrt/hal/generated/fabric_msgs.hpp"

namespace tt::tt_fabric {

// A worker's connection to a fabric router or mux channel, into its L1 form: an entry of a core's fabric connection
// table (fabric_connection_info_t in hostdev/fabric_msgs.h, through the HAL's view)
inline void write_connection_info(fabric_msgs::fabric_connection_info_t::View view, const FabricConnectionInfo& info) {
    view.edm_buffer_base_addr() = info.edm_buffer_base_addr;
    view.edm_connection_handshake_addr() = info.edm_connection_handshake_addr;
    view.edm_worker_location_info_addr() = info.edm_worker_location_info_addr;
    view.buffer_index_semaphore_id() = info.buffer_index_semaphore_id;
    view.buffer_size_bytes() = info.buffer_size_bytes;
    view.edm_direction() = info.edm_direction;
    view.edm_noc_x() = info.edm_noc_x;
    view.edm_noc_y() = info.edm_noc_y;
    view.num_buffers_per_channel() = info.num_buffers_per_channel;
    view.worker_free_slots_stream_id() = info.worker_free_slots_stream_id;
}

}  // namespace tt::tt_fabric
