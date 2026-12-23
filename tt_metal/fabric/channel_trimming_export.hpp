// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "context/metal_env_impl.hpp"
#include "tt_metal/fabric/channel_trimming_import.hpp"

namespace tt::tt_fabric {

class ControlPlane;
class FabricContext;

// Entry point: checks all guards internally (runtime option, Mock device, buffer enabled).
// Safe to call unconditionally — returns immediately if capture is not active.
void export_channel_trimming_capture(tt::tt_metal::MetalEnvImpl& env);

// A router's place, senders and their ids, as its capture is exported: from the fabric graph where the router sized its
// own channels, else as the stock builder lays it out.
CapturedRouter captured_router_of(
    const FabricContext& fabric_context,
    const ControlPlane& control_plane,
    const FabricNodeId& node,
    chan_id_t eth_chan,
    eth_chan_directions facing);

// A router's capture in the file's ids: a router that sizes its own channels recorded it in its own numbers.
ChannelTrimmingOverrides in_stock_ids(const ChannelTrimmingOverrides& own, const CapturedRouter& router);

}  // namespace tt::tt_fabric
