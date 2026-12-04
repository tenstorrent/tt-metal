// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "device/device_event_listener.hpp"

namespace tt::tt_metal {
class MetalContext;
}  // namespace tt::tt_metal

namespace tt::tt_metal::internal {

// The handler of every device event type tt-metal handles, for the listener ctx opens. A new type adds its handler
// here.
std::vector<DeviceEventHandler> device_event_handlers(MetalContext& ctx);

}  // namespace tt::tt_metal::internal
