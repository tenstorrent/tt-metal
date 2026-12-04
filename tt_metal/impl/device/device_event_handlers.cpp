// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "device/device_event_handlers.hpp"

#include <utility>

#include "debug/l1_ecc_halt.hpp"

namespace tt::tt_metal::internal {

std::vector<DeviceEventHandler> device_event_handlers(MetalContext& ctx) {
    std::vector<DeviceEventHandler> handlers;
    if (auto handler = l1_ecc_halt_event_handler(ctx)) {
        handlers.push_back(std::move(*handler));
    }
    return handlers;
}

}  // namespace tt::tt_metal::internal
