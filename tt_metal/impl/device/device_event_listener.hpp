// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <thread>
#include <vector>

#include <tt-umd/types/cluster_descriptor_types.hpp>

namespace tt::umd {
class Cluster;
class ClusterDeviceEventListener;
struct DeviceEvent;
}  // namespace tt::umd

namespace tt::tt_metal::internal {

// Reacts to the device events of one type. on_event runs on the listener thread, so it must be quick and thread-safe.
// An error the open cannot recover from goes to MetalContext::report_device_error.
struct DeviceEventHandler {
    uint16_t type;
    std::function<void(ChipId, const umd::DeviceEvent&)> on_event;
};

// Reads the chips' device events on a background thread and passes each to the handler for its type. Lost events, whose
// types are unknown, are only logged. Chips without a PCIe device, or whose KMD does not publish events, are left out.
// No thread starts when there are no handlers or no chip can be read.
class DeviceEventListener {
public:
    DeviceEventListener(
        umd::Cluster& cluster, const std::set<ChipId>& device_ids, std::vector<DeviceEventHandler> handlers);
    ~DeviceEventListener();

    DeviceEventListener(const DeviceEventListener&) = delete;
    DeviceEventListener& operator=(const DeviceEventListener&) = delete;
    DeviceEventListener(DeviceEventListener&&) = delete;
    DeviceEventListener& operator=(DeviceEventListener&&) = delete;

private:
    void run();

    std::vector<DeviceEventHandler> handlers_;
    std::unique_ptr<umd::ClusterDeviceEventListener> listener_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

}  // namespace tt::tt_metal::internal
