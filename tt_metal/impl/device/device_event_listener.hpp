// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string_view>
#include <thread>
#include <vector>

#include <tt-umd/types/cluster_descriptor_types.hpp>

namespace tt::umd {
class Cluster;
class ClusterDeviceEventListener;
struct DeviceEvent;
}  // namespace tt::umd

namespace tt::tt_metal::internal {

// Reacts to the device events of one type; a type has at most one handler. on_event runs on the listener thread, so it
// must be quick and thread-safe. An error the open cannot recover from goes to MetalContext::report_device_error.
// Events can be lost when a chip's ARC ring or its KMD queue fills before it is read, so the host must also be able
// to find what an event reports without it, as waits find a halted core's record.
struct DeviceEventHandler {
    uint16_t type;          // From hostdev/device_events.h; firmware, ARC, KMD and UMD pass it on unchanged.
    std::string_view name;  // For logs.
    std::function<void(ChipId, const umd::DeviceEvent&)> on_event;
};

// One per MetalContext: reads the device events of every chip the context opens, across its meshes, on a background
// thread, and passes each to the handler for its type, which serves every chip. Lost events, whose types are unknown,
// are only logged. Chips without a PCIe device, or whose KMD does not publish events, are left out. No thread starts
// when there are no handlers or no chip can be read.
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
